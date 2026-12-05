// Qwen4 S kernels, compiled at runtime with NVRTC (torch.cuda._utils._nvrtc_compile): no CUDA toolkit needed.
//
// A trellis row of `cols` rotated weights is a 16-bit state path of cols / 2 steps (FORMAT.md). Its tape is the MSB-first
// bit stream [state_0 (16 bits)][symbol_1 (T bits)]..., so state_t is the 16-bit window at bit t * T. Step t emits
// columns 2t, 2t + 1 as scale * (c * level_j + d_j), level_j = level(byte j of fmix(state_t)), c = 1 / RMS,
// d_j = -MEAN_j / RMS.
//
// GPU layout (built at load from the file's byte tapes): rows in groups of 32, each row's tape as W big-endian 32-bit
// words (bit 0 of the stream is the top bit of word 0), interleaved [group][word][lane] so a warp (lane = row) reads one
// word of its 32 rows as one 128-byte load. A chunk = 32 steps = 64 columns = T words exactly, so chunk k of every row
// starts at word k * T, and with the chunk's T words plus the next one every state of the chunk is a funnel shift at a
// compile-time offset.
//
// A layer y = W x runs in the rotated domain: x_rot = (H (x) Q)(signs * x) is quantized per token to two int8 planes
// x_rot ~ s * (q0 + q1 / 254), and every path computes the exact int32 dot products coarse = sum (level + 54) q0 and
// fine = sum (level + 54) q1 per (token, row) and finishes them in output_float, so a token's output is the same whichever
// path its batch takes:
//   routed experts: moe_gemv decodes the trellis words of each expert once for its (token, expert) pairs (<= 64 tokens);
//   backbone linears and the head: decoded once at load to level bytes (`levels`), then levels_gemv (1 token),
//   levels_mma (2-8 tokens) or cuBLAS int8 GEMM + prefill_output (longer).

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char s8;
typedef long long i64;

#define MEAN0 1.5769348f
#define MEAN1 1.4910126f
#define RMS 19.183672f

__device__ __forceinline__ u32 fmix_hash(u32 state) {
    u32 x = state * 0xCFCCB83Fu + 0x584B4AA3u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    return x ^ (x >> 16);
}

// Bytes 0, 1 of fmix_hash(s0) and of fmix_hash(s1) as one word. Only the low half of the last step x ^ (x >> 16) is
// used, and it is lo16(x) ^ hi16(x): two byte_perms and one xor for both states.
__device__ __forceinline__ u32 fmix_hash_pair(u32 s0, u32 s1) {
    u32 x0 = s0 * 0xCFCCB83Fu + 0x584B4AA3u, x1 = s1 * 0xCFCCB83Fu + 0x584B4AA3u;
    x0 ^= x0 >> 16;
    x1 ^= x1 >> 16;
    x0 *= 0x85EBCA6Bu;
    x1 *= 0x85EBCA6Bu;
    return __byte_perm(x0, x1, 0x5410) ^ __byte_perm(x0, x1, 0x7632);
}

// level(b) + 54 for each byte of h, in [0, 109].
__device__ __forceinline__ u32 levels_plus_54(u32 h) {
    const u32 nibble_pairs = (h & 0x33333333u) + ((h >> 2) & 0x33333333u);
    const u32 pairs = (nibble_pairs + (nibble_pairs >> 4)) & 0x0F0F0F0Fu;
    return (pairs << 3) + (((h & 0x0F0F0F0Fu) * 3u) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ int byte_level(u32 b) {
    const u32 pairs = (b & 3u) + ((b >> 2) & 3u) + ((b >> 4) & 3u) + ((b >> 6) & 3u);
    return static_cast<int>(8u * pairs + ((3u * (b & 15u)) & 15u)) - 54;
}

// acc + sum_i a.u8[i] * b.s8[i]
__device__ __forceinline__ int dp4a_us(u32 a, u32 b, int acc) {
    int result;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
}

__device__ __forceinline__ float bf16_to_float(u16 value) { return __int_as_float(static_cast<u32>(value) << 16); }

__device__ __forceinline__ u16 float_to_bf16(float value) {
    u16 bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

// Words per row of a `cols`-wide tape at T bits per step: ceil((16 + (cols / 2 - 1) T) / 32).
__device__ __forceinline__ int row_words(int cols, int bits) { return (16 + (cols / 2 - 1) * bits + 31) / 32; }

// The 32 states of one chunk from its T words and the next one, handed out in pairs as one word of four levels + 54
// (columns 4g .. 4g + 3 of the chunk) to use(word, g); g is a compile-time constant inside `use`.
template <int T, typename Use>
__device__ __forceinline__ void decode_chunk(const u32 (&w)[T + 1], Use&& use) {
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const int b0 = 2 * g * T, b1 = (2 * g + 1) * T;
        const u32 s0 = __funnelshift_l(w[b0 / 32 + 1], w[b0 / 32], b0 % 32) >> 16;
        const u32 s1 = __funnelshift_l(w[b1 / 32 + 1], w[b1 / 32], b1 % 32) >> 16;
        use(levels_plus_54(fmix_hash_pair(s0, s1)), g);
    }
}

template <int T>
__device__ __forceinline__ void load_chunk(const u32* __restrict__ lane_words, int chunk, u32 (&w)[T + 1]) {
#pragma unroll
    for (int i = 0; i <= T; ++i) w[i] = __ldg(lane_words + (chunk * T + i) * 32);
}

// y = rowscale * (c * s * ((coarse - 54 sum_q0) + (fine - 54 sum_q1) / 254) + sum_r d_r S_r) from the exact dot
// products coarse = sum (level + 54) q0 and fine = sum (level + 54) q1. token = {s, sum q0, sum q1, S_0 .. S_3, 0}.
__device__ __forceinline__ float output_float(int coarse, int fine, const float* __restrict__ token, float rowscale) {
    constexpr float c = 1.0f / RMS, d0 = -MEAN0 / RMS, d1 = -MEAN1 / RMS;
    coarse -= 54 * __float2int_rn(token[1]);
    fine -= 54 * __float2int_rn(token[2]);
    const float offsets = d0 * token[3] + d1 * token[4] + d0 * token[5] + d1 * token[6];
    const float dot = c * token[0] * (static_cast<float>(coarse) + static_cast<float>(fine) * (1.0f / 254.0f));
    return rowscale * (dot + offsets);
}

template <typename Out>
__device__ __forceinline__ void store(Out* y, i64 index, float value);
template <>
__device__ __forceinline__ void store<u16>(u16* y, i64 index, float value) { y[index] = float_to_bf16(value); }
template <>
__device__ __forceinline__ void store<float>(float* y, i64 index, float value) { y[index] = value; }

#define SWITCH_BITS(bits, ...)                    \
    switch (bits) {                               \
        case 3: { constexpr int T = 3; __VA_ARGS__; break; }   \
        case 4: { constexpr int T = 4; __VA_ARGS__; break; }   \
        case 5: { constexpr int T = 5; __VA_ARGS__; break; }   \
        case 6: { constexpr int T = 6; __VA_ARGS__; break; }   \
        case 7: { constexpr int T = 7; __VA_ARGS__; break; }   \
        case 8: { constexpr int T = 8; __VA_ARGS__; break; }   \
        case 9: { constexpr int T = 9; __VA_ARGS__; break; }   \
        case 10: { constexpr int T = 10; __VA_ARGS__; break; } \
        default: __trap();                        \
    }

// ---------------------------------------------------------------------------------------------------------------
// Input transform: x_rot = (H_WIDTH (x) Q_ORDER)(signs * x) for one token per CTA (Qwen4: every width is a power of 2,
// so ORDER = 1 and Q = [1]), quantized to q [cols / 4] uint2
// (plane 0 word, plane 1 word of columns 4g .. 4g + 3) and stats {s, sum q0, sum q1, residue 0..3, 0}, residue r =
// s * (sum q0 + sum q1 / 254) over columns = r mod 4.
// s = max |x_rot| / 127, q0 = round(x / s), q1 = round((x / s - q0) * 254). With `act`, the input is first the MoE
// activation silu(gate) * up of a [2 * cols] gate-up row, rounded to bf16 as vLLM's silu_and_mul does.
//
// Thread t of the CTA's WARPS warps holds the R = WIDTH / (32 WARPS) consecutive Hadamard indices from t R, with all
// ORDER odd components: the contiguous columns t R ORDER .. (t + 1) R ORDER - 1, in registers. The Walsh-Hadamard
// strides below R run in registers, strides R .. 16 R by warp shuffles, larger ones through shared memory; each stride
// is one a + b / a - b butterfly per pair, in increasing stride order.

template <int WIDTH, int ORDER, int WARPS, bool ACT, bool QUANT>
__device__ __forceinline__ void transform_body(const u16* __restrict__ x, const float* __restrict__ signs,
                                               const float* __restrict__ small_q, uint2* __restrict__ q,
                                               float* __restrict__ stats, u16* __restrict__ rotated) {
    constexpr int R = WIDTH / (32 * WARPS), COLS = R * ORDER, THREADS = 32 * WARPS;
    __shared__ float exchange[WARPS > 1 ? COLS * THREADS : 1];  // [column of the thread][thread]: no bank conflicts
    __shared__ float warp_max[WARPS];
    __shared__ int warp_sums[WARPS][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, first = tid * COLS;
    float mix[ORDER * ORDER];
#pragma unroll
    for (int i = 0; i < ORDER * ORDER; ++i) mix[i] = __ldg(small_q + i);
    static_assert(COLS % 4 == 0, "a q word (4 columns) must stay within one thread");
    float v[COLS];
#pragma unroll
    for (int g = 0; g < COLS / 4; ++g) {  // 4 columns per vector load (x is 16-byte aligned, asserted by the caller)
        const float4 sign = __ldg(reinterpret_cast<const float4*>(signs + first) + g);
        const uint2 word = *reinterpret_cast<const uint2*>(x + first + 4 * g);
        const u16 in[4] = {static_cast<u16>(word.x), static_cast<u16>(word.x >> 16), static_cast<u16>(word.y),
                           static_cast<u16>(word.y >> 16)};
        const float sign4[4] = {sign.x, sign.y, sign.z, sign.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float value = bf16_to_float(in[r]);
            if constexpr (ACT) {
                const uint2 up_word = *reinterpret_cast<const uint2*>(x + WIDTH * ORDER + first + 4 * g);
                const u16 up = static_cast<u16>((r < 2 ? up_word.x : up_word.y) >> (16 * (r & 1)));
                value = bf16_to_float(float_to_bf16(value / (1.0f + __expf(-value)) * bf16_to_float(up)));
            }
            v[4 * g + r] = value * sign4[r];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {  // the odd factor: out[o] = sum_c Q[o][c] in[c] at each Hadamard index
        float in[ORDER];
#pragma unroll
        for (int c = 0; c < ORDER; ++c) in[c] = v[r * ORDER + c];
#pragma unroll
        for (int o = 0; o < ORDER; ++o) {
            float acc = 0.0f;
#pragma unroll
            for (int c = 0; c < ORDER; ++c) acc += mix[o * ORDER + c] * in[c];
            v[r * ORDER + o] = acc;
        }
    }
#pragma unroll
    for (int stride = 1; stride < R; stride <<= 1)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if ((r & stride) == 0)
#pragma unroll
                for (int o = 0; o < ORDER; ++o) {
                    const float a = v[r * ORDER + o], b = v[(r + stride) * ORDER + o];
                    v[r * ORDER + o] = a + b;
                    v[(r + stride) * ORDER + o] = a - b;
                }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int s = 1; s < WARPS; s <<= 1) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) exchange[j * THREADS + tid] = v[j];
        __syncthreads();
        float other[COLS];
#pragma unroll
        for (int j = 0; j < COLS; ++j) other[j] = exchange[j * THREADS + (tid ^ (32 * s))];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < COLS; ++j) v[j] = (warp & s) ? other[j] - v[j] : v[j] + other[j];
    }
    const float normalization = rsqrtf(static_cast<float>(WIDTH));
    if constexpr (!QUANT) {  // bf16 x_rot for the grouped bf16 GEMM path
#pragma unroll
        for (int j = 0; j < COLS; ++j) rotated[first + j] = float_to_bf16(v[j] * normalization);
        return;
    }
    float maximum = 0.0f;
#pragma unroll
    for (int j = 0; j < COLS; ++j) maximum = fmaxf(maximum, fabsf(v[j] * normalization));
    for (int offset = 16; offset > 0; offset >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    if constexpr (WARPS > 1) {
        if (lane == 0) warp_max[warp] = maximum;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < WARPS; ++w) maximum = fmaxf(maximum, warp_max[w]);
    }
    const float step = maximum > 0.0f ? maximum / 127.0f : 1.0f, inverse = 1.0f / step;
    int local[8] = {};  // per residue class: sum q0 (0..3), sum q1 (4..7)
#pragma unroll
    for (int g = 0; g < COLS / 4; ++g) {
        u32 plane0 = 0, plane1 = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float scaled = v[4 * g + r] * normalization * inverse;
            const int coarse = min(127, max(-127, __float2int_rn(scaled)));
            const int fine = min(127, max(-127, __float2int_rn((scaled - coarse) * 254.0f)));
            plane0 |= (static_cast<u32>(coarse) & 0xFFu) << (8 * r);
            plane1 |= (static_cast<u32>(fine) & 0xFFu) << (8 * r);
            local[r] += coarse;
            local[4 + r] += fine;
        }
        q[first / 4 + g] = make_uint2(plane0, plane1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        for (int offset = 16; offset > 0; offset >>= 1) local[i] += __shfl_xor_sync(0xffffffffu, local[i], offset);
    if constexpr (WARPS > 1) {
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) warp_sums[warp][i] = local[i];
        __syncthreads();
        if (tid == 0)
            for (int w = 1; w < WARPS; ++w)
#pragma unroll
                for (int i = 0; i < 8; ++i) local[i] += warp_sums[w][i];
    }
    if (tid == 0) {
        stats[0] = step;
        stats[1] = static_cast<float>(local[0] + local[1] + local[2] + local[3]);
        stats[2] = static_cast<float>(local[4] + local[5] + local[6] + local[7]);
#pragma unroll
        for (int r = 0; r < 4; ++r) stats[3 + r] = step * (static_cast<float>(local[r]) + static_cast<float>(local[4 + r]) / 254.0f);
        stats[7] = 0.0f;
    }
}

// grid (tokens): x [tokens, N] bf16 -> q [tokens, N / 4], stats [tokens, 8]; block 32 WARPS threads
#define TRANSFORM(N, WIDTH, ORDER, WARPS)                                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                       \
        transform_##N(const u16* x, const float* signs, const float* small_q, uint2* q, float* stats) {            \
        const i64 token = blockIdx.x;                                                                               \
        transform_body<WIDTH, ORDER, WARPS, false, true>(x + token * N, signs, small_q, q + token * (N / 4),       \
                                                         stats + token * 8, nullptr);                               \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                       \
        rotate_##N(const u16* x, const float* signs, const float* small_q, u16* rotated) {                         \
        const i64 token = blockIdx.x;                                                                               \
        transform_body<WIDTH, ORDER, WARPS, false, false>(x + token * N, signs, small_q, nullptr, nullptr,          \
                                                          rotated + token * N);                                     \
    }
TRANSFORM(2048, 2048, 1, 4)
TRANSFORM(4096, 4096, 1, 8)
TRANSFORM(512, 512, 1, 1)

// grid (pairs): gate_up [pairs, 1024] bf16 -> silu(gate) * up -> q [pairs, 128], stats [pairs, 8]; block 32
extern "C" __global__ void __launch_bounds__(32)
    act_transform_512(const u16* gate_up, const float* signs, const float* small_q, uint2* q, float* stats) {
    const i64 pair = blockIdx.x;
    transform_body<512, 1, 1, true, true>(gate_up + pair * 1024, signs, small_q, q + pair * 128, stats + pair * 8, nullptr);
}

// grid (rows): gate_up [rows, 1024] bf16 -> rotated silu(gate) * up [rows, 512] bf16; block 32
extern "C" __global__ void __launch_bounds__(32)
    act_rotate_512(const u16* gate_up, const float* signs, const float* small_q, u16* rotated) {
    const i64 row = blockIdx.x;
    transform_body<512, 1, 1, true, false>(gate_up + row * 1024, signs, small_q, nullptr, nullptr, rotated + row * 512);
}

// ---------------------------------------------------------------------------------------------------------------
// Routed experts, <= 64 tokens: the (token, expert) pairs grouped by expert. moe_route builds the groups on the device;
// moe_gemv decodes each chunk of an expert's 32-row group once and dots it with up to PAIRS of the expert's pairs.

// moe_route: one CTA of 1024 threads, ids [count] (vLLM's topk_ids flattened, count <= 1024). order [count]: the pair
// indices with each expert's contiguous (-1 slots, vLLM's "no expert", left out); group_expert [count] / group_start
// [count + 1]: the d-th group's expert and first index into order (group_start[d + 1] is its end); group_expert[d] = -1
// past the last group. The order of pairs within a group does not matter: every pair writes its own output row.
extern "C" __global__ void __launch_bounds__(1024)
    moe_route(const int* __restrict__ ids, int count, int* __restrict__ order, int* __restrict__ group_expert,
              int* __restrict__ group_start) {
    __shared__ int hist[512], cursor[512], warp_sums[16][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 512) hist[tid] = cursor[tid] = 0;
    if (tid < count) group_expert[tid] = -1;
    __syncthreads();
    const int expert = tid < count ? ids[tid] : -1;
    if (expert >= 0) atomicAdd(&hist[expert], 1);
    __syncthreads();
    const int pairs = tid < 512 ? hist[tid] : 0, present = pairs > 0;  // thread e < 512 owns expert e
    int pairs_scan = pairs, present_scan = present;  // inclusive scans within the warp
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, pairs_scan, offset), b = __shfl_up_sync(0xffffffffu, present_scan, offset);
        if (lane >= offset) {
            pairs_scan += a;
            present_scan += b;
        }
    }
    if (lane == 31 && warp < 16) {
        warp_sums[warp][0] = pairs_scan;
        warp_sums[warp][1] = present_scan;
    }
    __syncthreads();
    if (tid < 512) {
        int first = pairs_scan - pairs, group = present_scan - present;  // exclusive scans over all experts
        for (int w = 0; w < warp; ++w) {
            first += warp_sums[w][0];
            group += warp_sums[w][1];
        }
        cursor[tid] = first;
        if (present) {
            group_expert[group] = tid;
            group_start[group] = first;
        }
        if (tid == 511) group_start[group + present] = first + pairs;  // the end of the last group
    }
    __syncthreads();
    if (expert >= 0) order[atomicAdd(&cursor[expert], 1)] = tid;
}

// moe_route_m: moe_route on vLLM's global expert ids, mapped to this rank's slots through emap (expert parallel).
extern "C" __global__ void __launch_bounds__(1024)
    moe_route_m(const int* __restrict__ ids, const int* __restrict__ emap, int count, int* __restrict__ order, int* __restrict__ group_expert,
              int* __restrict__ group_start) {
    __shared__ int hist[512], cursor[512], warp_sums[16][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 512) hist[tid] = cursor[tid] = 0;
    if (tid < count) group_expert[tid] = -1;
    __syncthreads();
    const int raw = tid < count ? ids[tid] : -1;
    const int expert = raw < 0 ? -1 : emap[raw];
    if (expert >= 0) atomicAdd(&hist[expert], 1);
    __syncthreads();
    const int pairs = tid < 512 ? hist[tid] : 0, present = pairs > 0;  // thread e < 512 owns expert e
    int pairs_scan = pairs, present_scan = present;  // inclusive scans within the warp
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, pairs_scan, offset), b = __shfl_up_sync(0xffffffffu, present_scan, offset);
        if (lane >= offset) {
            pairs_scan += a;
            present_scan += b;
        }
    }
    if (lane == 31 && warp < 16) {
        warp_sums[warp][0] = pairs_scan;
        warp_sums[warp][1] = present_scan;
    }
    __syncthreads();
    if (tid < 512) {
        int first = pairs_scan - pairs, group = present_scan - present;  // exclusive scans over all experts
        for (int w = 0; w < warp; ++w) {
            first += warp_sums[w][0];
            group += warp_sums[w][1];
        }
        cursor[tid] = first;
        if (present) {
            group_expert[group] = tid;
            group_start[group] = first;
        }
        if (tid == 511) group_start[group + present] = first + pairs;  // the end of the last group
    }
    __syncthreads();
    if (expert >= 0) order[atomicAdd(&cursor[expert], 1)] = tid;
}

// moe_gemv: grid (groups, count): CTA (g, d) takes 32-row group g of group d's expert (its own bits, word offset and
// scales). Pair p of the group reads input row p / input_div of q / stats and writes row p of y [pairs, rows] (bf16):
// gate_up reads its token p / topk (input_div = topk), down its own pair's row (1). Exact sums: a pair's output does not
// depend on which pairs share its group.
template <int T, int WARPS, int PAIRS>
__device__ __forceinline__ void moe_gemv_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                              int cols, const int* __restrict__ order, int first, int end, int input_div,
                                              const uint2* __restrict__ q, const float* __restrict__ stats,
                                              u16* __restrict__ y, int (*partial)[PAIRS][WARPS][32]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64, row = blockIdx.x * 32 + lane;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += PAIRS) {
        const int n = min(PAIRS, end - batch);
        int pair[PAIRS];
        const uint2* x[PAIRS];
#pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            pair[b] = order[batch + min(b, n - 1)];
            x[b] = q + static_cast<i64>(pair[b] / input_div) * (cols / 4);
        }
        int coarse[PAIRS] = {}, fine[PAIRS] = {};
        for (int chunk = warp; chunk < chunks; chunk += WARPS) {
            u32 w[T + 1];
            load_chunk<T>(lane_words, chunk, w);
            decode_chunk<T>(w, [&](u32 levels, int g) {
#pragma unroll
                for (int b = 0; b < PAIRS; ++b) {
                    if (b >= n) continue;
                    const uint2 value = __ldg(x[b] + chunk * 16 + g);
                    coarse[b] = dp4a_us(levels, value.x, coarse[b]);
                    fine[b] = dp4a_us(levels, value.y, fine[b]);
                }
            });
        }
#pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            partial[0][b][warp][lane] = coarse[b];
            partial[1][b][warp][lane] = fine[b];
        }
        __syncthreads();
        if (warp == 0)
#pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                if (b >= n) continue;
                int c = 0, f = 0;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    c += partial[0][b][w][lane];
                    f += partial[1][b][w][lane];
                }
                const float* token = stats + static_cast<i64>(pair[b] / input_div) * 8;
                y[static_cast<i64>(pair[b]) * rows + row] = float_to_bf16(output_float(c, f, token, scales[row]));
            }
        __syncthreads();  // partial is reused by the next batch
    }
}

// _p1: one token (each group is one pair); _p4: up to 4 pairs per chunk decode (an MTP verify batch shares ~1/3 of
// its experts between tokens).
#define MOE_GEMV(NAME, ROWS, COLS, WARPS, PAIRS)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                          \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_expert, const int* group_start, const int* order, int input_div, const uint2* q,        \
             const float* stats, u16* y) {                                                                            \
        __shared__ int partial[2][PAIRS][WARPS][32];                                                                  \
        const int expert = group_expert[blockIdx.y];                                                                  \
        if (expert < 0) return;                                                                                       \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_gemv_body<T, WARPS, PAIRS>(words + word_offset[expert],                                       \
                                                   scales + static_cast<i64>(expert) * ROWS, ROWS, COLS, order,       \
                                                   group_start[blockIdx.y], group_start[blockIdx.y + 1], input_div,   \
                                                   q, stats, y, partial))                                             \
    }
MOE_GEMV(moe_gemv_gate_up_p1, 1024, 2048, 8, 1)
MOE_GEMV(moe_gemv_gate_up_p4, 1024, 2048, 8, 4)
MOE_GEMV(moe_gemv_down_p1, 2048, 512, 8, 1)
MOE_GEMV(moe_gemv_down_p4, 2048, 512, 8, 4)
// _m: group_expert holds vLLM's global ids (one token: the top-k ids themselves), mapped through emap in place.
#define MOE_GEMV_M(NAME, ROWS, COLS, WARPS, PAIRS)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * WARPS)                                                          \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_expert, const int* emap, const int* group_start, const int* order, int input_div, const uint2* q,        \
             const float* stats, u16* y) {                                                                            \
        __shared__ int partial[2][PAIRS][WARPS][32];                                                                  \
        const int raw_expert = group_expert[blockIdx.y];                                                          \
        const int expert = raw_expert < 0 ? -1 : emap[raw_expert];                                                                  \
        if (expert < 0) return;                                                                                       \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_gemv_body<T, WARPS, PAIRS>(words + word_offset[expert],                                       \
                                                   scales + static_cast<i64>(expert) * ROWS, ROWS, COLS, order,       \
                                                   group_start[blockIdx.y], group_start[blockIdx.y + 1], input_div,   \
                                                   q, stats, y, partial))                                             \
    }
MOE_GEMV_M(moe_gemv_gate_up_p1_m, 1024, 2048, 8, 1)
MOE_GEMV_M(moe_gemv_down_p1_m, 2048, 512, 8, 1)

// moe_combine: grid (tokens, hidden / 256), out[m] = sum over slots k with an expert of weights[m, k] * y[m * topk + k]
// (fp32 sum in slot order, then bf16).
extern "C" __global__ void __launch_bounds__(256)
    moe_combine(const u16* __restrict__ y, const float* __restrict__ weights, const int* __restrict__ expert_ids,
                int topk, int hidden, u16* __restrict__ out) {
    const i64 token = blockIdx.x;
    const int h = blockIdx.y * 256 + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const i64 slot = token * topk + k;
        if (expert_ids[slot] >= 0) acc += weights[slot] * bf16_to_float(y[slot * hidden + h]);
    }
    out[token * hidden + h] = float_to_bf16(acc);
}

// moe_combine_m: moe_combine on global ids (slots whose expert is on another rank are skipped).
extern "C" __global__ void __launch_bounds__(256)
    moe_combine_m(const u16* __restrict__ y, const float* __restrict__ weights, const int* __restrict__ expert_ids,
                  const int* __restrict__ emap,
                int topk, int hidden, u16* __restrict__ out) {
    const i64 token = blockIdx.x;
    const int h = blockIdx.y * 256 + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const i64 slot = token * topk + k;
        if (expert_ids[slot] >= 0 && emap[expert_ids[slot]] >= 0) acc += weights[slot] * bf16_to_float(y[slot * hidden + h]);
    }
    out[token * hidden + h] = float_to_bf16(acc);
}

// ---------------------------------------------------------------------------------------------------------------
// Resident matrices (the backbone linears and the head): `levels` decodes a stored matrix once at load to level + 54
// bytes [rows][cols] (all in 0..109, so also valid int8). One token then runs levels_gemv (memory-bound dp4a), 2-8
// tokens levels_mma (int8 tensor cores), longer inputs one cuBLAS int8 GEMM against both activation planes finished by
// prefill_output. Every path ends in the same exact int32 dot products and output_float, so a token's output does not
// depend on its batch.

template <int T>
__device__ __forceinline__ void levels_body(const u32* __restrict__ words, int cols, u32* __restrict__ out) {
    const int lane = threadIdx.x & 31, chunks = cols / 64, w_row = row_words(cols, T);
    const i64 group = blockIdx.x, row = group * 32 + lane;
    const u32* lane_words = words + group * w_row * 32 + lane;
    for (int chunk = threadIdx.x >> 5; chunk < chunks; chunk += blockDim.x >> 5) {
        u32 w[T + 1];
        load_chunk<T>(lane_words, chunk, w);
        uint4* dst = reinterpret_cast<uint4*>(out + row * (cols / 4) + chunk * 16);
        u32 quad[4];
        decode_chunk<T>(w, [&](u32 levels, int g) {
            quad[g % 4] = levels;
            if (g % 4 == 3) dst[g / 4] = make_uint4(quad[0], quad[1], quad[2], quad[3]);
        });
    }
}

// grid (groups): out [rows (padded to 32), cols] bytes
extern "C" __global__ void levels(const u32* words, int bits, int cols, u32* out) {
    SWITCH_BITS(bits, levels_body<T>(words, cols, out))
}

// levels_gemv: grid (rows / 32, split), block 256: one token. A warp takes 4 rows, its lanes 16 columns each per step;
// CTA (b, s) covers column slice s. q: [cols / 8] uint4 (the transform's plane words); y [rows]. With split > 1 the slices
// add their exact sums into acc [2][rows] (int32, zero between calls) and the last slice of a row block (counter, zero
// between calls) writes the outputs and zeroes its acc and counter again: the result does not depend on split.
template <typename Out>
__device__ __forceinline__ void levels_gemv_body(const uint4* __restrict__ levels, int cols,
                                                 const float* __restrict__ rowscale, const uint4* __restrict__ q,
                                                 const float* __restrict__ stats, Out* __restrict__ y,
                                                 int* __restrict__ acc, int* __restrict__ counter) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31, steps = cols / 16, rows = gridDim.x * 8 * R, split = gridDim.y;
    const int first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    const int begin = blockIdx.y * steps / split, end = (blockIdx.y + 1) * steps / split;
    const uint4* w = levels + static_cast<i64>(first) * steps;
    int coarse[R] = {}, fine[R] = {};
#pragma unroll 2
    for (int i = begin + lane; i < end; i += 32) {
        uint4 l[R];  // columns 16 i .. 16 i + 15 of the 4 rows
#pragma unroll
        for (int r = 0; r < R; ++r) l[r] = __ldg(w + r * steps + i);
        const uint4 a = __ldg(q + 2 * i), b = __ldg(q + 2 * i + 1);  // their 4 plane-word pairs
#pragma unroll
        for (int r = 0; r < R; ++r) {
            coarse[r] = dp4a_us(l[r].x, a.x, coarse[r]);
            fine[r] = dp4a_us(l[r].x, a.y, fine[r]);
            coarse[r] = dp4a_us(l[r].y, a.z, coarse[r]);
            fine[r] = dp4a_us(l[r].y, a.w, fine[r]);
            coarse[r] = dp4a_us(l[r].z, b.x, coarse[r]);
            fine[r] = dp4a_us(l[r].z, b.y, fine[r]);
            coarse[r] = dp4a_us(l[r].w, b.z, coarse[r]);
            fine[r] = dp4a_us(l[r].w, b.w, fine[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        for (int offset = 16; offset > 0; offset >>= 1) {
            coarse[r] += __shfl_xor_sync(0xffffffffu, coarse[r], offset);
            fine[r] += __shfl_xor_sync(0xffffffffu, fine[r], offset);
        }
    if (split > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (lane == r) {
                atomicAdd(acc + first + r, coarse[r]);
                atomicAdd(acc + rows + first + r, fine[r]);
            }
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (threadIdx.x == 0) last = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (lane == r) {
                coarse[r] = atomicExch(acc + first + r, 0);
                fine[r] = atomicExch(acc + rows + first + r, 0);
            }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (lane == r) store<Out>(y, first + r, output_float(coarse[r], fine[r], stats, rowscale[first + r]));
}

#define LEVELS_GEMV(OUT, SUFFIX)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        levels_gemv_##SUFFIX(const uint4* levels, int cols, const float* rowscale, const uint4* q, const float* stats,  \
                             OUT* y, int* acc, int* counter) {                                                        \
        levels_gemv_body<OUT>(levels, cols, rowscale, q, stats, y, acc, counter);                                     \
    }
LEVELS_GEMV(u16, bf16)
LEVELS_GEMV(float, f32)

// levels_mma: grid (rows / 16, split), block 256: up to 8 tokens on int8 tensor cores (mma m16n8k32, u8 x s8). A CTA
// takes 16 rows, its 8 warps stride over 64-column spans; CTA (b, s) covers span slice s. A dot product does not depend
// on the order of its terms, so lane l reads 16 contiguous bytes (columns 16 (l % 4) .. + 15 of the span) of rows l / 4
// and l / 4 + 8 and of token l / 4's two planes, and hands them to the MMAs as fragments as they are: the MMA's k index
// is then a permutation of the column, the same one on both operands. Lanes
// of absent tokens reread the last token; their outputs are not stored. split > 1: as levels_gemv (acc [8][2][rows],
// counter [rows / 16]).
__device__ __forceinline__ void mma_u8s8(int (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename Out>
__device__ __forceinline__ void levels_mma_body(const uint4* __restrict__ levels, int cols,
                                                const float* __restrict__ rowscale, const uint4* __restrict__ q,
                                                int tokens, const float* __restrict__ stats, Out* __restrict__ y,
                                                int* __restrict__ acc, int* __restrict__ counter) {
    __shared__ int partial[8][2][4][32];  // [warp][plane][C fragment register][lane]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2, quad = lane & 3;
    const int rows = gridDim.x * 16, split = gridDim.y, spans = cols / 64, first = blockIdx.x * 16;
    const int begin = blockIdx.y * spans / split, end = (blockIdx.y + 1) * spans / split;
    const uint4* top = levels + static_cast<i64>(first + group) * (cols / 16) + quad;  // row group, bytes 16 quad of a span
    const uint4* bottom = top + 8 * (cols / 16);                                         // row group + 8
    const uint4* x = q + static_cast<i64>(min(group, tokens - 1)) * (cols / 8) + 2 * quad;  // token group's plane words
    int plane0[4] = {}, plane1[4] = {};
#pragma unroll 4
    for (int s = begin + warp; s < end; s += 8) {
        const uint4 a = __ldg(top + 4 * s), b = __ldg(bottom + 4 * s);
        const uint4 lo = __ldg(x + 8 * s), hi = __ldg(x + 8 * s + 1);  // (p0, p1) words of columns +0..3, +4..7 | +8..15
        mma_u8s8(plane0, a.x, b.x, a.y, b.y, lo.x, lo.z);
        mma_u8s8(plane1, a.x, b.x, a.y, b.y, lo.y, lo.w);
        mma_u8s8(plane0, a.z, b.z, a.w, b.w, hi.x, hi.z);
        mma_u8s8(plane1, a.z, b.z, a.w, b.w, hi.y, hi.w);
    }
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        partial[warp][0][f][lane] = plane0[f];
        partial[warp][1][f][lane] = plane1[f];
    }
    __syncthreads();
    // thread t < 128 owns C register f = t / 32 of lane t % 32: row group (+ 8 for f >= 2), token 2 (lane % 4) + f % 2
    const int f = threadIdx.x >> 5, owner = threadIdx.x & 31;
    const int row = first + (owner >> 2) + 8 * (f >> 1), token = 2 * (owner & 3) + (f & 1);
    int coarse = 0, fine = 0;
    if (threadIdx.x < 128)
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            coarse += partial[w][0][f][owner];
            fine += partial[w][1][f][owner];
        }
    const bool mine = threadIdx.x < 128 && token < tokens;
    if (split > 1) {
        if (mine) {
            atomicAdd(acc + (2 * token) * rows + row, coarse);
            atomicAdd(acc + (2 * token + 1) * rows + row, fine);
        }
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (threadIdx.x == 0) last = atomicAdd(counter + blockIdx.x, 1) == split - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (mine) {
            coarse = atomicExch(acc + (2 * token) * rows + row, 0);
            fine = atomicExch(acc + (2 * token + 1) * rows + row, 0);
        }
        if (threadIdx.x == 0) counter[blockIdx.x] = 0;
    }
    if (mine)
        store<Out>(y, static_cast<i64>(token) * rows + row, output_float(coarse, fine, stats + token * 8, rowscale[row]));
}

#define LEVELS_MMA(OUT, SUFFIX)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        levels_mma_##SUFFIX(const uint4* levels, int cols, const float* rowscale, const uint4* q, int tokens,         \
                            const float* stats, OUT* y, int* acc, int* counter) {                                     \
        levels_mma_body<OUT>(levels, cols, rowscale, q, tokens, stats, y, acc, counter);                              \
    }
LEVELS_MMA(u16, bf16)
LEVELS_MMA(float, f32)

// products: [2 * tokens][rows] int32, plane 0 of every token first, then plane 1. Grid (rows / 256, tokens).
template <typename Out>
__device__ __forceinline__ void prefill_output_body(const int* __restrict__ products, int tokens, int rows,
                                                    const float* __restrict__ rowscale, const float* __restrict__ stats,
                                                    Out* __restrict__ y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (row >= rows) return;
    const i64 index = static_cast<i64>(token) * rows + row;
    store<Out>(y, index,
               output_float(products[index], products[static_cast<i64>(tokens) * rows + index], stats + token * 8,
                            rowscale[row]));
}
extern "C" __global__ void prefill_output_bf16(const int* products, int tokens, int rows, const float* rowscale,
                                               const float* stats, u16* y) {
    prefill_output_body<u16>(products, tokens, rows, rowscale, stats, y);
}
extern "C" __global__ void prefill_output_f32(const int* products, int tokens, int rows, const float* rowscale,
                                              const float* stats, float* y) {
    prefill_output_body<float>(products, tokens, rows, rowscale, stats, y);
}

// Routed experts, long inputs: every expert decoded to bf16 for torch._grouped_mm.
// grid (experts, groups), block 256: bf16 rotated weights into out [experts, rows, cols]. A warp decodes a 64-column
// chunk of its 32 rows (lane = row) into shared memory, then writes it out row by row (lane = column pair), so every
// store is one coalesced 128-byte row segment.
extern "C" __global__ void __launch_bounds__(256)
    expert_dequant(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales, int rows, int cols,
                   u16* out) {
    constexpr float c = 1.0f / RMS, d0 = -MEAN0 / RMS, d1 = -MEAN1 / RMS;
    __shared__ u32 tile[8][32][33];  // per warp: 32 rows x 32 words of 2 bf16 (+1 word of padding: no bank conflicts)
    const int expert = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64;
    const i64 group = blockIdx.y;
    const float scale = scales[static_cast<i64>(expert) * rows + group * 32 + lane];
    u16* group_out = out + (static_cast<i64>(expert) * rows + group * 32) * cols;
    SWITCH_BITS(expert_bits[expert], {
        const u32* lane_words = words + word_offset[expert] + group * row_words(cols, T) * 32 + lane;
        for (int chunk = warp; chunk < chunks; chunk += 8) {
            u32 w[T + 1];
            load_chunk<T>(lane_words, chunk, w);
            decode_chunk<T>(w, [&](u32 lv, int g) {
                u32 pair[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {  // level + 54 = (2^23 + byte as a float) - 2^23: no int-to-float conversion
                    const float la = __int_as_float(0x4B000000u | ((lv >> (16 * h)) & 255u)) - 8388662.0f;
                    const float lb = __int_as_float(0x4B000000u | ((lv >> (16 * h + 8)) & 255u)) - 8388662.0f;
                    const u32 high = float_to_bf16(scale * (c * lb + d1));
                    pair[h] = float_to_bf16(scale * (c * la + d0)) | (high << 16);
                }
                tile[warp][lane][2 * g] = pair[0];
                tile[warp][lane][2 * g + 1] = pair[1];
            });
            __syncwarp();
#pragma unroll 4
            for (int r = 0; r < 32; ++r)
                reinterpret_cast<u32*>(group_out + static_cast<i64>(r) * cols + chunk * 64)[lane] = tile[warp][r][lane];
            __syncwarp();
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Embedding: out[m] = (w_rot[ids[m]] @ R) * signs as bf16, R = H_2048 (x) Q_1 (so @ R applies H and Q^T over the
// factors). One CTA per token: decode the row's 1024 states into shared memory, Q^T, Walsh-Hadamard, signs.

extern "C" __global__ void __launch_bounds__(256)
    embed_rows(const int* __restrict__ ids, const u8* __restrict__ tapes, int row_bytes, int bits,
               const float* __restrict__ scales, const float* __restrict__ signs, const float* __restrict__ small_q,
               u16* __restrict__ out) {
    constexpr int WIDTH = 2048, ORDER = 1, N = WIDTH * ORDER;
    __shared__ float v[N];
    const int tid = threadIdx.x;
    const i64 id = ids[blockIdx.x];
    const u8* row = tapes + id * row_bytes;
    const float scale = scales[id];
    for (int t = tid; t < N / 2; t += 256) {
        const int bit = t * bits, byte = bit >> 3, shift = bit & 7;
        const u32 window = (static_cast<u32>(row[byte]) << 16) | (static_cast<u32>(row[byte + 1]) << 8) |
                           (byte + 2 < row_bytes ? static_cast<u32>(row[byte + 2]) : 0u);
        const u32 h = fmix_hash((window >> (8 - shift)) & 0xFFFFu);
        v[2 * t] = ((static_cast<float>(byte_level(h & 255u)) - MEAN0) / RMS) * scale;
        v[2 * t + 1] = ((static_cast<float>(byte_level((h >> 8) & 255u)) - MEAN1) / RMS) * scale;
    }
    __syncthreads();
    for (int i = tid; i < WIDTH; i += 256) {  // (w_rot @ (I (x) Q))[i*ORDER + c] = sum_o w_rot[i*ORDER + o] Q[o][c]
        float in[ORDER];
#pragma unroll
        for (int o = 0; o < ORDER; ++o) in[o] = v[i * ORDER + o];
#pragma unroll
        for (int c = 0; c < ORDER; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < ORDER; ++o) acc += in[o] * small_q[o * ORDER + c];
            v[i * ORDER + c] = acc;
        }
    }
    __syncthreads();
    for (int stride = 1; stride < WIDTH; stride <<= 1) {
        for (int p = tid; p < (WIDTH / 2) * ORDER; p += 256) {
            const int o = p % ORDER, k = p / ORDER;
            const int low = (k / stride) * 2 * stride + k % stride, high = low + stride;
            const float a = v[low * ORDER + o], b = v[high * ORDER + o];
            v[low * ORDER + o] = a + b;
            v[high * ORDER + o] = a - b;
        }
        __syncthreads();
    }
    const float normalization = rsqrtf(static_cast<float>(WIDTH));
    for (int i = tid; i < N; i += 256) out[static_cast<i64>(blockIdx.x) * N + i] = float_to_bf16(v[i] * normalization * signs[i]);
}

// ngram_int4_rows: grid (count), block 16: rows ids[i] of an int4 n-gram table (FORMAT.md; pinned host memory, read
// through UVA) as 128 bf16 values. Byte j of a row holds codes 2j (low nibble) and 2j + 1; value = scale * (code - 7.5).
extern "C" __global__ void ngram_int4_rows(const u32* __restrict__ codes, const u16* __restrict__ scales,
                                           const i64* __restrict__ ids, uint4* __restrict__ out) {
    const i64 row = ids[blockIdx.x];
    const u32 word = codes[row * 16 + threadIdx.x];
    const float scale = bf16_to_float(scales[row]);
    u32 pairs[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const u32 byte = (word >> (8 * b)) & 255u;
        const u32 high = float_to_bf16(scale * (static_cast<float>(byte >> 4) - 7.5f));
        pairs[b] = float_to_bf16(scale * (static_cast<float>(byte & 15u) - 7.5f)) | (high << 16);
    }
    out[static_cast<i64>(blockIdx.x) * 16 + threadIdx.x] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// decode_rows: rotated float32 rows of one matrix from its byte tapes (slow reference path and tests).
extern "C" __global__ void decode_rows(const u8* __restrict__ tapes, int row_bytes, int rows, int steps, int bits,
                                       const float* __restrict__ scales, float* __restrict__ out) {
    const i64 index = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<i64>(rows) * steps) return;
    const int r = static_cast<int>(index / steps), t = static_cast<int>(index % steps);
    const u8* row = tapes + static_cast<i64>(r) * row_bytes;
    const int bit = t * bits, byte = bit >> 3, shift = bit & 7;
    const u32 window = (static_cast<u32>(row[byte]) << 16) | (static_cast<u32>(row[byte + 1]) << 8) |
                       (byte + 2 < row_bytes ? static_cast<u32>(row[byte + 2]) : 0u);
    const u32 h = fmix_hash((window >> (8 - shift)) & 0xFFFFu);
    const float scale = scales[r];
    out[static_cast<i64>(r) * 2 * steps + 2 * t] = ((static_cast<float>(byte_level(h & 255u)) - MEAN0) / RMS) * scale;
    out[static_cast<i64>(r) * 2 * steps + 2 * t + 1] =
        ((static_cast<float>(byte_level((h >> 8) & 255u)) - MEAN1) / RMS) * scale;
}

// ---------------------------------------------------------------------------------------------------------------
// moe_mma (local addition, 2026-12-05): routed experts for long inputs on int8 tensor cores, decoding each trellis
// chunk once per step instead of expanding every expert to bf16 in memory (Experts.grouped). Same exact integer dot
// products as moe_gemv (coarse = sum (level + 54) q0, fine = sum (level + 54) q1), so the same outputs.
// grid (rows / 32, experts): CTA (g, e) takes 32-row group g of local expert e and the pairs order[start[e]:start[e+1]]
// in batches of 64 (8 warps x 8 tokens, mma m16n8k32 u8 x s8). Per round of 8 chunks: warp w decodes chunk w for its
// 32 rows (lane = row) into shared memory, then every warp runs its 8 pairs over the 8 chunks. k layout (the same
// permutation on both operands, as in levels_mma): within a 32-column k-step s of a chunk, lane (g = lane / 4,
// t = lane % 4) holds columns 32 s + 8 t .. + 3 as k 4t .. 4t + 3 and 32 s + 8 t + 4 .. + 7 as k 16 + 4t .. + 3.
#define MOE_MMA_PAD 72  // bytes per shared row (64 + 8): 8-byte aligned rows (uint2 loads), spread over banks
template <int T>
__device__ __forceinline__ void moe_mma_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                             int cols, const int* __restrict__ order, int first, int end,
                                             int input_div, const uint2* __restrict__ q,
                                             const float* __restrict__ stats, u16* __restrict__ y,
                                             unsigned char (*sm)[32][MOE_MMA_PAD]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 32;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += 64) {
        const int mine = batch + warp * 8;  // this warp's first pair
        const int n = max(0, min(8, end - mine));
        const int my_pair = n > 0 ? order[mine + min(g, n - 1)] : order[first];  // B rows: token g of the n-tile
        const uint2* x = q + static_cast<i64>(my_pair / input_div) * (cols / 4);
        int acc[2][2][4] = {};  // [m-tile][plane][c]
        for (int base = 0; base < chunks; base += 8) {
            const int chunk = base + warp;
            if (chunk < chunks) {
                u32 w[T + 1];
                load_chunk<T>(lane_words, chunk, w);
                decode_chunk<T>(w, [&](u32 levels, int gg) {
                    *reinterpret_cast<u32*>(&sm[warp][lane][4 * gg]) = levels;
                });
            }
            __syncthreads();
            if (n > 0) {
                const int last = min(8, chunks - base);
                for (int c = 0; c < last; ++c) {
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int col = 32 * s + 8 * t;  // within the chunk
                        const uint2 b = __ldg(x + ((base + c) * 64 + col) / 4);      // plane words, cols col..col+3
                        const uint2 b4 = __ldg(x + ((base + c) * 64 + col + 4) / 4);  // cols col+4..col+7
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            const uint2 lo = *reinterpret_cast<const uint2*>(&sm[c][16 * m + g][col]);
                            const uint2 hi = *reinterpret_cast<const uint2*>(&sm[c][16 * m + g + 8][col]);
                            mma_u8s8(acc[m][0], lo.x, hi.x, lo.y, hi.y, b.x, b4.x);  // a0..a3: row g / g+8 of k-low, then k-high
                            mma_u8s8(acc[m][1], lo.x, hi.x, lo.y, hi.y, b.y, b4.y);
                        }
                    }
                }
            }
            __syncthreads();  // sm is rewritten next round
        }
        // c[i]: row g (i < 2) or g + 8, token slot 2t + (i & 1) of the warp's n-tile
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = 2 * t + (i & 1);
                if (slot >= n) continue;
                const int pair = order[mine + slot];
                const int row = row0 + 16 * m + g + ((i >> 1) << 3);
                const float* token = stats + static_cast<i64>(pair / input_div) * 8;
                y[static_cast<i64>(pair) * rows + row] =
                    float_to_bf16(output_float(acc[m][0][i], acc[m][1][i], token, scales[row]));
            }
    }
}

#define MOE_MMA(NAME, ROWS, COLS)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_start, const int* order, int input_div, const uint2* q, const float* stats, u16* y) {   \
        __shared__ __align__(16) unsigned char sm[8][32][MOE_MMA_PAD];                                                \
        const int expert = blockIdx.y, first = group_start[expert], end = group_start[expert + 1];                     \
        if (first >= end) return;                                                                                     \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_mma_body<T>(words + word_offset[expert], scales + static_cast<i64>(expert) * ROWS, ROWS,      \
                                    COLS, order, first, end, input_div, q, stats, y, sm))                             \
    }
MOE_MMA(moe_mma_gate_up, 1024, 2048)
MOE_MMA(moe_mma_down, 2048, 512)

// ---------------------------------------------------------------------------------------------------------------
// moe_mma2 (2026-12-05): moe_mma without lockstep rounds. Each warp owns the chunks warp, warp + 8, ...: it decodes a
// chunk into its own shared rows and immediately runs every pair of the batch over it (no CTA-wide sync per chunk,
// no idle warps when an expert has few pairs). B = n-tiles (8 pairs each) per pass; partial sums are added into
// shared int32 accumulators once per pass, then written out. Same integer products as moe_gemv / moe_mma.
template <int T, int B>
__device__ __forceinline__ void moe_mma2_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                              int cols, const int* __restrict__ order, int first, int end,
                                              int input_div, const uint2* __restrict__ q,
                                              const float* __restrict__ stats, u16* __restrict__ y,
                                              unsigned char (*sm)[32][MOE_MMA_PAD], int (*red)[32][8 * B]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 32;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += 8 * B) {
        const int n_total = min(8 * B, end - batch);
        for (int i = threadIdx.x; i < 2 * 32 * 8 * B; i += blockDim.x) (&red[0][0][0])[i] = 0;
        const uint2* x[B];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const int nj = max(1, min(8, n_total - 8 * j));
            const int pair = order[batch + min(8 * j + min(g, nj - 1), n_total - 1)];
            x[j] = q + static_cast<i64>(pair / input_div) * (cols / 4);
        }
        int acc[B][2][2][4] = {};  // [n-tile][m-tile][plane][c]
        __syncthreads();           // red zeroed
        for (int chunk = warp; chunk < chunks; chunk += 8) {
            u32 w[T + 1];
            load_chunk<T>(lane_words, chunk, w);
            decode_chunk<T>(w, [&](u32 levels, int gg) {
                *reinterpret_cast<u32*>(&sm[warp][lane][4 * gg]) = levels;
            });
            __syncwarp();
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = 32 * s + 8 * t;
                uint2 lo[2], hi[2];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    lo[m] = *reinterpret_cast<const uint2*>(&sm[warp][16 * m + g][col]);
                    hi[m] = *reinterpret_cast<const uint2*>(&sm[warp][16 * m + g + 8][col]);
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    if (8 * j >= n_total) continue;
                    const uint2 b = __ldg(x[j] + (chunk * 64 + col) / 4);
                    const uint2 b4 = __ldg(x[j] + (chunk * 64 + col + 4) / 4);
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        mma_u8s8(acc[j][m][0], lo[m].x, hi[m].x, lo[m].y, hi[m].y, b.x, b4.x);
                        mma_u8s8(acc[j][m][1], lo[m].x, hi[m].x, lo[m].y, hi[m].y, b.y, b4.y);
                    }
                }
            }
            __syncwarp();  // own rows are rewritten by the next chunk
        }
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (8 * j >= n_total) continue;
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = 8 * j + 2 * t + (i & 1), r = 16 * m + g + ((i >> 1) << 3);
                    if (slot >= n_total) continue;
                    atomicAdd(&red[0][r][slot], acc[j][m][0][i]);
                    atomicAdd(&red[1][r][slot], acc[j][m][1][i]);
                }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * n_total; i += blockDim.x) {
            const int r = i & 31, slot = i >> 5, pair = order[batch + slot];
            const float* token = stats + static_cast<i64>(pair / input_div) * 8;
            y[static_cast<i64>(pair) * rows + row0 + r] =
                float_to_bf16(output_float(red[0][r][slot], red[1][r][slot], token, scales[row0 + r]));
        }
        __syncthreads();  // red is zeroed again by the next batch
    }
}

#define MOE_MMA2(NAME, ROWS, COLS, B)                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_start, const int* order, int input_div, const uint2* q, const float* stats, u16* y) {   \
        __shared__ __align__(16) unsigned char sm[8][32][MOE_MMA_PAD];                                                \
        __shared__ int red[2][32][8 * B];                                                                             \
        const int expert = blockIdx.y, first = group_start[expert], end = group_start[expert + 1];                     \
        if (first >= end) return;                                                                                     \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_mma2_body<T, B>(words + word_offset[expert], scales + static_cast<i64>(expert) * ROWS, ROWS,  \
                                        COLS, order, first, end, input_div, q, stats, y, sm, red))                    \
    }
MOE_MMA2(moe_mma2_gate_up_b1, 1024, 2048, 1)
MOE_MMA2(moe_mma2_gate_up_b2, 1024, 2048, 2)
MOE_MMA2(moe_mma2_gate_up_b4, 1024, 2048, 4)
MOE_MMA2(moe_mma2_down_b1, 2048, 512, 1)
MOE_MMA2(moe_mma2_down_b2, 2048, 512, 2)
MOE_MMA2(moe_mma2_down_b4, 2048, 512, 4)

// ---------------------------------------------------------------------------------------------------------------
// moe_mma3 (2026-12-05): moe_mma with 128 rows per CTA (4 row groups) so each pair's activation fragment, read once
// per chunk by its warp, feeds 8 m-tiles instead of 2 (moe_mma rereads every pair's activations once per 32 rows).
// Per round, warp w decodes chunk base + (w & 1) of row group w >> 1; then every warp runs its 8 pairs over the 2
// chunks of all 4 row groups. Same integer products as moe_gemv / moe_mma.
template <int T>
__device__ __forceinline__ void moe_mma3_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                              int cols, const int* __restrict__ order, int first, int end,
                                              int input_div, const uint2* __restrict__ q,
                                              const float* __restrict__ stats, u16* __restrict__ y,
                                              unsigned char (*sm)[32][MOE_MMA_PAD]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64, g = lane >> 2, t = lane & 3;
    const int rg_mine = warp >> 1, sub = warp & 1, row0 = blockIdx.x * 128;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x * 4 + rg_mine) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += 64) {
        const int mine = batch + warp * 8;
        const int n = max(0, min(8, end - mine));
        const int my_pair = n > 0 ? order[mine + min(g, n - 1)] : order[first];
        const uint2* x = q + static_cast<i64>(my_pair / input_div) * (cols / 4);
        int acc[4][2][2][4] = {};  // [row group][m-tile][plane][c]
        for (int base = 0; base < chunks; base += 2) {
            if (base + sub < chunks) {
                u32 w[T + 1];
                load_chunk<T>(lane_words, base + sub, w);
                decode_chunk<T>(w, [&](u32 levels, int gg) {
                    *reinterpret_cast<u32*>(&sm[warp][lane][4 * gg]) = levels;
                });
            }
            __syncthreads();
            if (n > 0) {
                const int last = min(2, chunks - base);
                for (int c = 0; c < last; ++c) {
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int col = 32 * s + 8 * t;
                        const uint2 b = __ldg(x + ((base + c) * 64 + col) / 4);
                        const uint2 b4 = __ldg(x + ((base + c) * 64 + col + 4) / 4);
#pragma unroll
                        for (int rg = 0; rg < 4; ++rg)
#pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                const uint2 lo = *reinterpret_cast<const uint2*>(&sm[2 * rg + c][16 * m + g][col]);
                                const uint2 hi = *reinterpret_cast<const uint2*>(&sm[2 * rg + c][16 * m + g + 8][col]);
                                mma_u8s8(acc[rg][m][0], lo.x, hi.x, lo.y, hi.y, b.x, b4.x);
                                mma_u8s8(acc[rg][m][1], lo.x, hi.x, lo.y, hi.y, b.y, b4.y);
                            }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int rg = 0; rg < 4; ++rg)
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = 2 * t + (i & 1);
                    if (slot >= n) continue;
                    const int pair = order[mine + slot];
                    const int row = row0 + 32 * rg + 16 * m + g + ((i >> 1) << 3);
                    const float* token = stats + static_cast<i64>(pair / input_div) * 8;
                    y[static_cast<i64>(pair) * rows + row] =
                        float_to_bf16(output_float(acc[rg][m][0][i], acc[rg][m][1][i], token, scales[row]));
                }
    }
}

#define MOE_MMA3(NAME, ROWS, COLS)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_start, const int* order, int input_div, const uint2* q, const float* stats, u16* y) {   \
        __shared__ __align__(16) unsigned char sm[8][32][MOE_MMA_PAD];                                                \
        const int expert = blockIdx.y, first = group_start[expert], end = group_start[expert + 1];                     \
        if (first >= end) return;                                                                                     \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_mma3_body<T>(words + word_offset[expert], scales + static_cast<i64>(expert) * ROWS, ROWS,     \
                                     COLS, order, first, end, input_div, q, stats, y, sm))                            \
    }
MOE_MMA3(moe_mma3_gate_up, 1024, 2048)
MOE_MMA3(moe_mma3_down, 2048, 512)
MOE_MMA2(moe_mma2_gate_up_b8, 1024, 2048, 8)
MOE_MMA2(moe_mma2_down_b8, 2048, 512, 8)

// ---------------------------------------------------------------------------------------------------------------
// moe_mma4 (2026-12-05): moe_mma's lockstep rounds (8 warps decode 8 chunks, one decode per weight per 64-pair batch),
// but the MMA work of a round is spread over all 8 warps whatever the pair count: with P = n-tiles in the batch
// (rounded up to 1, 2, 4 or 8), warp w takes n-tile w % P and the round's chunks c with c % (8 / P) == w / P. Warps
// sharing an n-tile add their partial sums into shared int32 accumulators at the end of the batch (no adds for P = 8).
template <int T>
__device__ __forceinline__ void moe_mma4_body(const u32* __restrict__ words, const float* __restrict__ scales, int rows,
                                              int cols, const int* __restrict__ order, int first, int end,
                                              int input_div, const uint2* __restrict__ q,
                                              const float* __restrict__ stats, u16* __restrict__ y,
                                              unsigned char (*sm)[32][MOE_MMA_PAD], int (*red)[32][64]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, chunks = cols / 64, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 32;
    const u32* lane_words = words + static_cast<i64>(blockIdx.x) * row_words(cols, T) * 32 + lane;
    for (int batch = first; batch < end; batch += 64) {
        const int n_total = min(64, end - batch), tiles = (n_total + 7) >> 3;
        const int P = tiles > 4 ? 8 : tiles > 2 ? 4 : tiles > 1 ? 2 : 1, ways = 8 / P;
        const int tile = warp % P, way = warp / P;
        const int mine = batch + tile * 8, n = tile < tiles ? min(8, n_total - tile * 8) : 0;
        const int my_pair = n > 0 ? order[mine + min(g, n - 1)] : order[first];
        const uint2* x = q + static_cast<i64>(my_pair / input_div) * (cols / 4);
        if (ways > 1) {
            for (int i = threadIdx.x; i < 2 * 32 * 64; i += blockDim.x) (&red[0][0][0])[i] = 0;
        }
        int acc[2][2][4] = {};
        for (int base = 0; base < chunks; base += 8) {
            const int chunk = base + warp;
            if (chunk < chunks) {
                u32 w[T + 1];
                load_chunk<T>(lane_words, chunk, w);
                decode_chunk<T>(w, [&](u32 levels, int gg) {
                    *reinterpret_cast<u32*>(&sm[warp][lane][4 * gg]) = levels;
                });
            }
            __syncthreads();
            if (n > 0) {
                const int last = min(8, chunks - base);
                for (int c = way; c < last; c += ways) {
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int col = 32 * s + 8 * t;
                        const uint2 b = __ldg(x + ((base + c) * 64 + col) / 4);
                        const uint2 b4 = __ldg(x + ((base + c) * 64 + col + 4) / 4);
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            const uint2 lo = *reinterpret_cast<const uint2*>(&sm[c][16 * m + g][col]);
                            const uint2 hi = *reinterpret_cast<const uint2*>(&sm[c][16 * m + g + 8][col]);
                            mma_u8s8(acc[m][0], lo.x, hi.x, lo.y, hi.y, b.x, b4.x);
                            mma_u8s8(acc[m][1], lo.x, hi.x, lo.y, hi.y, b.y, b4.y);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (ways == 1) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = 2 * t + (i & 1);
                    if (slot >= n) continue;
                    const int pair = order[mine + slot];
                    const int row = row0 + 16 * m + g + ((i >> 1) << 3);
                    const float* token = stats + static_cast<i64>(pair / input_div) * 8;
                    y[static_cast<i64>(pair) * rows + row] =
                        float_to_bf16(output_float(acc[m][0][i], acc[m][1][i], token, scales[row]));
                }
        } else {
            if (n > 0) {
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int slot = 2 * t + (i & 1), r = 16 * m + g + ((i >> 1) << 3);
                        if (slot >= n) continue;
                        atomicAdd(&red[0][r][tile * 8 + slot], acc[m][0][i]);
                        atomicAdd(&red[1][r][tile * 8 + slot], acc[m][1][i]);
                    }
            }
            __syncthreads();
            for (int i = threadIdx.x; i < 32 * n_total; i += blockDim.x) {
                const int r = i & 31, slot = i >> 5, pair = order[batch + slot];
                const float* token = stats + static_cast<i64>(pair / input_div) * 8;
                y[static_cast<i64>(pair) * rows + row0 + r] =
                    float_to_bf16(output_float(red[0][r][slot], red[1][r][slot], token, scales[row0 + r]));
            }
            __syncthreads();
        }
    }
}

#define MOE_MMA4(NAME, ROWS, COLS)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        NAME(const u32* words, const i64* word_offset, const u8* expert_bits, const float* scales,                    \
             const int* group_start, const int* order, int input_div, const uint2* q, const float* stats, u16* y) {   \
        __shared__ __align__(16) unsigned char sm[8][32][MOE_MMA_PAD];                                                \
        __shared__ int red[2][32][64];                                                                                \
        const int expert = blockIdx.y, first = group_start[expert], end = group_start[expert + 1];                     \
        if (first >= end) return;                                                                                     \
        SWITCH_BITS(expert_bits[expert],                                                                              \
                    moe_mma4_body<T>(words + word_offset[expert], scales + static_cast<i64>(expert) * ROWS, ROWS,     \
                                     COLS, order, first, end, input_div, q, stats, y, sm, red))                       \
    }
MOE_MMA4(moe_mma4_gate_up, 1024, 2048)
MOE_MMA4(moe_mma4_down, 2048, 512)

// ---------------------------------------------------------------------------------------------------------------
// w8a16_gemv (2026-12-05): y[M, N] = x[M, K] @ W^T for M <= 8 (decode), W as stored by compressed-tensors
// pack-quantized INT8: bytes b = w + 128, row-major [N, K]; scales bf16 [N, K / 128] (group 128). Each weight byte is
// read once; lane l of a warp takes 16 contiguous columns per step (one group), R rows per warp, fp32 accumulation,
// warp-shuffle reduction. Grid (N / (8 R)), block 256.
template <int M, int R>
__device__ __forceinline__ void w8a16_gemv_body(const uint4* __restrict__ w, const u16* __restrict__ scales,
                                                const u16* __restrict__ x, u16* __restrict__ y, int n, int k) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row0 = (blockIdx.x * 8 + warp) * R;
    const int steps = k / 16, groups = k / 128;
    float acc[M][R] = {};
    for (int i = lane; i < steps; i += 32) {
        float xv[M][16];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 a = __ldg(reinterpret_cast<const uint4*>(x + static_cast<i64>(m) * k + 16 * i));
            const uint4 b = __ldg(reinterpret_cast<const uint4*>(x + static_cast<i64>(m) * k + 16 * i + 8));
            const u32 h[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv[m][2 * j] = __int_as_float(h[j] << 16);
                xv[m][2 * j + 1] = __int_as_float(h[j] & 0xFFFF0000u);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= n) continue;
            const uint4 wv = __ldg(w + static_cast<i64>(row) * steps + i);
            const float s = bf16_to_float(scales[static_cast<i64>(row) * groups + (16 * i) / 128]);
            const u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
            float part[M] = {};
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float wf = static_cast<float>(static_cast<int>((ws[q] >> (8 * b)) & 255u) - 128);
#pragma unroll
                    for (int m = 0; m < M; ++m) part[m] = fmaf(wf, xv[m][4 * q + b], part[m]);
                }
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m][r] = fmaf(part[m], s, acc[m][r]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[m][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < n) y[static_cast<i64>(m) * n + row0 + r] = float_to_bf16(v);
        }
}

#define W8A16_GEMV(M, R)                                                                                             \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        w8a16_gemv_m##M(const uint4* w, const u16* scales, const u16* x, u16* y, int n, int k) {                      \
        w8a16_gemv_body<M, R>(w, scales, x, y, n, k);                                                                 \
    }
W8A16_GEMV(1, 4)
W8A16_GEMV(2, 4)
W8A16_GEMV(4, 2)
W8A16_GEMV(8, 2)

// ---------------------------------------------------------------------------------------------------------------
// router_gemv (2026-12-05): the MoE router y[M, N] = x[M, K] @ W[N, K]^T, bf16 in, fp32 (or bf16) out, M <= 16 (decode).
// cuBLAS ran it at ~145 GB/s (7 us for 256 x 2048) on the decode critical path. One CTA per output row: thread t takes
// 8 contiguous columns per pass (one uint4 of W, issued up front), sums every token's dot in fp32, then a warp shuffle
// and a shared-memory reduction over the 8 warps.
template <bool BF16_OUT>
__device__ __forceinline__ void router_gemv_body(const u16* __restrict__ x, const u16* __restrict__ w, void* y, int m,
                                                 int n, int k) {
    constexpr int MAXM = 16;
    __shared__ float red[8][MAXM];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
    const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<i64>(row) * k);
    const int steps = k / 8;
    float acc[MAXM];
#pragma unroll
    for (int t = 0; t < MAXM; ++t) acc[t] = 0.0f;
    for (int i = tid; i < steps; i += 256) {
        const uint4 wv = __ldg(wr + i);
        const u32 wh[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int t = 0; t < MAXM; ++t) {
            if (t >= m) break;
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<i64>(t) * k) + i);
            const u32 xh[4] = {xv.x, xv.y, xv.z, xv.w};
            float s = acc[t];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s = fmaf(__int_as_float(wh[j] << 16), __int_as_float(xh[j] << 16), s);
                s = fmaf(__int_as_float(wh[j] & 0xFFFF0000u), __int_as_float(xh[j] & 0xFFFF0000u), s);
            }
            acc[t] = s;
        }
    }
#pragma unroll
    for (int t = 0; t < MAXM; ++t) {
        if (t >= m) break;
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < m) {
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += red[q][tid];
        if (BF16_OUT) reinterpret_cast<u16*>(y)[static_cast<i64>(tid) * n + row] = float_to_bf16(v);
        else reinterpret_cast<float*>(y)[static_cast<i64>(tid) * n + row] = v;
    }
}
extern "C" __global__ void __launch_bounds__(256) router_gemv_f32(const u16* x, const u16* w, float* y, int m, int n,
                                                                  int k) {
    router_gemv_body<false>(x, w, y, m, n, k);
}
extern "C" __global__ void __launch_bounds__(256) router_gemv_bf16(const u16* x, const u16* w, u16* y, int m, int n,
                                                                   int k) {
    router_gemv_body<true>(x, w, y, m, n, k);
}
