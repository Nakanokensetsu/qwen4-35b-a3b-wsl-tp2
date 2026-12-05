"""2枚のGPUの小さい all-reduce を、ホストの共有メモリ経由の1カーネルで行う(QWEN4_SHM_AR=1、2026-12-05)。

WSL2 では GPU 同士の直接通信(P2P)が無く、NCCL の1回が生成時 25〜60 µs かかる(層ごとに2回 x 40層 = 1トークン80回)。
ここでは /dev/shm の領域を両プロセスで cudaHostRegister(mapped) し、各GPUのカーネルが
  1) 自分の部分和を共有領域へ書く → 2) 旗を立てる → 3) 相手の旗を待つ → 4) 相手の部分和を読んで足す
を1回の起動で行う。CUDA graph にそのまま入る(ホスト側の処理なし)。足し算は fp32 で行い bf16 に丸めるので、
2ランクとも同じ値になり、NCCL(bf16, 2ランク)とビット一致する(tools/test_shm_ar.py)。
実測(本番と同居, graph内): 4 KiB 8.8 µs / 16 KiB 13 µs / 64 KiB 29 µs / 96 KiB 40 µs。
対象: world_size 2 の通信グループ(TP / EP)、bf16、連続、MAX_BYTES 以下。それ以外は元の経路(NCCL / ar_int8)。

安全のための決まり:
- ブロック数は常に BLOCKS 固定(全ブロックが毎回旗を交換する)。ブロック b の旗の通し番号は両ランクで常に等しい。
- 書き込み先は通し番号の偶奇で2面を交互に使う。相手の次の旗が立った時点で、相手の前回のカーネルは(同じストリーム順で)
  全ブロック終わっているので、2つ前の面を上書きしてよい。
- 通し番号は int の差で比べる(折り返しても正しい)。
"""

import ctypes
import glob
import mmap
import os
import uuid

import torch

ENABLED = os.environ.get("QWEN4_SHM_AR", "0") == "1"
MAX_BYTES = int(os.environ.get("QWEN4_SHM_AR_MAX_BYTES", str(32 << 10)))  # 256KiB だと長文の読み込みが 3.25→3.66 秒に悪化(2026-12-05)。32KiB(8行)までが得
BLOCKS = 16
THREADS = 128
HEADER = 2 * 64 * 32  # flags: [rank][block] each on its own 32-byte line
SLOT = MAX_BYTES

SOURCE = r"""
typedef unsigned short bf16;
__device__ __forceinline__ float b2f(bf16 v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ bf16 f2b(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffff) ? 0x40 : 0));  // inf / nan
    u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
    return (bf16)(u >> 16);
}
extern "C" __global__ void shm_allreduce(const bf16* __restrict__ x, bf16* __restrict__ y, int n, unsigned lo,
                                         unsigned hi, int rank, int* counter, int slot) {
    char* base = (char*)(((unsigned long long)hi << 32) | lo);
    __shared__ int s_seq;
    if (threadIdx.x == 0) s_seq = counter[blockIdx.x] + 1;
    __syncthreads();
    const int seq = s_seq, buf = seq & 1;
    volatile int* flag_mine = (volatile int*)(base + (rank * 64 + blockIdx.x) * 32);
    volatile int* flag_peer = (volatile int*)(base + ((1 - rank) * 64 + blockIdx.x) * 32);
    uint4* mine = (uint4*)(base + %(header)d + (size_t)(buf * 2 + rank) * slot);
    const uint4* peer = (const uint4*)(base + %(header)d + (size_t)(buf * 2 + 1 - rank) * slot);
    const uint4* xv = (const uint4*)x;
    const int nv = n / 8, per = (nv + gridDim.x - 1) / gridDim.x;
    const int b0 = blockIdx.x * per, b1 = min(nv, b0 + per);
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) mine[i] = xv[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag_mine = seq;
        __threadfence_system();
        while ((int)(*flag_peer - seq) < 0) {}
        counter[blockIdx.x] = seq;
    }
    __syncthreads();
    uint4* yv = (uint4*)y;
    for (int i0 = b0 + threadIdx.x; i0 < b1; i0 += 4 * blockDim.x) {
        uint4 bb[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) { int i = i0 + u * blockDim.x; if (i < b1) bb[u] = __ldcv(peer + i); }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = i0 + u * blockDim.x;
            if (i >= b1) break;
            uint4 a = xv[i];
            const bf16* pa = (const bf16*)&a; const bf16* pb = (const bf16*)&bb[u];
            uint4 o; bf16* po = (bf16*)&o;
            #pragma unroll
            for (int j = 0; j < 8; j++) po[j] = f2b(b2f(pa[j]) + b2f(pb[j]));
            yv[i] = o;
        }
    }
}
""" % {"header": HEADER}

_kernel = None
_used = False


def _cudart():
    import torch as _t

    lib = glob.glob(os.path.dirname(_t.__file__) + "/../nvidia/cu13/lib/libcudart.so*")
    return ctypes.CDLL(lib[0] if lib else "libcudart.so")


def kernel():
    global _kernel
    if _kernel is None:
        binary, _ = torch.cuda._utils._nvrtc_compile(SOURCE, "shm_allreduce", nvcc_options=["-std=c++17"])
        _kernel = torch.cuda._utils._cuda_load_module(binary).shm_allreduce
    return _kernel


class ShmAllReduce:
    """One per world-size-2 communicator. Construction is collective (broadcast of the shm name on the CPU group)."""

    def __init__(self, cpu_group, rank: int, device: torch.device, tag: str) -> None:
        import torch.distributed as dist

        self.rank = rank
        size = HEADER + 4 * SLOT
        name = [f"/dev/shm/qwen4_shm_ar_{os.getpid()}_{uuid.uuid4().hex[:8]}_{tag.replace(':', '_')}"]
        if rank == 0:
            fd = os.open(name[0], os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
            os.ftruncate(fd, size)
            os.close(fd)
        dist.broadcast_object_list(name, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
        self.path = name[0]
        fd = os.open(self.path, os.O_RDWR)
        self.map = mmap.mmap(fd, size)
        os.close(fd)
        host = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        rt = _cudart()
        with torch.cuda.device(device):
            err = rt.cudaHostRegister(ctypes.c_void_p(host), ctypes.c_size_t(size), ctypes.c_uint(1 | 2))
            if err != 0:
                raise RuntimeError(f"cudaHostRegister failed ({err})")
            dptr = ctypes.c_void_p()
            err = rt.cudaHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(host), 0)
            if err != 0:
                raise RuntimeError(f"cudaHostGetDevicePointer failed ({err})")
            self.lo, self.hi = dptr.value & 0xFFFFFFFF, dptr.value >> 32
            self.counter = torch.zeros(64, dtype=torch.int32, device=device)
            kernel()
        dist.barrier(group=cpu_group)
        if rank == 0:
            os.unlink(self.path)  # both processes hold the mapping; the name is no longer needed
        print(f"shm_ar: {tag} ready (rank {rank}, max {MAX_BYTES} bytes) pid={os.getpid()}", flush=True)

    def applies(self, x: torch.Tensor) -> bool:
        return (x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() % 8 == 0
                and x.numel() * 2 <= MAX_BYTES and x.numel() > 0)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        global _used
        if not _used:
            _used = True
            print(f"shm_ar: first all-reduce, shape={tuple(x.shape)} pid={os.getpid()}", flush=True)
        y = torch.empty_like(x)
        kernel()(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1),
                 args=[x, y, x.numel(), self.lo, self.hi, self.rank, self.counter, SLOT])
        return y


def patch_vllm() -> None:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    if getattr(CudaCommunicator.all_reduce, "_qwen4_shm", False):
        return
    orig_init, orig_ar = CudaCommunicator.__init__, CudaCommunicator.all_reduce

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.shm_ar = None
        if self.world_size == 2 and getattr(self, "device", None) is not None and self.device.type == "cuda":
            try:
                self.shm_ar = ShmAllReduce(self.cpu_group, self.rank_in_group, self.device, self.unique_name or "g")
            except Exception as e:  # noqa: BLE001 - fall back to NCCL on any setup failure (both ranks fail alike)
                print(f"shm_ar: disabled for {self.unique_name}: {e}", flush=True)

    def all_reduce(self, input_):
        shm = getattr(self, "shm_ar", None)
        if shm is not None and shm.applies(input_):
            return shm(input_)
        return orig_ar(self, input_)

    all_reduce._qwen4_shm = True
    CudaCommunicator.__init__ = __init__
    CudaCommunicator.all_reduce = all_reduce
    print(f"shm_ar: CudaCommunicator patched (max {MAX_BYTES} bytes) pid={os.getpid()}", flush=True)
