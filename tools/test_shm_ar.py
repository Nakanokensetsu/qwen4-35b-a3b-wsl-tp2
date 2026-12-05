"""2枚のGPU(別プロセス)の all-reduce を、ホストの共有メモリ(/dev/shm を cudaHostRegister で両GPUから直接読み書き)
経由の1カーネルでやる試作。NCCL と速さ・結果を比べる。WSL2 では GPU 同士の直接通信(P2P)が無いので NCCL もホスト経由。
usage: python test_shm_ar.py   (GPU0 と GPU1 を1プロセスずつ使う。本番と同居するので使うメモリは数十MB)
"""
import ctypes
import glob
import mmap
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SHM = "/dev/shm/qwen4_shm_ar_test"
SLOT = 1 << 20
BLOCKS = int(os.environ.get("AR_BLOCKS", "16"))  # 1 rank, 1 buffer: up to 512K bf16
SIZE = 8192 + 4 * SLOT

SRC = r"""
typedef unsigned short bf16;
__device__ __forceinline__ float b2f(bf16 v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ bf16 f2b(float f) {
    unsigned u = __float_as_uint(f);
    u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
    return (bf16)(u >> 16);
}
// grid of B blocks, each owns a contiguous chunk with its own flag; n bf16 values (multiple of 8)
extern "C" __global__ void shm_ar(const bf16* __restrict__ x, bf16* __restrict__ y, int n, unsigned lo, unsigned hi,
                                  int rank, int* counter, int slot) {
    char* base = (char*)(((unsigned long long)hi << 32) | lo);
    __shared__ int s_seq;
    if (threadIdx.x == 0) s_seq = counter[blockIdx.x] + 1;
    __syncthreads();
    const int seq = s_seq, buf = seq & 1;
    volatile int* flag_mine = (volatile int*)(base + (rank * 64 + blockIdx.x) * 32);
    volatile int* flag_peer = (volatile int*)(base + ((1 - rank) * 64 + blockIdx.x) * 32);
    uint4* mine = (uint4*)(base + 8192 + (size_t)(buf * 2 + rank) * slot);
    const volatile uint4* peer = (const volatile uint4*)(base + 8192 + (size_t)(buf * 2 + 1 - rank) * slot);
    const uint4* xv = (const uint4*)x;
    const int nv = n / 8, per = (nv + gridDim.x - 1) / gridDim.x;
    const int b0 = blockIdx.x * per, b1 = min(nv, b0 + per);
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) mine[i] = xv[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag_mine = seq;
        __threadfence_system();
        while (*flag_peer < seq) {}
        counter[blockIdx.x] = seq;
    }
    __syncthreads();
    uint4* yv = (uint4*)y;
    const uint4* pv = (const uint4*)peer;
    for (int i0 = b0 + threadIdx.x; i0 < b1; i0 += 4 * blockDim.x) {
        uint4 bb[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) { int i = i0 + u * blockDim.x; if (i < b1) bb[u] = __ldcv(pv + i); }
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
"""


def cudart():
    lib = glob.glob(os.path.dirname(torch.__file__) + "/../nvidia/cu13/lib/libcudart.so*")[0]
    return ctypes.CDLL(lib)


def worker(rank: int):
    torch.cuda.set_device(0)  # CUDA_VISIBLE_DEVICES は親で rank ごとに設定済み
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29591", rank=rank, world_size=2)
    rt = cudart()
    fd = os.open(SHM, os.O_RDWR)
    m = mmap.mmap(fd, SIZE)
    host = ctypes.addressof(ctypes.c_char.from_buffer(m))
    assert rt.cudaHostRegister(ctypes.c_void_p(host), ctypes.c_size_t(SIZE), ctypes.c_uint(1 | 2)) == 0
    dptr = ctypes.c_void_p()
    assert rt.cudaHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(host), 0) == 0
    lo, hi = dptr.value & 0xFFFFFFFF, dptr.value >> 32
    binary, _ = torch.cuda._utils._nvrtc_compile(SRC, "shm_ar", nvcc_options=["-std=c++17"])
    k = torch.cuda._utils._cuda_load_module(binary).shm_ar
    counter = torch.zeros(64, dtype=torch.int32, device="cuda")
    dist.barrier()

    def shm_ar(x):
        y = torch.empty_like(x)
        nb = max(1, min(BLOCKS, x.numel() // 8 // 128))
        k(grid=(nb, 1, 1), block=(128, 1, 1), args=[x, y, x.numel(), lo, hi, rank, counter, SLOT])
        return y

    for n in (2048, 8192, 32768, 49152, 131072):
        torch.manual_seed(rank * 100 + n)
        x = torch.randn(n, device="cuda").bfloat16()
        ref = x.clone()
        dist.all_reduce(ref)
        y = shm_ar(x)
        torch.cuda.synchronize()
        exact = torch.equal(y, ref)
        maxdiff = (y.float() - ref.float()).abs().max().item()
        res = {}
        for name, fn in (("nccl", lambda: dist.all_reduce(x.clone())), ("shm", lambda: shm_ar(x))):
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(200):
                    fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) / 200 * 1e6)
            res[name] = statistics.median(ts)
        # 連続でなく1回ずつ(待ちのある本番に近い): CUDA graph で 80 回並べた場合の1回あたり
        g = torch.cuda.CUDAGraph()
        xs = x.clone()
        with torch.cuda.graph(g):
            for _ in range(80):
                xs = shm_ar(xs) * 0.5
        torch.cuda.synchronize()
        dist.barrier()
        t = time.perf_counter()
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        graph_us = (time.perf_counter() - t) / 20 / 80 * 1e6
        if rank == 0:
            print(f"n={n:6d} ({n * 2 // 1024} KiB): NCCL {res['nccl']:6.1f} µs  共有メモリ {res['shm']:6.1f} µs  "
                  f"(graph内 {graph_us:5.1f} µs/回)  NCCLと完全一致 {exact} 最大差 {maxdiff:.2e}", flush=True)
    dist.barrier()
    rt.cudaHostUnregister(ctypes.c_void_p(host))
    dist.destroy_process_group()


def main(rank):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    worker(rank)


if __name__ == "__main__":
    fd = os.open(SHM, os.O_CREAT | os.O_RDWR)
    os.ftruncate(fd, SIZE)
    os.write(fd, b"\0" * 8192)
    mp.start_processes(main, nprocs=2, start_method="spawn")
    os.unlink(SHM)
