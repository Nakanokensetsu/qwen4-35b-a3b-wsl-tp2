"""Benchmark the long-input expert kernels with realistic routing (top-8 of 256 experts, this rank owns 128;
the other rank's slots are -1). Median of R timed calls (CUDA events) per variant; outputs must be identical.
Runs next to the live server on GPU 1, so expect noise: compare medians.
usage: CUDA_VISIBLE_DEVICES=1 python bench_moe_mma.py N [R=20] [L=3]
"""

import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4_s_plugin"))
from qwen4_s import ops  # noqa: E402
from qwen4_s.package import open_package  # noqa: E402

N = int(sys.argv[1])
R = int(sys.argv[2]) if len(sys.argv) > 2 else 20
L = int(sys.argv[3]) if len(sys.argv) > 3 else 3
dev = torch.device("cuda", 0)
pkg = open_package(os.environ.get("MIRAI_DIR", "models/mirai-s"))
ex = ops.Experts(pkg, f"model.language_model.layers.{L}.mlp.experts", dev, list(range(128)))
ops.compile_all()
torch.manual_seed(0)
x = (torch.randn(N, 2048, device=dev) * 0.5).to(torch.bfloat16)
w, gid = torch.topk(torch.softmax(torch.randn(N, 256, device=dev), -1), k=8, dim=-1)
ids = torch.where(gid < 128, gid, torch.full_like(gid, -1)).to(torch.int32).contiguous()
w = w.contiguous()


def bench(setup):
    setup()
    out = ex.fused(x, w, ids)
    times = []
    for _ in range(R):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        ex.fused(x, w, ids)
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return out, statistics.median(times)


def kind(name, forced_b=None):
    def setup():
        ops.MOE_KERNEL = name
        ops.FORCE_B = forced_b
    return setup


ref, t_ref = bench(kind("mma"))
print(f"N={N} pairs/expert={N * 8 / 256:.0f}  mma {t_ref:.3f} ms")
for b in (2,):
    out, t = bench(kind("mma2", b))
    print(f"  mma2 B={b}: {t:.3f} ms  equal={torch.equal(out, ref)}")
for k in ("mma3", "mma4"):
    out, t = bench(kind(k))
    print(f"  {k}: {t:.3f} ms  equal={torch.equal(out, ref)}")
