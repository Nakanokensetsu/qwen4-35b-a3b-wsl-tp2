"""moe_mma (fused trellis decode + int8 MMA) vs the existing paths, on a few real experts of one layer.

Small on purpose (runs next to the live server): E experts of layer L, N tokens. Compares
  fused  : Experts.fused
  pairs  : Experts.pairs (moe_gemv, exact integer products; <= 128 tokens)
  grouped: Experts.grouped (bf16 expansion + torch._grouped_mm)
fused and pairs should match exactly (same integer dot products); grouped differs by bf16 rounding.
usage: CUDA_VISIBLE_DEVICES=1 python test_moe_mma.py [E=8] [N=96] [L=3]
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4_s_plugin"))
from qwen4_s import ops  # noqa: E402
from qwen4_s.package import open_package  # noqa: E402

E = int(sys.argv[1]) if len(sys.argv) > 1 else 8
N = int(sys.argv[2]) if len(sys.argv) > 2 else 96
L = int(sys.argv[3]) if len(sys.argv) > 3 else 3
dev = torch.device("cuda", 0)
pkg = open_package(os.environ.get("MIRAI_DIR", "models/mirai-s"))
experts = list(range(E))
ex = ops.Experts(pkg, f"model.language_model.layers.{L}.mlp.experts", dev, experts)
ops.compile_all()
torch.manual_seed(0)
x = (torch.randn(N, 2048, device=dev) * 0.5).to(torch.bfloat16)
logits = torch.randn(N, E, device=dev)
w, ids = torch.topk(torch.softmax(logits, -1), k=min(8, E), dim=-1)
ids = ids.to(torch.int32).contiguous()
# some "other rank" slots
ids[::5, -1] = -1
w = w.contiguous()


def run(fn):
    torch.cuda.synchronize()
    t = time.time()
    out = fn(x, w, ids)
    torch.cuda.synchronize()
    return out.float(), (time.time() - t) * 1000


def timed(kind):
    ops.MOE_KERNEL = kind
    run(ex.fused)
    best = 1e9
    for _ in range(5):
        out, t = run(ex.fused)
        best = min(best, t)
    return out, best


old, t_old = timed("mma")
fused, tf = timed("mma2")
grouped, tg = run(ex.grouped)
grouped, tg = run(ex.grouped)
print(f"mma2 {tf:.2f} ms, mma {t_old:.2f} ms, grouped {tg:.2f} ms   mma2==mma: {torch.equal(fused, old)}")
if N * ids.shape[1] <= 1024:
    pairs, tp = run(ex.pairs)
    print("fused vs pairs : max abs diff", (fused - pairs).abs().max().item(), " exact:", torch.equal(fused, pairs))
ref = grouped.abs().mean().item()
print("fused vs grouped: max abs diff", (fused - grouped).abs().max().item(), "mean abs", (fused - grouped).abs().mean().item(),
      "ref mean abs", ref)
print("nan:", torch.isnan(fused).any().item(), " peak mem MiB", torch.cuda.max_memory_allocated() / 2**20)
