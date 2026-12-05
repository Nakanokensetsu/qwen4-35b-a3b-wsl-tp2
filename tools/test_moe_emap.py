"""pairs(emap) の照合: vLLM の全体番号 + 対応表で呼んだ結果が、Python で番号を変換してから呼んだ結果とビット一致するか。GPU1。"""
import os
import sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4_s_plugin"))
from qwen4_s import ops
from qwen4_s.package import open_package
dev = torch.device("cuda", 0)
pkg = open_package(os.environ.get("MIRAI_DIR", "models/mirai-s"))
for rank in (0, 1):
    local = list(range(128)) if rank == 0 else list(range(128, 256))
    ex = ops.Experts(pkg, "model.language_model.layers.3.mlp.experts", dev, local)
    ops.compile_all()
    emap = torch.full((256,), -1, dtype=torch.int32, device=dev)
    emap[torch.tensor(local, device=dev)] = torch.arange(128, dtype=torch.int32, device=dev)
    torch.manual_seed(rank)
    for tokens in (1, 3, 8, 24):
        x = (torch.randn(tokens, 2048, device=dev) * 0.5).bfloat16()
        w, gid = torch.topk(torch.softmax(torch.randn(tokens, 256, device=dev), -1), 8, -1)
        gid = gid.to(torch.int32).contiguous(); w = w.contiguous()
        ref = ex.pairs(x, w, emap[gid.long()].to(torch.int32).contiguous())
        got = ex.pairs(x, w, gid, emap)
        print(f"rank{rank} tokens={tokens}: 一致 {torch.equal(ref, got)}")
    del ex; torch.cuda.empty_cache()
