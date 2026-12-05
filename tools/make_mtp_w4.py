"""先読み(MTP)層の専門家256個(Mirai S では bf16 のまま)を compressed-tensors の 4ビット(群128・対称)に縮め、
models/hybrid/mtp-experts-w4.safetensors に専門家ごとの名前で書き、model.safetensors.index.json に足す。
群ごとに切り詰め率を数通り試して二乗誤差が最小のものを選ぶ(RTN+クリップ探索)。CPUで動く。
usage: python make_mtp_w4.py
"""
import os
import json
import shutil
import time

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors import safe_open
from safetensors.torch import save_file

SRC = os.path.join(os.environ.get("MIRAI_DIR", "models/mirai-s"), "model-00001-of-00001.safetensors")
DST_DIR = os.environ.get("MODEL_DIR", "models/Qwen4-35B-A3B-hybrid-vllm-tp2")
OUT = "mtp-experts-w4.safetensors"
G = 128
RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
torch.set_num_threads(8)


def quant(w: torch.Tensor):
    """w [out, in] float -> (q int8 [-8,7], scale bf16 [out, in/G], 相対誤差)"""
    o, i = w.shape
    g = w.float().view(o, i // G, G)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    best_err = None
    for r in RATIOS:
        s = (amax * r / 7.5).to(torch.bfloat16).float()  # 保存されるのは bf16 なので bf16 に丸めてから選ぶ
        q = (g / s).round().clamp(-8, 7)
        err = ((q * s - g) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_q, best_s = err, q, s
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_q = torch.where(m, q, best_q)
            best_s = torch.where(m, s, best_s)
    rel = (best_err.sum() / (g ** 2).sum()).sqrt().item()
    return best_q.view(o, i).to(torch.int8), best_s.view(o, i // G).to(torch.bfloat16), rel


def main():
    t0 = time.time()
    out = {}
    rels = []
    with safe_open(SRC, "pt") as f:
        gu = f.get_tensor("mtp.layers.0.mlp.experts.gate_up_proj")  # [256, 1024, 2048]: 前半 gate・後半 up
        dn = f.get_tensor("mtp.layers.0.mlp.experts.down_proj")  # [256, 2048, 512]
    n_exp, two_i, _ = gu.shape
    inter = two_i // 2
    for e in range(n_exp):
        parts = {"gate_proj": gu[e, :inter], "up_proj": gu[e, inter:], "down_proj": dn[e]}
        for name, w in parts.items():
            q, s, rel = quant(w)
            rels.append(rel)
            base = f"mtp.layers.0.mlp.experts.{e}.{name}"
            out[f"{base}.weight_packed"] = pack_to_int32(q, 4).contiguous()
            out[f"{base}.weight_scale"] = s.contiguous()
            out[f"{base}.weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
        if e % 32 == 0:
            print(f"expert {e}: 相対誤差 {sum(rels[-3:]) / 3:.4f}  {time.time() - t0:.0f}s", flush=True)
    save_file(out, f"{DST_DIR}/{OUT}", metadata={"format": "pt"})
    idx_path = f"{DST_DIR}/model.safetensors.index.json"
    shutil.copy(idx_path, idx_path + ".bak-mtpw4")
    idx = json.load(open(idx_path))
    for k in out:
        idx["weight_map"][k] = OUT
    json.dump(idx, open(idx_path, "w"), indent=2)
    size = sum(t.numel() * t.element_size() for t in out.values())
    print(f"ALLDONE {len(out)} tensors, {size / 2**30:.3f} GiB, 平均相対誤差 {sum(rels) / len(rels):.4f}, "
          f"最大 {max(rels):.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
