"""Build the hybrid Qwen4-35B-A3B model directory:
routed experts = Mirai S trellis (read by the qwen4_s plugin, expert parallel),
every other weight = halofx W8A16 INT8 (compressed-tensors) and its bf16 tensors (vision, embed, lm_head, HC, norms).

usage: python make_hybrid.py   (paths below)
The directory holds symlinks to the dense halofx files and the Mirai trellis / n-gram files, plus a config.json whose
quantization_config is halofx's compressed-tensors config with quant_method "qwen4_s_hybrid" and the Mirai package
path, and the tokenizer / processor files.
"""

import json
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("MODELS_ROOT", "models"))
MIRAI, HALOFX, OFFICIAL, OUT = ROOT / "mirai-s", ROOT / "halofx-int8", ROOT / "Qwen4-35B-A3B-config", ROOT / "hybrid"
OUT.mkdir(exist_ok=True)

config = json.loads((MIRAI / "config.json").read_text())  # qwen4_exp naming (vLLM 0.34)
quant = json.loads((HALOFX / "config.json").read_text())["quantization_config"]
quant["quant_method"] = "qwen4_s_hybrid"
quant["qwen4_s_package"] = str(MIRAI)  # trellis experts + int4 n-gram table
config["quantization_config"] = quant
# The rotary cos/sin cache is sized by max_position_embeddings (1,048,576 -> 128 MiB per GPU). We serve at most 131,072
# tokens, so size it for that (QWEN4_MAX_POS overrides; the RoPE frequencies themselves are unchanged).
config["text_config"]["max_position_embeddings"] = int(os.environ.get("QWEN4_MAX_POS", "131072"))
(OUT / "config.json").write_text(json.dumps(config, indent=2))

# QWEN4_HC_INT8=1: hyper-connection linears as W8A16 INT8 (tools/make_hc_int8.py), so drop them from the ignore list
HC_INT8 = os.environ.get("QWEN4_HC_INT8", "1") == "1"
DENSE = HALOFX / ("dense-hcint8" if HC_INT8 else "dense")
if HC_INT8:
    import re

    hc = re.compile(r"\.layers\.\d+\.(attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)$")
    quant["ignore"] = [x for x in quant["ignore"] if not hc.search(x)]
    (OUT / "config.json").write_text(json.dumps(config, indent=2))

# weights vLLM loads: the dense files only (the index limits the loader to them)
dense = json.loads((DENSE / "dense.index.json").read_text())["weight_map"]
for f in sorted(set(dense.values())):
    link = OUT / f
    if link.is_symlink():
        link.unlink()
    link.symlink_to(DENSE / f)
for stale in OUT.glob("dense-*.safetensors"):
    if stale.name not in set(dense.values()):
        stale.unlink()
for stale in OUT.glob("hc-int8.safetensors"):
    if stale.name not in set(dense.values()):
        stale.unlink()
(OUT / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": dense}, indent=1))

# Mirai package files the plugin reads directly
for name in ["trellis.safetensors.index.json"] + [p.name for p in MIRAI.glob("trellis-*.safetensors")] + ["ngram-int4"]:
    link = OUT / name
    if not link.exists():
        link.symlink_to(MIRAI / name)

# tokenizer / chat template (Mirai, served with vLLM 0.34) + processor configs (official) for images
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
          "generation_config.json"]:
    if (MIRAI / f).exists():
        shutil.copy(MIRAI / f, OUT / f)
for f in ["preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"]:
    if (OFFICIAL / f).exists():
        shutil.copy(OFFICIAL / f, OUT / f)
print("built", OUT, "dense files", len(set(dense.values())))
print(sorted(os.listdir(OUT))[:12], "...")
