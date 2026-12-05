"""Copy the non-expert, non-n-gram tensors of a local sharded checkpoint into small safetensors files.

usage: python extract_dense.py <checkpoint dir with model.safetensors.index.json> <out dir>
Writes <out>/dense-NNNNN.safetensors (about 1 GiB each) and <out>/dense.index.json.
"""

import json
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
keep = {k: f for k, f in index.items() if ".mlp.experts." not in k and "ngram_embedding.shard_" not in k}
buf, size, part, names = {}, 0, 0, {}


def flush():
    global buf, size, part
    if buf:
        name = f"dense-{part:05d}.safetensors"
        save_file(buf, str(out / name))
        names.update({k: name for k in buf})
        print(f"{name}: {len(buf)} tensors, {size / 2**30:.2f} GiB", flush=True)
        buf, size, part = {}, 0, part + 1


missing = []
for file in sorted(set(keep.values())):
    path = src / file
    if not path.exists():
        missing += [k for k, f in keep.items() if f == file]
        continue
    with safe_open(str(path), "pt") as h:
        for k in sorted(k for k, f in keep.items() if f == file):
            t = h.get_tensor(k).contiguous()
            buf[k] = t
            size += t.numel() * t.element_size()
            if size > 2**30:
                flush()
flush()
(out / "dense.index.json").write_text(json.dumps({"weight_map": names}, indent=1))
print("done", len(names), "tensors; missing", len(missing), missing[:5])
