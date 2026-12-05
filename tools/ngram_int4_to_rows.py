"""Pack Mirai S's int4 n-gram table (ngram-int4/shard_NNN.safetensors: codes uint8 [rows, 64] + scales bf16 [rows])
into one file of 66-byte records (64 code bytes, then the bf16 scale) for SSD lookup by qwen4_s.model.NgramInt4DiskTable.

usage: python ngram_int4_to_rows.py <package dir> <out file>
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

src, dst = Path(sys.argv[1]) / "ngram-int4", Path(sys.argv[2])
files = sorted(src.glob("shard_*.safetensors"))
assert len(files) == 128, len(files)
tmp = dst.with_suffix(".partial")
total = 0
with open(tmp, "wb") as out:
    for f in files:
        with safe_open(str(f), "pt") as h:
            codes = h.get_tensor("codes")
            scales = h.get_tensor("scales")
        assert codes.dtype == torch.uint8 and codes.shape[1] == 64 and scales.dtype == torch.bfloat16
        rec = np.empty((codes.shape[0], 66), dtype=np.uint8)
        rec[:, :64] = codes.numpy()
        rec[:, 64:] = scales.view(torch.uint8).numpy().reshape(-1, 2)
        out.write(rec.tobytes())
        total += codes.shape[0]
os.replace(tmp, dst)
print("rows", total, "bytes", os.path.getsize(dst))
