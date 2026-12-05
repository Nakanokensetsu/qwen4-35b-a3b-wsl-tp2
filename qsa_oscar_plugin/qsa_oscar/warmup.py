# SPDX-License-Identifier: Apache-2.0
"""Compile the OSCAR QSA kernels before serving (replaces the stock QSA
sparse-attention warmup for OSCAR caches). Reads/writes nothing: all
selections are empty and all store slots are -1."""

from __future__ import annotations

import torch

from .backend import oscar_format
from .ops import qsa_oscar_sparse_attention, qsa_oscar_store, select_config


def warmup_oscar_qsa(kv_cache, *, num_query_heads, selection_width, cache_dtype):
    hk = kv_cache.shape[1]
    # head_dim from the slot width (the two supported dims give distinct slots)
    fmt = next(
        f for f in (oscar_format(cache_dtype, hd) for hd in (256, 128))
        if f.slot == kv_cache.shape[-1]
    )
    dev = kv_cache.device
    d = fmt.head_dim
    warmed = []
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    for rows in (1, 128):  # split-K + merge, and the direct-output variant
        q = torch.zeros((rows, num_query_heads, d), dtype=torch.bfloat16, device=dev)
        idx = torch.full((rows, selection_width + 1), -1, dtype=torch.int32, device=dev)
        idx[:, -1] = 0
        t2r = torch.zeros(rows, dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        qsa_oscar_sparse_attention(
            q, kv_cache, idx, block_table, t2r, out, output_gate=torch.zeros_like(q), fmt=fmt
        )
        warmed.append(select_config(rows, hk, selection_width))
    k = torch.zeros((1, hk, d), dtype=torch.bfloat16, device=dev)
    qsa_oscar_store(k, k, kv_cache, torch.full((1,), -1, dtype=torch.int64, device=dev), fmt)
    return tuple(warmed)
