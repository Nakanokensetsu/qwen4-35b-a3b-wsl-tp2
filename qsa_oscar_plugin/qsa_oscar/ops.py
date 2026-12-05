# SPDX-License-Identifier: Apache-2.0
"""OSCAR-packed KV cache kernels for Qwen4Exp QSA (sparse full attention).

Record format: identical to production OSCAR (``oscar_kv.py`` in this package, a
verbatim copy): per (token, KV head) one ``slot``-byte record
``[K record (krec bytes) | V record]``, each record = Hadamard-rotated, clipped,
2/3/4-bit asymmetric codes in bit planes + fp16 scale + fp16 min. For head_dim
256, K3V2 = 100 + 68 = 168 bytes.

Cache view: the vLLM 0.34 per-layer view ``[num_blocks, Hk, page, slot]`` uint8
(the generic ``[B, H, N, C]`` view; any layout, only the strides differ).

Kernels:
  * ``qsa_oscar_store``: quantize + store K/V (reuses ``oscar_kv._quant_vec``);
    optionally also writes the int8 recent-window staging copy (``oscar_kv``
    window semantics, unchanged).
  * ``qsa_oscar_sparse_attention``: same contract as
    ``ops.qsa.qsa_sparse_paged_attention`` (packed selection buffer with a
    trailing count column, logical token indices resolved through the block
    table, sigmoid output gate, BF16 rounding before the gate), but reads OSCAR
    records. Q is rotated in-kernel; scores use
    ``scale * (q_rot . code) + min * sum(q_rot)`` (no K dequant); P.V uses
    ``(p*scale) . code + sum(p*min)``; the per-split output is rotated back
    (H = H^T = H^-1) in-kernel, so the QSA split-K merge kernel is reused as is.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

from . import oscar_kv
from .oscar_kv import OscarFormat, _code, _code_hash, _fwht, _planes, _quant_vec

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    libdevice = None

# Programs per launch the split-K heuristic aims for (RTX 5070: 48 SMs).
TARGET_PROGRAMS = 96
MAX_SPLITS = 32


def cache_strides(kv_cache: torch.Tensor, slot: int) -> tuple[int, int, int]:
    """(block, head, position) byte strides of a ``[B, Hk, page, slot]`` uint8 view."""
    if kv_cache.ndim != 4 or kv_cache.dtype != torch.uint8:
        raise ValueError("OSCAR QSA cache must be a uint8 [blocks, Hk, page, slot] view")
    if kv_cache.shape[3] != slot or kv_cache.stride(3) != 1:
        raise ValueError(
            f"OSCAR QSA cache rows must be {slot} contiguous bytes, got "
            f"shape {tuple(kv_cache.shape)} stride {kv_cache.stride()}"
        )
    return kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)


# ------------------------------------------------------------------ store
@triton.jit
def _qsa_oscar_store_kernel(
    K,
    V,
    SLOTMAP,
    KV,
    PAGE_MAP,
    ROW_OWNER,
    STK,
    STV,
    SSC,
    CHK,
    s_kn,
    s_kh,
    s_vn,
    s_vh,
    s_kvb,
    s_kvh,
    s_st_r,
    s_st_h,
    s_chk_r,
    s_chk_h,
    num_slots,
    PAGE: tl.constexpr,
    NEED_K: tl.constexpr,
    NEED_V: tl.constexpr,
    KBITS: tl.constexpr,
    VBITS: tl.constexpr,
    KREC: tl.constexpr,
    S_POS: tl.constexpr,
    D: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
):
    """Grid (N, Hk), one warp per token-head. Same as oscar_kv._oscar_store_kernel,
    plus an upper slot bound and the staging write behind a constexpr."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(SLOTMAP + t).to(tl.int64)
    valid = (slot >= 0) & (slot < num_slots)
    safe = tl.maximum(slot, 0)
    blk = safe // PAGE
    off = safe % PAGE
    base = KV + blk * s_kvb + h * s_kvh + off * S_POS + tl.zeros([1], tl.int64)
    kr, kw = _quant_vec(K + t * s_kn + h * s_kh, base, valid, NEED_K, KBITS, D)
    vr, _ = _quant_vec(V + t * s_vn + h * s_vh, base + KREC, valid, NEED_V, VBITS, D)
    if HAS_WINDOW:
        row = tl.load(PAGE_MAP + blk, mask=valid, other=-1)
        stage = valid & (row >= 0)
        stage = stage & (tl.load(ROW_OWNER + row, mask=stage, other=-1) == blk)
        row = row.to(tl.int64)
        st = row * s_st_r + h * s_st_h + off * D + tl.arange(0, D)[None, :]
        ks = libdevice.div_rn(tl.maximum(tl.max(tl.abs(kr), 1), 1e-8), 127.0)
        vs = libdevice.div_rn(tl.maximum(tl.max(tl.abs(vr), 1), 1e-8), 127.0)
        tl.store(
            STK + st,
            libdevice.rint(libdevice.div_rn(kr, ks[:, None])).to(tl.int8),
            mask=stage,
        )
        tl.store(
            STV + st,
            libdevice.rint(libdevice.div_rn(vr, vs[:, None])).to(tl.int8),
            mask=stage,
        )
        sc = row * s_chk_r + h * s_chk_h + off + tl.zeros([1], tl.int64)
        tl.store(SSC + 2 * sc, ks, mask=stage)
        tl.store(SSC + 2 * sc + 1, vs, mask=stage)
        tl.store(CHK + sc, kw, mask=stage)


def qsa_oscar_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    fmt: OscarFormat,
    win: "oscar_kv.OscarWindow | None" = None,
    stage: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """key/value (N, Hk, D) unrotated (post norm/RoPE); kv_cache [B, Hk, page, slot]."""
    n = min(key.shape[0], value.shape[0], slot_mapping.shape[0])
    hk = key.shape[1]
    if n == 0:
        return
    if key.shape[2] != fmt.head_dim or value.shape[2] != fmt.head_dim:
        raise ValueError("OSCAR QSA store: head_dim mismatch")
    if key.stride(2) != 1 or value.stride(2) != 1:
        raise ValueError("OSCAR QSA store: K/V last dim must be contiguous")
    if kv_cache.shape[1] != hk:
        raise ValueError("OSCAR QSA store: KV head count mismatch")
    s_blk, s_head, s_pos = cache_strides(kv_cache, fmt.slot)
    page = kv_cache.shape[2]
    has_window = win is not None and stage is not None
    if has_window:
        stk, stv, ssc, chk = stage
        page_map, row_owner = win.page_map, win.row_owner
        st_strides = (stk.stride(0), stk.stride(1), chk.stride(0), chk.stride(1))
    else:
        stk = stv = ssc = chk = page_map = row_owner = kv_cache  # never read
        st_strides = (0, 0, 0, 0)
    _qsa_oscar_store_kernel[(n, hk)](
        key,
        value,
        slot_mapping,
        kv_cache,
        page_map,
        row_owner,
        stk,
        stv,
        ssc,
        chk,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        s_blk,
        s_head,
        *st_strides,
        kv_cache.shape[0] * page,
        PAGE=page,
        NEED_K=fmt.need_k,
        NEED_V=fmt.need_v,
        KBITS=fmt.kbits,
        VBITS=fmt.vbits,
        KREC=fmt.krec,
        S_POS=s_pos,
        D=fmt.head_dim,
        HAS_WINDOW=has_window,
        num_warps=1,
    )


# ------------------------------------------------------- sparse attention
@triton.jit
def _staged2(
    base,
    blk,
    off,
    valid,
    PAGE_MAP,
    ROW_OWNER,
    CHK,
    s_chk_r,
    s_chk_h,
    h,
    KBITS: tl.constexpr,
    W: tl.constexpr,
):
    """oscar_kv._staged with the scale/min word read as two 16-bit halves, so the
    record only needs 2-byte alignment (a packed QSA page is not guaranteed to
    start on a 4-byte boundary)."""
    SO: tl.constexpr = W + W // 2 if KBITS == 3 else (2 * W if KBITS == 4 else W)
    row = tl.load(PAGE_MAP + blk, mask=valid, other=-1)
    has = valid & (row >= 0)
    owner = tl.load(ROW_OWNER + row, mask=has, other=-1)
    chk = tl.load(
        CHK + row.to(tl.int64) * s_chk_r + h * s_chk_h + off, mask=has, other=0
    )
    w_lo = tl.load(
        (base + SO).to(tl.pointer_type(tl.int16), bitcast=True), mask=has, other=1
    )
    w_hi = tl.load(
        (base + SO + 2).to(tl.pointer_type(tl.int16), bitcast=True), mask=has, other=0
    )
    word = (w_lo.to(tl.int32) & 0xFFFF) | (w_hi.to(tl.int32) << 16)
    lo = tl.load(
        base[:, None] + tl.arange(0, W)[None, :], mask=has[:, None], other=0
    ).to(tl.int32)
    return row.to(tl.int64), has & (owner == blk) & (chk == (word ^ _code_hash(lo, W)))


@triton.jit
def _deq_chunk(st_ptr, ss, ok, lo, hi, sc, mn, offs_j, C: tl.constexpr, BITS: tl.constexpr, W: tl.constexpr):
    """(BN, W) fp16 chunk C: the int8 staged copy where ok, else code*scale+min."""
    x = (tl.load(st_ptr + C * W, mask=ok[:, None], other=0).to(tl.float32) * ss[:, None])
    deq = _code(lo, hi, offs_j, C, BITS).to(tl.float32) * sc[:, None] + mn[:, None]
    return tl.where(ok[:, None], x, deq).to(tl.float16)


@triton.jit(do_not_specialize=["num_rows", "num_requests", "num_splits", "num_cache_blocks"])
def _qsa_oscar_sparse_kernel(
    q_ptr,
    kv_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    PAGE_MAP,
    ROW_OWNER,
    STK,
    STV,
    SSC,
    CHK,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    softmax_scale,
    stride_q_row,
    stride_q_head,
    s_kvb,
    s_kvh,
    stride_indices_row,
    stride_table_req,
    s_st_r,
    s_st_h,
    s_chk_r,
    s_chk_h,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    num_splits,
    page_table_width,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KBITS: tl.constexpr,
    VBITS: tl.constexpr,
    KREC: tl.constexpr,
    S_POS: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
) -> None:
    """Grid (rows, Hk, num_splits). Mirrors _qsa_sparse_paged_gqa_splitk_kernel."""
    W: tl.constexpr = HEAD_DIM // 4
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    offs_j = tl.arange(0, W)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets < GROUP_SIZE

    # Rotate Q into the cache's Hadamard basis (fp32), then split it into the
    # four W-wide chunks that pair with the four 2-bit code planes.
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    qr = _fwht(query, BLOCK_M, HEAD_DIM).to(tl.float16)
    # (M, 4, W) -> (M, W, 2[c1], 2[c0]) with c = 2*c1 + c0
    qs = tl.reshape(tl.permute(tl.reshape(qr, (BLOCK_M, 4, W)), (0, 2, 1)), (BLOCK_M, W, 2, 2))
    q_even, q_odd = tl.split(qs)  # c0 = 0 / 1, each (M, W, 2[c1])
    q0, q2 = tl.split(q_even)
    q1, q3 = tl.split(q_odd)
    qsum = tl.sum(
        q0.to(tl.float32) + q1.to(tl.float32) + q2.to(tl.float32) + q3.to(tl.float32), 1
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    a0 = tl.zeros((BLOCK_M, W), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_M, W), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_M, W), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_M, W), dtype=tl.float32)
    am = tl.zeros((BLOCK_M,), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634  # exp2 domain, as in QSA
    kv_head_base = kv_ptr + kv_head * s_kvh

    num_tiles = tl.cdiv(TOPK, BLOCK_N)
    tile_end = tl.minimum(num_tiles, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, num_splits):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < page_table_width)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, page_table_width - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        base = kv_head_base + safe_page * s_kvb + page_offset.to(tl.int64) * S_POS

        use_staged = False
        # Defined on both paths: Triton compiles the `if use_staged:` body even when HAS_WINDOW is off.
        srow = tl.zeros_like(page_offset)
        ok = valid & (page_offset < 0)
        if HAS_WINDOW:
            srow, ok = _staged2(
                base, safe_page, page_offset, valid, PAGE_MAP, ROW_OWNER, CHK,
                s_chk_r, s_chk_h, kv_head, KBITS, W,
            )
            use_staged = tl.max(ok.to(tl.int32), 0) > 0
        if use_staged:
            # Tile touches the recent window: dequantize to fp16 (staged int8
            # where trusted, else codes) and run plain dots, as oscar_kv's
            # window tiles do.
            fb = valid & (ok == 0)
            st = (srow * s_st_r + kv_head * s_st_h + page_offset * HEAD_DIM)[:, None] + offs_j[None, :]
            sci = srow * s_chk_r + kv_head * s_chk_h + page_offset
            kss = tl.load(SSC + 2 * sci, mask=ok, other=0.0)
            vss = tl.load(SSC + 2 * sci + 1, mask=ok, other=0.0)
            lo, hi, sc, mn = _planes(base, offs_j, fb, KBITS, W)
            s = tl.dot(q0, tl.trans(_deq_chunk(STK + st, kss, ok, lo, hi, sc, mn, offs_j, 0, KBITS, W)))
            s = tl.dot(q1, tl.trans(_deq_chunk(STK + st, kss, ok, lo, hi, sc, mn, offs_j, 1, KBITS, W)), s)
            s = tl.dot(q2, tl.trans(_deq_chunk(STK + st, kss, ok, lo, hi, sc, mn, offs_j, 2, KBITS, W)), s)
            s = tl.dot(q3, tl.trans(_deq_chunk(STK + st, kss, ok, lo, hi, sc, mn, offs_j, 3, KBITS, W)), s)
            scores = tl.where(valid[None, :], s * score_scale, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            p = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            lo, hi, sc, mn = _planes(base + KREC, offs_j, fb, VBITS, W)
            pp = p.to(tl.float16)
            a0 = tl.dot(pp, _deq_chunk(STV + st, vss, ok, lo, hi, sc, mn, offs_j, 0, VBITS, W), a0 * alpha[:, None])
            a1 = tl.dot(pp, _deq_chunk(STV + st, vss, ok, lo, hi, sc, mn, offs_j, 1, VBITS, W), a1 * alpha[:, None])
            a2 = tl.dot(pp, _deq_chunk(STV + st, vss, ok, lo, hi, sc, mn, offs_j, 2, VBITS, W), a2 * alpha[:, None])
            a3 = tl.dot(pp, _deq_chunk(STV + st, vss, ok, lo, hi, sc, mn, offs_j, 3, VBITS, W), a3 * alpha[:, None])
            am = am * alpha
        else:
            # Codes only: score = scale*(q.code) + min*sum(q); no dequant.
            lo, hi, sc, mn = _planes(base, offs_j, valid, KBITS, W)
            dq = tl.dot(q0, tl.trans(_code(lo, hi, offs_j, 0, KBITS)))
            dq = tl.dot(q1, tl.trans(_code(lo, hi, offs_j, 1, KBITS)), dq)
            dq = tl.dot(q2, tl.trans(_code(lo, hi, offs_j, 2, KBITS)), dq)
            dq = tl.dot(q3, tl.trans(_code(lo, hi, offs_j, 3, KBITS)), dq)
            scores = (dq * sc[None, :] + qsum[:, None] * mn[None, :]) * score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            p = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            lo, hi, sc, mn = _planes(base + KREC, offs_j, valid, VBITS, W)
            ps = (p * sc[None, :]).to(tl.float16)
            a0 = tl.dot(ps, _code(lo, hi, offs_j, 0, VBITS), a0 * alpha[:, None])
            a1 = tl.dot(ps, _code(lo, hi, offs_j, 1, VBITS), a1 * alpha[:, None])
            a2 = tl.dot(ps, _code(lo, hi, offs_j, 2, VBITS), a2 * alpha[:, None])
            a3 = tl.dot(ps, _code(lo, hi, offs_j, 3, VBITS), a3 * alpha[:, None])
            am = am * alpha + tl.sum(p * mn[None, :], 1)
        normalizer = normalizer * alpha + tl.sum(p, axis=1)
        max_value = next_max

    # Back to (M, D) in the rotated basis, add the min term, rotate back.
    acc = tl.join(tl.join(a0, a2), tl.join(a1, a3))  # (M, W, 2[c1], 2[c0])
    acc = tl.reshape(tl.permute(tl.reshape(acc, (BLOCK_M, W, 4)), (0, 2, 1)), (BLOCK_M, HEAD_DIM))
    acc = acc + am[:, None]
    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    normalized_output = _fwht(acc * inv_normalizer[:, None], BLOCK_M, HEAD_DIM)
    normalized_output = tl.where(has_values[:, None], normalized_output, 0.0)
    output_mask = head_mask[:, None]
    if DIRECT_OUT:
        # Same epilogue as QSA's NUM_SPLITS == 1 path.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_mask,
        )


def select_config(num_rows: int, num_kv_heads: int, selection_width: int, block_n: int | None = None, num_splits: int | None = None):
    """(block_n, num_warps, num_splits). Untuned: splits fill ~TARGET_PROGRAMS."""
    if block_n is None:
        block_n = 32
    num_tiles = triton.cdiv(selection_width, block_n)
    if num_splits is None:
        num_splits = max(1, min(MAX_SPLITS, -(-TARGET_PROGRAMS // (num_rows * num_kv_heads))))
    num_splits = max(1, min(num_splits, num_tiles))
    return block_n, 4, num_splits


def qsa_oscar_sparse_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    *,
    output_gate: torch.Tensor,
    fmt: OscarFormat,
    softmax_scale: float | None = None,
    win: "oscar_kv.OscarWindow | None" = None,
    stage: tuple[torch.Tensor, ...] | None = None,
    block_n: int | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Sparse GQA over an OSCAR-packed paged cache.

    q (rows, Hq, D) bf16 unrotated; kv_cache [blocks, Hk, page, slot] uint8;
    logical_indices [rows, TOPK + 1] int32 (last column = valid count);
    block_table [reqs, width] int32; token_to_req [rows] int32;
    out / output_gate (rows, Hq, D) bf16.
    """
    if q.ndim != 3 or logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("OSCAR QSA: invalid Q / index shapes")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("OSCAR QSA: invalid metadata shapes")
    if logical_indices.shape[1] < 2:
        raise ValueError("OSCAR QSA: packed indices need selection + count columns")
    head_dim = q.shape[2]
    if head_dim != fmt.head_dim or head_dim not in oscar_kv.SUPPORTED_HEAD_DIMS:
        raise ValueError(f"OSCAR QSA: head_dim {head_dim} unsupported")
    hk = kv_cache.shape[1]
    if q.shape[1] % hk:
        raise ValueError("OSCAR QSA: query heads must be a multiple of KV heads")
    assert q.dtype == torch.bfloat16 and out.dtype == q.dtype and out.shape == q.shape
    assert logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
    assert q.stride(2) == 1 and out.stride(2) == 1
    assert logical_indices.stride(1) == 1 and block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    assert output_gate.is_contiguous()
    gate = output_gate.view_as(q)
    if not q.shape[0]:
        return out
    s_blk, s_head, s_pos = cache_strides(kv_cache, fmt.slot)
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    group_size = q.shape[1] // hk
    # tl.dot needs M >= 16 on tensor cores; padded heads are masked.
    block_m = max(16, triton.next_power_of_2(group_size))
    selection_width = logical_indices.shape[1] - 1
    block_n, num_warps, splits = select_config(
        q.shape[0], hk, selection_width, block_n, num_splits
    )
    direct = splits == 1
    if direct:
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty((splits, *q.shape), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((splits, q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
    has_window = win is not None and stage is not None
    if has_window:
        stk, stv, ssc, chk = stage
        page_map, row_owner = win.page_map, win.row_owner
        st_strides = (stk.stride(0), stk.stride(1), chk.stride(0), chk.stride(1))
    else:
        stk = stv = ssc = chk = page_map = row_owner = kv_cache  # never read
        st_strides = (0, 0, 0, 0)
    _qsa_oscar_sparse_kernel[(q.shape[0], hk, splits)](
        q,
        kv_cache,
        logical_indices,
        block_table,
        token_to_req,
        page_map,
        row_owner,
        stk,
        stv,
        ssc,
        chk,
        partial_output,
        partial_lse,
        out,
        gate,
        float(softmax_scale),
        q.stride(0),
        q.stride(1),
        s_blk,
        s_head,
        logical_indices.stride(0),
        block_table.stride(0),
        *st_strides,
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        q.shape[0],
        kv_cache.shape[0],
        block_table.shape[0],
        splits,
        block_table.shape[1],
        TOPK=selection_width,
        PAGE_SIZE=kv_cache.shape[2],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        KBITS=fmt.kbits,
        VBITS=fmt.vbits,
        KREC=fmt.krec,
        S_POS=s_pos,
        HAS_WINDOW=has_window,
        DIRECT_OUT=direct,
        num_warps=num_warps,
        num_stages=1,
    )
    if direct:
        return out
    # Unrotated fp32 partials + log2 LSE: exactly QSA's merge contract.
    from vllm.models.qwen4_exp.nvidia.ops.qsa import _qsa_merge_splitk_kernel

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        gate,
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        q.shape[0],
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=splits,
        BLOCK_SPLITS=triton.next_power_of_2(splits),
        num_warps=2,
        num_stages=1,
    )
    return out


__all__ = [
    "OscarFormat",
    "cache_strides",
    "qsa_oscar_sparse_attention",
    "qsa_oscar_store",
    "select_config",
]
