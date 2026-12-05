"""Pure-torch reference of the OSCAR record format and of QSA sparse attention."""

from __future__ import annotations

import math

import torch

CLIP_K = {2: 0.96, 3: 0.98, 4: 0.99}
CLIP_V = {2: 0.92, 3: 0.96, 4: 0.995}


def need(clip: float, d: int) -> int:
    return d - min(d - 1, int(clip * d))


def scale_offset(bits: int, d: int) -> int:
    w = d // 4
    return w + w // 2 if bits == 3 else (2 * w if bits == 4 else w)


def rec_bytes(bits: int, d: int) -> int:
    return scale_offset(bits, d) + 4


def fwht(x: torch.Tensor) -> torch.Tensor:
    """x (..., D) fp32 -> x @ H (Sylvester, orthonormal), same butterfly order as
    oscar_kv._fwht so the fp32 result is bit-identical."""
    d = x.shape[-1]
    lead = x.shape[:-1]
    x = x.reshape(-1, d).to(torch.float32)
    hs = 1
    while hs < d:
        y = x.reshape(-1, d // (2 * hs), 2, hs)
        a, c = y[:, :, 0, :], y[:, :, 1, :]
        x = torch.stack((a + c, a - c), dim=2).reshape(-1, d)
        hs *= 2
    x = x * (0.0625 if d == 256 else 1.0 / math.sqrt(d))
    return x.reshape(*lead, d)


def quantize(x: torch.Tensor, bits: int, nd: int):
    """x (n, D) -> codes int64 (n, D), sc fp16 (n,), mn fp16 (n,), xr fp32 (n, D)."""
    lv = 2**bits - 1
    xr = fwht(x.to(torch.float32))
    a = xr.abs()
    thr = torch.sort(a, dim=1, descending=True).values[:, nd - 1 : nd]
    xc = torch.minimum(torch.maximum(xr, -thr), thr)
    mn = xc.min(1).values
    sc = torch.clamp(xc.max(1).values - mn, min=1e-8) / lv
    q = torch.clamp(torch.round((xc - mn[:, None]) / sc[:, None]), 0, lv)
    deq = q * sc[:, None] + mn[:, None]
    f = torch.sqrt((xr * xr).sum(1)) / torch.clamp(torch.sqrt((deq * deq).sum(1)), min=1e-8)
    return q.long(), (sc * f).to(torch.float16), (mn * f).to(torch.float16), xr


def pack(codes: torch.Tensor, sc16: torch.Tensor, mn16: torch.Tensor, bits: int) -> torch.Tensor:
    n, d = codes.shape
    w = d // 4
    so = scale_offset(bits, d)
    out = torch.zeros(n, so + 4, dtype=torch.uint8)
    c = codes.reshape(n, 4, w)
    lo = sum(((c[:, k] & 3) << (2 * k)) for k in range(4))
    out[:, :w] = lo.to(torch.uint8)
    if bits == 3:
        cc = c.reshape(n, 4, w // 2, 2)
        hi = sum(((cc[:, k, :, e] >> 2) & 1) << (2 * k + e) for k in range(4) for e in range(2))
        out[:, w : w + w // 2] = hi.to(torch.uint8)
    if bits == 4:
        hi = sum((((c[:, k] >> 2) & 3) << (2 * k)) for k in range(4))
        out[:, w : 2 * w] = hi.to(torch.uint8)
    out[:, so : so + 2] = sc16.view(torch.uint8).reshape(n, 2)
    out[:, so + 2 : so + 4] = mn16.view(torch.uint8).reshape(n, 2)
    return out


def unpack(rec: torch.Tensor, bits: int, d: int):
    """rec (n, >= rec_bytes) uint8 -> codes (n, D) int64, sc fp32, mn fp32."""
    n = rec.shape[0]
    w = d // 4
    so = scale_offset(bits, d)
    lo = rec[:, :w].long()
    dims = torch.arange(d)
    chunk, j = dims // w, dims % w
    codes = (lo[:, j] >> (2 * chunk)) & 3
    if bits == 3:
        hi = rec[:, w : w + w // 2].long()
        codes = codes | (((hi[:, j // 2] >> (2 * chunk + j % 2)) & 1) << 2)
    if bits == 4:
        hi = rec[:, w : 2 * w].long()
        codes = codes | (((hi[:, j] >> (2 * chunk)) & 3) << 2)
    sc = rec[:, so : so + 2].contiguous().view(torch.float16).reshape(n).float()
    mn = rec[:, so + 2 : so + 4].contiguous().view(torch.float16).reshape(n).float()
    return codes, sc, mn


def encode_kv(k: torch.Tensor, v: torch.Tensor, kbits: int, vbits: int):
    """k/v (n, D) -> slot records (n, slot) uint8."""
    d = k.shape[1]
    ck, sk, mk, _ = quantize(k, kbits, need(CLIP_K[kbits], d))
    cv, sv, mv, _ = quantize(v, vbits, need(CLIP_V[vbits], d))
    return torch.cat([pack(ck, sk, mk, kbits), pack(cv, sv, mv, vbits)], 1)


def decode_kv(rec: torch.Tensor, kbits: int, vbits: int, d: int, rotated: bool = False):
    """slot records (n, slot) -> K, V fp32 (n, D) (unrotated unless rotated=True)."""
    krec = rec_bytes(kbits, d)
    ck, sk, mk = unpack(rec[:, :krec], kbits, d)
    cv, sv, mv = unpack(rec[:, krec:], vbits, d)
    kr = ck.float() * sk[:, None] + mk[:, None]
    vr = cv.float() * sv[:, None] + mv[:, None]
    if rotated:
        return kr, vr
    return fwht(kr), fwht(vr)


def staged_kv(k: torch.Tensor, v: torch.Tensor):
    """The int8 recent-window copy a store writes, dequantized (unrotated)."""
    out = []
    for x in (k, v):
        xr = fwht(x.float())
        s = torch.clamp(xr.abs().max(1).values, min=1e-8) / 127.0
        out.append(fwht(torch.round(xr / s[:, None]) * s[:, None]))
    return out


def sparse_attention_ref(
    q: torch.Tensor,  # (rows, Hq, D) bf16
    k_rows: torch.Tensor,  # (rows, Hk, T, D) fp32 selected keys (garbage where invalid)
    v_rows: torch.Tensor,
    valid: torch.Tensor,  # (rows, T) bool
    gate: torch.Tensor,  # (rows, Hq, D) bf16
    scale: float,
) -> torch.Tensor:
    """softmax(q k^T * scale) v over the valid selected rows (fp32/fp64), BF16
    rounding of the attention output, then * sigmoid(gate) in fp32 -> bf16.
    Rows with no valid entry give 0 (QSA's has_values)."""
    rows, hq, d = q.shape
    hk = k_rows.shape[1]
    g = hq // hk
    qf = q.double().reshape(rows, hk, g, d)
    s = torch.einsum("rhgd,rhtd->rhgt", qf, k_rows.double()) * scale
    s = s.masked_fill(~valid[:, None, None, :], float("-inf"))
    has = valid.any(1)
    p = torch.softmax(torch.where(has[:, None, None, None], s, torch.zeros_like(s)), -1)
    p = torch.where(valid[:, None, None, :], p, torch.zeros_like(p))
    o = torch.einsum("rhgt,rhtd->rhgd", p, v_rows.double()).reshape(rows, hq, d)
    o = torch.where(has[:, None, None], o, torch.zeros_like(o))
    o = o.to(torch.bfloat16).float() * torch.sigmoid(gate.float())
    return o.to(torch.bfloat16)
