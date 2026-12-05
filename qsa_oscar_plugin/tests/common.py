"""Shared setup: CPU-only Triton interpreter (default), small paged caches,
random selections. TEST_DEVICE=cuda runs the same kernels compiled on a GPU
(only when the GPU is free; never while production is running)."""

import os
import sys

DEVICE = os.environ.get("TEST_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ.setdefault("TRITON_INTERPRET", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the production GPUs
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("TEST_THREADS", "4")))

# Importing the model module first avoids the nvidia/qsa <-> model import cycle.
from vllm.models.qwen4_exp.nvidia import model as _qwen4_model  # noqa: E402,F401

import triton.language as tl  # noqa: E402

from qsa_oscar import oscar_kv as _oscar_kv  # noqa: E402
from qsa_oscar import ops as _ops  # noqa: E402
from qsa_oscar.oscar_kv import OscarFormat  # noqa: E402


class _InterpLibdevice:
    """The Triton interpreter has no libdevice. Same semantics on CPU:
    div_rn = IEEE round-to-nearest division (numpy fp32 '/'), rint = round half
    to even."""

    @staticmethod
    def div_rn(a, b):
        return a / b

    @staticmethod
    def rint(x):
        r = tl.floor(x + 0.5)
        tie = (r - x) == 0.5
        odd = (r - 2.0 * tl.floor(r * 0.5)) != 0.0
        return tl.where(tie & odd, r - 1.0, r)


def _patch_interpreter():
    """Runtime fixes for two Triton 3.8 interpreter bugs (test harness only; the
    venv files are not modified):
      1. tl.dot on bf16 operands multiplies the raw uint16 storage (bf16 is kept
         as uint16 in the interpreter) -> convert bf16 operands to fp32 first.
      2. `bool_block & (reduced_scalar > c)` hands a float32-typed scalar to
         np.bitwise_and -> cast the non-bool side to bool when the other is bool.
    """
    import numpy as np
    from triton.runtime import interpreter as I

    if getattr(I.InterpreterBuilder, "_qsa_oscar_patched", False):
        return
    orig_dot = I.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def fix(h):
            if h.dtype.scalar == tl.bfloat16:
                data = I._convert_float(h.data, tl.bfloat16, tl.float32, None).view(np.float32)
                return I.TensorHandle(data, tl.float32)
            return h

        return orig_dot(self, fix(a), fix(b), d, input_precision, max_num_imprecise_acc)

    def logic(orig):
        def op(self, lhs, rhs):
            if lhs.data.dtype == np.bool_ and rhs.data.dtype != np.bool_:
                rhs = I.TensorHandle(rhs.data.astype(np.bool_), lhs.dtype.scalar)
            elif rhs.data.dtype == np.bool_ and lhs.data.dtype != np.bool_:
                lhs = I.TensorHandle(lhs.data.astype(np.bool_), rhs.dtype.scalar)
            return orig(self, lhs, rhs)

        return op

    I.InterpreterBuilder.create_dot = create_dot
    I.InterpreterBuilder.create_and = logic(I.InterpreterBuilder.create_and)
    I.InterpreterBuilder.create_or = logic(I.InterpreterBuilder.create_or)
    I.InterpreterBuilder._qsa_oscar_patched = True


if os.environ.get("TRITON_INTERPRET") == "1":
    _oscar_kv.libdevice = _InterpLibdevice
    _ops.libdevice = _InterpLibdevice
    _patch_interpreter()


def dev(x):
    return x.to(DEVICE) if isinstance(x, torch.Tensor) else x


def on_device(fn, raw, view, *args, **kwargs):
    """Run a kernel wrapper on DEVICE: the cache (a strided view of ``raw``) is
    mirrored to the device and copied back; other tensor args are moved; tensor
    outputs passed via kwargs['out_cpu'] are copied back."""
    out_cpu = kwargs.pop("out_cpu", None)
    if DEVICE == "cpu":
        return fn(view, *args, **kwargs)
    draw = raw.to(DEVICE)
    dview = torch.as_strided(draw, view.shape, view.stride(), view.storage_offset())
    args = [dev(a) for a in args]
    kwargs = {k: dev(v) for k, v in kwargs.items()}
    res = fn(dview, *args, **kwargs)
    raw.copy_(draw.cpu())
    if out_cpu is not None:
        out_cpu.copy_(res.cpu())
    return res


def make_cache(num_blocks: int, hk: int, page: int, slot: int, pad: int = 2, fill: int = 0xAB):
    """[B, Hk, page, slot] uint8 view whose block stride is padded by ``pad`` bytes
    (like a packed multi-layer block; pad=2 makes every other block start at an
    address that is 2 mod 4). Padding bytes hold ``fill`` to detect stray writes."""
    page_bytes = hk * page * slot
    stride_b = page_bytes + pad
    raw = torch.full((num_blocks * stride_b + 64,), fill, dtype=torch.uint8)
    view = torch.as_strided(raw, (num_blocks, hk, page, slot), (stride_b, page * slot, slot, 1))
    view.zero_()
    return raw, view


def random_kv(n: int, hk: int, d: int, gen: torch.Generator, outliers: bool = True):
    k = torch.randn(n, hk, d, generator=gen)
    v = torch.randn(n, hk, d, generator=gen)
    if outliers:  # a few large channels, as real K has
        ch = torch.randint(0, d, (4,), generator=gen)
        k[..., ch] *= 8.0
    return k.to(torch.bfloat16), v.to(torch.bfloat16)


def build_problem(
    gen: torch.Generator,
    seq_lens=(37, 100, 64),
    page: int = 16,
    hk: int = 1,
    group: int = 8,
    d: int = 256,
    topk: int = 48,
    rows_per_req: int = 3,
):
    """Requests with paged K/V, query rows with indexer-like selections.

    Returns dict with: k, v (total_tokens, hk, d) bf16 per request concatenated,
    req_tok_offset, block_table (int32, -1 padded), slots (per token), q, gate,
    indices (rows, topk+1) int32 with count column, token_to_req, num_blocks.
    """
    num_reqs = len(seq_lens)
    pages_per_req = [-(-L // page) for L in seq_lens]
    width = max(pages_per_req) + 2
    num_blocks = sum(pages_per_req) + 5
    perm = torch.randperm(num_blocks, generator=gen)
    block_table = torch.full((num_reqs, width), -1, dtype=torch.int32)
    used = 0
    for r, n in enumerate(pages_per_req):
        block_table[r, :n] = perm[used : used + n].int()
        used += n
    total = sum(seq_lens)
    k, v = random_kv(total, hk, d, gen)
    req_off = [0]
    for L in seq_lens:
        req_off.append(req_off[-1] + L)
    slots = torch.empty(total, dtype=torch.int64)
    for r, L in enumerate(seq_lens):
        pos = torch.arange(L)
        slots[req_off[r] : req_off[r + 1]] = block_table[r, pos // page].long() * page + pos % page

    rows = []
    for r, L in enumerate(seq_lens):
        for i in range(rows_per_req):
            pos = L - 1 - i * 5  # causal: a row may only see positions <= its own
            rows.append((r, max(pos, 0)))
    nrows = len(rows) + 2
    hq = hk * group
    q = (torch.randn(nrows, hq, d, generator=gen) * 2.0).to(torch.bfloat16)
    gate = torch.randn(nrows, hq, d, generator=gen).to(torch.bfloat16)
    indices = torch.full((nrows, topk + 1), -1, dtype=torch.int32)
    token_to_req = torch.zeros(nrows, dtype=torch.int32)
    for i, (r, pos) in enumerate(rows):
        token_to_req[i] = r
        cand = torch.randperm(pos + 1, generator=gen)[: min(topk, pos + 1)]
        cnt = cand.numel()
        indices[i, :cnt] = cand.int()
        if cnt > 4 and i % 2 == 0:
            indices[i, 1] = -1  # an invalid entry inside the counted range
        # QSA contract: the count column is only the tile-loop bound; entries
        # past it are -1 (the expand kernel guarantees this), never stale data.
        indices[i, topk] = cnt
    # an empty row and an inert (request -1) row
    token_to_req[nrows - 2] = 0
    indices[nrows - 2, topk] = 0
    token_to_req[nrows - 1] = -1
    indices[nrows - 1, :5] = torch.arange(5, dtype=torch.int32)
    indices[nrows - 1, topk] = 5
    return dict(
        k=k, v=v, req_off=req_off, seq_lens=list(seq_lens), block_table=block_table,
        slots=slots, q=q, gate=gate, indices=indices, token_to_req=token_to_req,
        num_blocks=num_blocks, page=page, hk=hk, d=d, topk=topk,
    )


def selected(prob, per_token_k: torch.Tensor, per_token_v: torch.Tensor):
    """Gather (rows, hk, topk, d) K/V from per-token tensors (total, hk, d) in the
    request-local logical order of the selection buffer, and the valid mask."""
    idx = prob["indices"][:, :-1].long()
    cnt = prob["indices"][:, -1].long()
    t2r = prob["token_to_req"].long()
    nrows, topk = idx.shape
    col = torch.arange(topk)[None, :]
    valid = (idx >= 0) & (col < cnt[:, None]) & (t2r[:, None] >= 0)
    off = torch.tensor(prob["req_off"][:-1])[t2r.clamp(min=0)]
    flat = (off[:, None] + idx.clamp(min=0)).clamp(max=per_token_k.shape[0] - 1)
    ks = per_token_k[flat].permute(0, 2, 1, 3)  # (rows, topk, hk, d) -> (rows, hk, topk, d)
    vs = per_token_v[flat].permute(0, 2, 1, 3)
    return ks.float(), vs.float(), valid


def errs(a: torch.Tensor, b: torch.Tensor):
    """Absolute errors, plus errors normalised by the RMS of each reference head
    vector (last dim), which stays meaningful for near-zero entries."""
    d = (a.float() - b.float()).abs()
    ref = b.float().abs().mean().item()
    rms = b.float().pow(2).mean(-1, keepdim=True).sqrt()
    live = (rms > 0).expand_as(d)
    nd = (d / rms.clamp(min=1e-30))[live]
    return dict(max_abs=d.max().item(), mean_abs=d.mean().item(), ref_mean_abs=ref,
                rel_mean=d.mean().item() / max(ref, 1e-12),
                max_norm=nd.max().item() if nd.numel() else 0.0,
                mean_norm=nd.mean().item() if nd.numel() else 0.0,
                exact=(a.float() == b.float()).float().mean().item())


def fmt_errs(e: dict) -> str:
    return (f"max_abs={e['max_abs']:.3e} mean_abs={e['mean_abs']:.3e} "
            f"(|ref| mean {e['ref_mean_abs']:.3e}, rel {e['rel_mean']:.2e}, "
            f"err/rms(head) max {e['max_norm']:.2e} mean {e['mean_norm']:.2e}, "
            f"bit-equal {e['exact']*100:.1f}%)")


K3V2 = OscarFormat(3, 2, recent=1024, head_dim=256, sink=0)
