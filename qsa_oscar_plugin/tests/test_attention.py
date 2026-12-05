"""(b) OSCAR sparse attention vs a dequantize-then-softmax torch reference,
(b') the same with the recent-window int8 staging enabled,
(c) the original BF16 QSA Triton kernel vs the same torch reference (validates
    that the reference encodes QSA's semantics: count column, -1 entries, inert
    rows, BF16 rounding before the sigmoid gate, split-K merge)."""

import common  # noqa: F401
import torch
from common import DEVICE, K3V2, build_problem, dev, errs, fmt_errs, make_cache, on_device, selected
from ref import decode_kv, sparse_attention_ref, staged_kv

from qsa_oscar import oscar_kv
from qsa_oscar.ops import qsa_oscar_sparse_attention, qsa_oscar_store
from qsa_oscar.oscar_kv import OscarFormat


def cache_rows_decoded(prob, cache, fmt):
    """Per-token decoded K/V (total, hk, d) read back from the cache bytes."""
    slots = prob["slots"]
    blk, off = slots // prob["page"], slots % prob["page"]
    ks, vs = [], []
    for h in range(prob["hk"]):
        rec = cache[blk, h, off]
        k, v = decode_kv(rec, fmt.kbits, fmt.vbits, fmt.head_dim)
        ks.append(k)
        vs.append(v)
    return torch.stack(ks, 1), torch.stack(vs, 1)


def run_oscar(seed, hk, splits, block_n, window=False):
    gen = torch.Generator().manual_seed(seed)
    prob = build_problem(gen, hk=hk, page=16)
    fmt = OscarFormat(3, 2, recent=32, head_dim=256, sink=0) if window else K3V2
    raw, cache = make_cache(prob["num_blocks"], hk, prob["page"], fmt.slot)
    win = stage = None
    if window:
        win = oscar_kv.OscarWindow(fmt, prob["num_blocks"], prob["page"], rows=4, device=DEVICE)
        # 3 requests x 3 window pages but only 4 rows: some pages stay unstaged
        win.update(dev(prob["block_table"]), dev(torch.tensor(prob["seq_lens"], dtype=torch.int32)))
        stage = win.alloc_stage(hk, DEVICE)
    on_device(lambda c, k, v, s: qsa_oscar_store(k, v, c, s, fmt, win, stage),
              raw, cache, prob["k"], prob["v"], prob["slots"])

    k_tok, v_tok = cache_rows_decoded(prob, cache, fmt)
    n_staged = 0
    if window:
        # Tokens whose page owns a staging row use the int8 copy.
        blk = prob["slots"] // prob["page"]
        page_map, row_owner = win.page_map.cpu(), win.row_owner.cpu()
        row = page_map[blk].long()
        staged = (row >= 0) & (row_owner[row.clamp(min=0)].long() == blk)
        n_staged = int(staged.sum())
        ks8, vs8 = [], []
        for h in range(hk):
            a, b = staged_kv(prob["k"][:, h], prob["v"][:, h])
            ks8.append(a)
            vs8.append(b)
        ks8, vs8 = torch.stack(ks8, 1), torch.stack(vs8, 1)
        k_tok = torch.where(staged[:, None, None], ks8, k_tok)
        v_tok = torch.where(staged[:, None, None], vs8, v_tok)

    ksel, vsel, valid = selected(prob, k_tok, v_tok)
    ref = sparse_attention_ref(prob["q"], ksel, vsel, valid, prob["gate"], 256**-0.5)
    out = torch.full_like(prob["q"], 7.0)
    out.zero_()
    on_device(
        lambda c, q, i, bt, t2r, o, g: qsa_oscar_sparse_attention(
            q, c, i, bt, t2r, o, output_gate=g, fmt=fmt, win=win, stage=stage,
            block_n=block_n, num_splits=splits),
        raw, cache, prob["q"], prob["indices"], prob["block_table"], prob["token_to_req"],
        out, prob["gate"], out_cpu=out,
    )
    # Also: the reference fed with the exact bf16 K/V (quantization effect, info only)
    ksel_x, vsel_x, _ = selected(prob, prob["k"].float(), prob["v"].float())
    ref_exact = sparse_attention_ref(prob["q"], ksel_x, vsel_x, valid, prob["gate"], 256**-0.5)
    empty_rows_zero = bool((out[-2:] == 0).all())
    return errs(out, ref), errs(out, ref_exact), empty_rows_zero, n_staged, prob["k"].shape[0]


def run_bf16_original(seed, hk, use_prefill_config):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    gen = torch.Generator().manual_seed(seed)
    prob = build_problem(gen, hk=hk, page=16)
    d = prob["d"]
    kv = torch.zeros(prob["num_blocks"], hk, prob["page"], 2 * d, dtype=torch.bfloat16)
    blk, off = prob["slots"] // prob["page"], prob["slots"] % prob["page"]
    for h in range(hk):
        kv[blk, h, off, :d] = prob["k"][:, h]
        kv[blk, h, off, d:] = prob["v"][:, h]
    key_cache, value_cache = kv.transpose(1, 2).split(d, dim=-1)
    out = torch.zeros_like(prob["q"])
    if DEVICE == "cpu":
        qsa_sparse_paged_attention(
            prob["q"], key_cache, value_cache, prob["indices"], prob["block_table"],
            prob["token_to_req"], use_prefill_config, out, output_gate=prob["gate"],
        )
    else:
        kvd = kv.to(DEVICE)
        kcd, vcd = kvd.transpose(1, 2).split(d, dim=-1)
        od = dev(out)
        qsa_sparse_paged_attention(
            dev(prob["q"]), kcd, vcd, dev(prob["indices"]), dev(prob["block_table"]),
            dev(prob["token_to_req"]), use_prefill_config, od, output_gate=dev(prob["gate"]),
        )
        out.copy_(od.cpu())
    ksel, vsel, valid = selected(prob, prob["k"].float(), prob["v"].float())
    ref = sparse_attention_ref(prob["q"], ksel, vsel, valid, prob["gate"], d**-0.5)
    return errs(out, ref), bool((out[-2:] == 0).all())


def main():
    ok = True
    print("(c) original BF16 QSA kernel vs torch reference")
    for hk, upc in [(1, False), (2, True)]:
        e, z = run_bf16_original(1, hk, upc)
        print(f"  Hk={hk} GQA=8 use_prefill_config={upc}: {fmt_errs(e)} empty/inert rows zero={z}")
        ok &= e["max_norm"] < 0.1 and e["mean_norm"] < 0.01 and z

    print("(b) OSCAR K3V2 sparse kernel vs dequantize+softmax torch reference")
    for hk, splits, bn in [(1, 1, 16), (1, 3, 16), (2, 1, 32), (2, 4, 16)]:
        e, ex, z, _, _ = run_oscar(2, hk, splits, bn)
        print(f"  Hk={hk} splits={splits} BLOCK_N={bn}: {fmt_errs(e)} empty/inert rows zero={z}")
        print(f"      (info only; random Gaussian data, not a quality measure) vs unquantized attention: {fmt_errs(ex)}")
        ok &= e["max_norm"] < 0.1 and e["mean_norm"] < 0.01 and z

    print("(b') OSCAR K3V2 + recent-window staging (recent=32, 4 staging rows)")
    for hk, splits, bn in [(1, 1, 16), (2, 3, 16)]:
        e, ex, z, n_staged, total = run_oscar(3, hk, splits, bn, window=True)
        print(f"  Hk={hk} splits={splits} BLOCK_N={bn}: staged tokens {n_staged}/{total}: {fmt_errs(e)} zero={z}")
        print(f"      (info only; random Gaussian data, not a quality measure) vs unquantized attention: {fmt_errs(ex)}")
        ok &= e["max_norm"] < 0.1 and e["mean_norm"] < 0.01 and z and n_staged > 0
    print("ATTENTION TEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
