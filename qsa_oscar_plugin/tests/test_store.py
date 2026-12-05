"""(a) OSCAR store kernel vs the pure-torch format reference."""

import common  # noqa: F401  (sets up the CPU interpreter)
import torch
from common import K3V2, build_problem, errs, fmt_errs, make_cache, on_device
from ref import decode_kv, encode_kv

from qsa_oscar.ops import qsa_oscar_store
from qsa_oscar.oscar_kv import OscarFormat


def run(fmt: OscarFormat, seed: int = 0, hk: int = 2):
    gen = torch.Generator().manual_seed(seed)
    prob = build_problem(gen, seq_lens=(21, 40), page=16, hk=hk)
    raw, cache = make_cache(prob["num_blocks"], hk, prob["page"], fmt.slot)
    slots = prob["slots"].clone()
    slots[3] = -1  # padded token: must not be written
    slots[7] = -1
    k, v = prob["k"], prob["v"]
    on_device(lambda c, *a: qsa_oscar_store(a[0], a[1], c, a[2], a[3]), raw, cache, k, v, slots, fmt)

    # Stray writes: padding bytes between blocks keep their 0xAB fill.
    page_bytes = hk * prob["page"] * fmt.slot
    stride_b = cache.stride(0)
    pad_ok = all(
        bool((raw[b * stride_b + page_bytes : (b + 1) * stride_b] == 0xAB).all())
        for b in range(prob["num_blocks"])
    )
    valid = slots >= 0
    blk, off = slots.clamp(min=0) // prob["page"], slots.clamp(min=0) % prob["page"]
    # Records of the two skipped tokens stay zero.
    skipped_zero = all(bool((cache[blk[t], :, off[t]] == 0).all()) for t in (3, 7))

    res = {}
    for h in range(hk):
        got = cache[blk[valid], h, off[valid]]  # (n, slot) bytes written by Triton
        ref = encode_kv(k[valid, h].float(), v[valid, h].float(), fmt.kbits, fmt.vbits)
        byte_eq = (got == ref).float().mean().item()
        rec_eq = (got == ref).all(1).float().mean().item()
        kd, vd = decode_kv(got, fmt.kbits, fmt.vbits, fmt.head_dim)
        kr, vr = decode_kv(ref, fmt.kbits, fmt.vbits, fmt.head_dim)
        res[h] = dict(
            byte_eq=byte_eq,
            rec_eq=rec_eq,
            k_vs_ref=errs(kd, kr),
            v_vs_ref=errs(vd, vr),
            k_quant=errs(kd, k[valid, h].float()),
            v_quant=errs(vd, v[valid, h].float()),
            k_cos=torch.nn.functional.cosine_similarity(kd, k[valid, h].float(), 1).mean().item(),
            v_cos=torch.nn.functional.cosine_similarity(vd, v[valid, h].float(), 1).mean().item(),
        )
    return pad_ok, skipped_zero, res


def main():
    ok = True
    for name, fmt in [
        ("K3V2", K3V2),
        ("K2V2", OscarFormat(2, 2, 1024, 256, 0)),
        ("K4V3", OscarFormat(4, 3, 256, 256, 0)),
    ]:
        pad_ok, skipped_zero, res = run(fmt)
        print(f"[store {name}] slot={fmt.slot}B  no stray writes={pad_ok}  skipped slots untouched={skipped_zero}")
        ok &= pad_ok and skipped_zero
        for h, r in res.items():
            print(f"  head {h}: bytes equal to torch ref {r['byte_eq']*100:.3f}%  whole records {r['rec_eq']*100:.2f}%")
            print(f"    decode(kernel bytes) vs decode(ref bytes): K {fmt_errs(r['k_vs_ref'])}")
            print(f"                                               V {fmt_errs(r['v_vs_ref'])}")
            print(f"    quantization error vs bf16 input: K {fmt_errs(r['k_quant'])} cos={r['k_cos']:.4f}")
            print(f"                                      V {fmt_errs(r['v_quant'])} cos={r['v_cos']:.4f}")
            ok &= r["byte_eq"] > 0.999 and r["k_vs_ref"]["max_abs"] < 0.05 * r["k_vs_ref"]["ref_mean_abs"] + 1e-3
    print("STORE TEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
