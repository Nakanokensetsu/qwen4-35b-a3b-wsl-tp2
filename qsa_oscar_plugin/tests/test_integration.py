"""(d) The monkeypatch layer on CPU: install(), dtype registration, page sizing
(spec + platform alignment hook), the OSCAR impl's do_kv_cache_update/forward
through the QSA impl interface, and the window-updating metadata builder."""

import os

import common  # noqa: F401
import torch
from common import build_problem, errs, fmt_errs, make_cache, selected
from ref import decode_kv, sparse_attention_ref
from types import SimpleNamespace

os.environ["QSA_OSCAR_WINDOW"] = "1"
os.environ["QSA_OSCAR_RECENT"] = "32"

import qsa_oscar  # noqa: E402
from qsa_oscar import backend as B  # noqa: E402
from qsa_oscar import oscar_kv  # noqa: E402
from qsa_oscar.ops import qsa_oscar_sparse_attention, qsa_oscar_store  # noqa: E402

DT = "turboquant_k3v2_oscar"


def main():
    ok = True
    qsa_oscar.install()
    qsa_oscar.install()  # idempotent

    from vllm.config.cache import KV_CACHE_DTYPES
    from vllm.models.qwen4_exp.nvidia import qsa as Q
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec, compute_layer_kv_cache_shape_bytes, get_kv_quant_mode,
    )

    reg = DT in KV_CACHE_DTYPES and STR_DTYPE_TO_TORCH_DTYPE[DT] == torch.uint8
    mode = get_kv_quant_mode(DT)
    print(f"[register] {DT} registered={reg} storage=uint8 quant_mode={mode.name}")
    ok &= reg

    ok_backend = DT in Q.Qwen4ExpQSABackend.supported_kv_cache_dtypes and \
        Q.Qwen4ExpQSABackend.get_builder_cls() is qsa_oscar.OscarQSAMetadataBuilder
    print(f"[backend] accepts {DT}={ok_backend}, builder={Q.Qwen4ExpQSABackend.get_builder_cls().__name__}")
    ok &= ok_backend

    # Layer spec as Qwen4 at TP=2 (1 KV head/rank), and the platform alignment hook.
    fmt = B.oscar_format(DT, 256)
    fake_layer = SimpleNamespace(num_kv_heads=1, head_dim=256, kv_cache_dtype=DT,
                                 impl=SimpleNamespace(fmt=fmt))
    vcfg = SimpleNamespace(cache_config=SimpleNamespace(block_size=64))
    spec = B.oscar_spec(fake_layer, vcfg)
    shape = compute_layer_kv_cache_shape_bytes(spec, 10)
    print(f"[spec] page_size_bytes={spec.page_size_bytes} (= 64 tok x 168 B), view [B,H,N,C]={shape}")
    ok &= spec.page_size_bytes == 64 * 168 and shape == (10, 1, 64, 168)
    bf16_spec = FullAttentionSpec(block_size=64, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
    print(f"       bf16 page {bf16_spec.page_size_bytes} B -> ratio {bf16_spec.page_size_bytes / spec.page_size_bytes:.2f}x")

    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend

    B.LAST_OSCAR_DTYPE = DT
    tq1 = TurboQuantAttentionBackend.customize_spec(
        FullAttentionSpec(block_size=1, num_kv_heads=1, head_size=256, dtype=torch.uint8,
                          kv_quant_mode=mode)
    ).page_size_bytes
    print(f"[platform hook] TurboQuantAttentionBackend.customize_spec per-token page = {tq1} B")
    ok &= tq1 == 168

    # Impl through the QSA impl interface (AttentionImplBase.__new__ needs the
    # DCP group; on CPU without distributed init, set the attrs by hand).
    Impl = qsa_oscar.OscarQSAImpl
    try:
        impl = Impl(16 // 2, 256, 256**-0.5, 1, DT, max_num_seqs=4)
    except Exception as e:  # noqa: BLE001
        print(f"[impl] __new__ needs distributed state ({type(e).__name__}); constructing manually")
        impl = object.__new__(Impl)
        impl.dcp_world_size = 1
        impl.__init__(8, 256, 256**-0.5, 1, DT, max_num_seqs=4)
    print(f"[impl] fmt={impl.fmt} window={impl.use_window}")

    gen = torch.Generator().manual_seed(5)
    prob = build_problem(gen, hk=1, page=16)
    _, cache = make_cache(prob["num_blocks"], 1, prob["page"], fmt.slot)
    _, cache2 = make_cache(prob["num_blocks"], 1, prob["page"], fmt.slot)
    name = "model.layers.3.self_attn.attn"
    layer = SimpleNamespace(layer_name=name, topk_indices_buffer=prob["indices"], kv_cache=cache)

    # Builder: registers the window holder and creates the window eagerly for a
    # bound layer; build() maps window pages.
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata

    ctx = {name: SimpleNamespace(impl=impl, kv_cache=cache, layer_name=name)}
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=DT),
        compilation_config=SimpleNamespace(static_forward_context=ctx),
    )
    Builder = qsa_oscar.OscarQSAMetadataBuilder
    builder = object.__new__(Builder)
    try:
        Builder.__init__(builder, spec, [name], cfg, torch.device("cpu"))
    except Exception as e:  # noqa: BLE001  base builder wants a real VllmConfig
        print(f"[builder] base __init__ needs a real VllmConfig ({type(e).__name__}: {str(e)[:80]}); "
              "exercising the OSCAR part only")
        builder._oscar_holder = oscar_kv.WindowHolder()
        oscar_kv.register_window([name], builder._oscar_holder)
        impl.window_state(ctx[name], cache)
    holder = oscar_kv.get_window(name)
    print(f"[builder] window created eagerly: {holder.win is not None}, rows={holder.win.rows if holder.win else None}")
    ok &= holder.win is not None
    cam = SimpleNamespace(num_reqs=3, block_table_tensor=prob["block_table"],
                          seq_lens=torch.tensor(prob["seq_lens"], dtype=torch.int32))
    holder.win.update(cam.block_table_tensor[: cam.num_reqs], cam.seq_lens[: cam.num_reqs])
    staged_pages = int((holder.win.row_owner[:-1] >= 0).sum())
    print(f"[builder] update(): {staged_pages} pages mapped to staging rows")
    ok &= staged_pages > 0

    md = Qwen4ExpQSAMetadata(num_actual_tokens=prob["q"].shape[0], max_query_len=1,
                             block_table=prob["block_table"], slot_mapping=prob["slots"])
    key, value = prob["k"], prob["v"]
    impl.do_kv_cache_update(layer, key, value, cache, prob["slots"])
    out = torch.full_like(prob["q"], 3.0)
    impl.forward(layer, prob["q"], cache, md, out, token_to_req=prob["token_to_req"],
                 use_prefill_config=False, output_gate=prob["gate"])

    # Same thing through the ops directly (same window/stage objects).
    win, stage = impl.window_state(layer, cache)
    qsa_oscar_store(key, value, cache2, prob["slots"], impl.fmt, None, None)
    same_codes = bool((cache2 == cache).all())
    out2 = torch.zeros_like(prob["q"])
    qsa_oscar_sparse_attention(prob["q"], cache, prob["indices"], prob["block_table"],
                               prob["token_to_req"], out2, output_gate=prob["gate"],
                               fmt=impl.fmt, win=win, stage=stage)
    print(f"[impl] cache bytes identical to a window-less store: {same_codes}; "
          f"impl.forward == direct op: {bool((out == out2).all())}")
    ok &= same_codes and bool((out == out2).all())

    # And vs the codes-only reference to show the window is actually used.
    slots = prob["slots"]
    k_tok, v_tok = decode_kv(cache[slots // 16, 0, slots % 16], 3, 2, 256)
    ksel, vsel, valid = selected(prob, k_tok[:, None], v_tok[:, None])
    ref_codes = sparse_attention_ref(prob["q"], ksel, vsel, valid, prob["gate"], 256**-0.5)
    e = errs(out, ref_codes)
    print(f"[impl] (window on) vs codes-only reference: {fmt_errs(e)}  -> differs as expected: {e['mean_norm'] > 0.01}")
    print("INTEGRATION TEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
