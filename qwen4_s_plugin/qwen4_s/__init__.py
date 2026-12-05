def register() -> None:
    """vLLM plugin entry point: the "qwen4_s" quantization method, Qwen4Exp classes with trellis vocabulary, and the
    hyper-connection pad fix."""
    from vllm import ModelRegistry
    from vllm.model_executor.layers.linear import StackedColumnParallelLinear

    import qwen4_s.hybrid  # noqa: F401
    import qwen4_s.quant  # noqa: F401
    import qwen4_s.vision

    qwen4_s.vision.install()
    # Installed in every process (workers unpickle the quant config without calling from_config); the patched
    # constructor only acts when the model's quant config has hc_int8.
    qwen4_s.hybrid._quantize_hyper_connections()
    # QWEN4_AR_INT8=1: TP=2 all-reduces of long steps (>= 192 rows) exchanged as int8 (from prism_ternary.ar_int8)
    # QWEN4_SHM_AR=1: small TP/EP all-reduces through a host shared-memory kernel instead of NCCL (qwen4_s.shm_ar)
    from qwen4_s import shm_ar

    if shm_ar.ENABLED:
        shm_ar.patch_vllm()
    if __import__("os").environ.get("QWEN4_STEPTIME") == "1":
        from qwen4_s import steptime

        steptime.install()
    from qwen4_s import early_ngram

    if early_ngram.ENABLED:
        early_ngram.install()
    if __import__("os").environ.get("QWEN4_BA_OVERLAP") == "1":
        # GDN in_proj_ba (bf16, tools/make_ba_bf16.py) on vLLM's aux stream next to in_proj_qkvz (CUDA graphs only)
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as _gdn

        _cls = _gdn.QwenGatedDeltaNetAttention
        if not getattr(_cls.__init__, "_qwen4_ba", False):
            _orig_gdn_init = _cls.__init__

            def _gdn_init(self, *a, **k):
                k.setdefault("overlap_ba_proj", True)
                _orig_gdn_init(self, *a, **k)

            _gdn_init._qwen4_ba = True
            _cls.__init__ = _gdn_init
    if __import__("os").environ.get("QWEN4_STALLLOG") == "1":
        from qwen4_s import stalllog

        stalllog.install()
    from qwen4_s import fuse_ba

    if fuse_ba.ENABLED:
        fuse_ba.install()
    from qwen4_s import ar_int8

    if ar_int8.ENABLED:
        ar_int8.patch_vllm()

    # vLLM's own names: the engram (n-gram table) setup is keyed on the architecture name.
    ModelRegistry.register_model("Qwen4ExpForConditionalGeneration", "qwen4_s.model:Qwen4SForConditionalGeneration")
    ModelRegistry.register_model("Qwen4ExpMTP", "qwen4_s.model:Qwen4SMTP")

    # vLLM 0.34.0 pads the merged hyper-connection down/inject linear to a multiple of 16 rows (Qwen4: 256 + 4 -> 272)
    # and then reports the pad shard as a missing checkpoint weight. The pad rows' outputs are split off and dropped,
    # so zero them and stop counting them.
    pop_missing_shards = StackedColumnParallelLinear.pop_missing_shards

    def pop_without_hc_pad(self):
        missing = pop_missing_shards(self)
        if not self.prefix.endswith("input_mix_weight_down_block_inject"):
            return missing
        assert len(self.output_sizes) == 3, self.output_sizes
        pad = sum(self.output_sizes[:2])
        self.weight.data[pad:].zero_()
        for name in ("weight_packed", "weight_scale"):  # INT8 hyper-connections (qwen4_s.hybrid): zero the pad rows too
            if hasattr(self, name):
                getattr(self, name).data[pad:].zero_()
        return [m for m in missing if not m.endswith(".2")]

    StackedColumnParallelLinear.pop_missing_shards = pop_without_hc_pad

    import os

    if os.environ.get("QWEN4_MEMTRACE") == "1":
        _memtrace()
    if os.environ.get("QWEN4_MEMREPORT"):
        _install_memreport()


def _install_memreport() -> None:
    """QWEN4_MEMREPORT=1: after the model loads, log its GPU memory by module (parameters, buffers and the plugin's
    trellis tensors), so the per-rank weight total can be matched against the expected sizes."""
    import logging
    from collections import Counter

    import torch
    from vllm.v1.worker.gpu import model_runner

    log = logging.getLogger("vllm")
    original = model_runner.GPUModelRunner.load_model

    def tensors_of(obj, seen, depth=0):
        if depth > 3 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if obj.is_cuda:
                yield obj
            return
        if isinstance(obj, (list, tuple)):
            for x in obj:
                yield from tensors_of(x, seen, depth + 1)
            return
        if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
            for x in vars(obj).values():
                yield from tensors_of(x, seen, depth + 1)

    def load_model(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        from qwen4_s import ops

        groups, seen_ptr = Counter(), set()
        for name, t in list(self.model.named_parameters()) + list(self.model.named_buffers()):
            if t.is_cuda and t.data_ptr() not in seen_ptr:
                seen_ptr.add(t.data_ptr())
                parts = name.split(".")
                key = ".".join(p if not p.isdigit() else "N" for p in parts[:6])
                groups[key] += t.numel() * t.element_size()
        for module in self.model.modules():
            trellis = getattr(module, "trellis", None)
            if trellis is None:
                continue
            obj = ops.LAYERS[trellis] if isinstance(trellis, int) else trellis
            for t in tensors_of(obj, set()):
                if t.data_ptr() not in seen_ptr:
                    seen_ptr.add(t.data_ptr())
                    groups[f"trellis:{type(module).__name__}"] += t.numel() * t.element_size()
        total = sum(groups.values())
        free, device_total = torch.cuda.mem_get_info()
        used, reserved = device_total - free, torch.cuda.memory_reserved()
        log.info("QWEN4_MEMREPORT allocated=%.3f GiB, counted=%.3f GiB, reserved=%.3f GiB, device used=%.3f GiB "
                 "(non-torch incl. CUDA context / NCCL = %.3f GiB)", torch.cuda.memory_allocated() / 2**30,
                 total / 2**30, reserved / 2**30, used / 2**30, (used - reserved) / 2**30)
        for key, size in groups.most_common(25):
            log.info("QWEN4_MEMREPORT %8.1f MiB  %s", size / 2**20, key)
        # live CUDA tensors not counted above (Python-held buffers, caches): largest by shape / dtype
        import gc

        extra, storages = Counter(), set()
        for obj in gc.get_objects():
            try:
                if not (isinstance(obj, torch.Tensor) and obj.is_cuda):
                    continue
                st = obj.untyped_storage()
                ptr = st.data_ptr()
                if ptr in seen_ptr or ptr in storages:
                    continue
                storages.add(ptr)
                extra[(tuple(obj.shape), str(obj.dtype))] += st.nbytes()
            except Exception:
                continue
        log.info("QWEN4_MEMREPORT uncounted live tensors: %.3f GiB", sum(extra.values()) / 2**30)
        for (shape, dtype), size in extra.most_common(12):
            log.info("QWEN4_MEMREPORT   uncounted %8.1f MiB  %s %s", size / 2**20, dtype, shape)
        return out

    model_runner.GPUModelRunner.load_model = load_model



def _memtrace() -> None:
    """QWEN4_MEMTRACE=1: log device-used / torch-reserved around the MTP drafter load (per rank)."""
    import logging

    import torch
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eu
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator as ms

    log = logging.getLogger("vllm.qwen4_s")

    def snap(tag):
        free, total = torch.cuda.mem_get_info()
        log.warning("QWEN4_MEMTRACE %s dev=%d used=%.3f reserved=%.3f allocated=%.3f nontorch=%.3f GiB", tag,
                    torch.cuda.current_device(), (total - free) / 2**30, torch.cuda.memory_reserved() / 2**30,
                    torch.cuda.memory_allocated() / 2**30, (total - free - torch.cuda.memory_reserved()) / 2**30)

    orig = eu.load_eagle_model

    def load(target_model, vllm_config):
        snap("before draft load")
        m = orig(target_model, vllm_config)
        snap("after draft load")
        return m

    eu.load_eagle_model = load
    ms.load_eagle_model = load

    def wrap(mod, name):
        f = getattr(mod, name)

        def g(*a, **k):
            snap(f"before {name}")
            r = f(*a, **k)
            snap(f"after {name}")
            if name == "initialize_model" and type(r).__name__ in ("Qwen4ExpMTP", "Qwen4SMTP"):
                from collections import Counter

                c = Counter()
                for n, t in list(r.named_parameters()) + list(r.named_buffers()):
                    if t.is_cuda:
                        c[n] += t.numel() * t.element_size()
                for n, b in c.most_common(15):
                    log.warning("QWEN4_MEMTRACE draft %8.1f MiB %s %s", b / 2**20, n, "")
            return r

        setattr(mod, name, g)

    wrap(eu, "get_model")
    from vllm.models.qwen4_exp.nvidia import mtp as _m

    def wrap_init(cls, label):
        f = cls.__init__

        def g(self, *a, **k):
            snap(f"before {label}")
            f(self, *a, **k)
            snap(f"after {label}")

        cls.__init__ = g

    wrap_init(_m.Qwen4ExpDecoderLayer, "mtp DecoderLayer")
    wrap_init(_m.GatedResidual, "mtp GatedResidual")
    from vllm.models.qwen4_exp.nvidia import model as _mm

    wrap_init(_mm.Qwen4ExpQSAAttention, "QSAAttention")
    from vllm.models.qwen4_exp.nvidia import qsa as _q

    for nm in ("Qwen4ExpQSAImpl", "QSAIndexer", "Qwen4ExpQSAQKVIndexerLinear", "QKVParallelLinear", "RowParallelLinear"):
        if hasattr(_q, nm):
            wrap_init(getattr(_q, nm), nm)
    for nm in ("get_rope", "set_default_quant_scales", "qsa_kv_cache_dtype"):
        if hasattr(_q, nm):
            wrap(_q, nm)
    wrap_init(_mm.Qwen4ExpSparseMoeBlock, "SparseMoeBlock")
    wrap(_m, "enable_qwen4_exp_low_latency_gemm")
    wrap(_m, "get_qsa_topk_buffer_width")
    from vllm.model_executor.model_loader import default_loader as dl
    from vllm.model_executor.model_loader import base_loader as bl

    for cls in (bl.BaseModelLoader,):
        for meth in ("load_weights",):
            if hasattr(cls, meth):
                pass
    orig_init_model = None
    try:
        from vllm.model_executor.model_loader import utils as mlu

        wrap(bl, "initialize_model")
        wrap(bl, "process_weights_after_loading")
    except Exception as e:  # noqa: BLE001
        log.warning("QWEN4_MEMTRACE wrap failed: %s", e)
    wrap(dl.DefaultModelLoader, "load_weights")


def _mtp_no_own_embedding() -> None:
    """The MTP drafter builds its own vocab embedding (248320 x 2048 bf16, ~0.47 GiB per rank) and vLLM then swaps
    in the target's (maybe_share_target_embed). The throwaway table is a 0.47 GiB spike during load that leaves the
    first GPU short of KV memory; build a tiny placeholder instead (it is replaced before any forward)."""
    import torch
    from vllm.models.qwen4_exp.nvidia import mtp

    if getattr(mtp.Qwen4ExpMultiTokenPredictor.__init__, "_qwen4_s", False):
        return
    original_init = mtp.Qwen4ExpMultiTokenPredictor.__init__

    class _Placeholder(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            # the checkpoint's model.embed_tokens.weight is offered to the drafter too: accept and drop it
            self.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
            self.weight.weight_loader = lambda param, loaded, *a, **k: None

        def forward(self, input_ids):
            raise AssertionError("MTP embedding placeholder was not replaced by the target's")

    def init(self, *args, **kwargs):
        real = mtp.VocabParallelEmbedding
        mtp.VocabParallelEmbedding = _Placeholder
        try:
            original_init(self, *args, **kwargs)
        finally:
            mtp.VocabParallelEmbedding = real

    init._qwen4_s = True
    mtp.Qwen4ExpMultiTokenPredictor.__init__ = init
