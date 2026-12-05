# SPDX-License-Identifier: Apache-2.0
"""OSCAR (turboquant_k*v*_oscar) KV cache for Qwen4Exp QSA layers, as a runtime
overlay for a stock vLLM 0.34 (nothing in site-packages is edited).

Usage (from a vLLM general plugin's register(), AFTER bonsai_ext.register() if
bonsai_ext is also loaded):

    import qsa_oscar
    qsa_oscar.install()

then serve with ``--kv-cache-dtype turboquant_k3v2_oscar``.
Env: QSA_OSCAR_WINDOW=1 enables the int8 recent-window staging (default off),
QSA_OSCAR_RECENT overrides the window length, QSA_OSCAR_WINDOW_FRAC caps the
staging memory (fraction of free memory when it is created, default 0.05).
"""

from __future__ import annotations

import importlib.util
import logging
import sys

from .backend import OSCAR_PRESETS, is_oscar_dtype

logger = logging.getLogger("qsa_oscar")
_installed = False
OscarQSAImpl = None
OscarQSAMetadataBuilder = None


def _register_dtypes() -> None:
    """Same handlers as bonsai_ext (uint8 storage, TURBOQUANT_4BIT_NC generic
    mode); skipped for names already registered."""
    import torch
    from vllm.config.cache import KV_CACHE_DTYPES, register_kv_cache_dtype
    from vllm.v1.kv_cache_interface import KVQuantMode

    for name in OSCAR_PRESETS:
        if name in KV_CACHE_DTYPES:
            continue
        cls = type(
            "QsaOscarHandler_" + name,
            (),
            {
                "name": name,
                "torch_dtype": lambda self: torch.uint8,
                "quant_mode": lambda self: KVQuantMode.TURBOQUANT_4BIT_NC,
            },
        )
        register_kv_cache_dtype(name)(cls)


def _patch_turboquant_customize_spec() -> None:
    """Platform._align_hybrid_block_size sizes a turboquant_* attention page via
    TurboQuantAttentionBackend.customize_spec. bonsai_ext's vendored backend
    already returns the OSCAR slot; stock vLLM would size it as 4bit_nc (262 B
    instead of 168 B), so patch the stock class only."""
    name = "vllm.v1.attention.backends.turboquant_attn"
    mod = sys.modules.get(name)
    if mod is not None and getattr(mod, "__bonsai_ext__", False):
        return  # bonsai_ext vendored backend handles *_oscar already
    if mod is None and importlib.util.find_spec("bonsai_ext") is not None:
        # Importing the stock module now would make bonsai_ext refuse to vendor it.
        logger.warning(
            "qsa_oscar: bonsai_ext is installed but not registered yet; call "
            "qsa_oscar.install() after bonsai_ext.register()"
        )
        return
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend

    from . import backend as B

    if getattr(TurboQuantAttentionBackend, "_qsa_oscar_patched", False):
        return
    orig = TurboQuantAttentionBackend.customize_spec

    def customize_spec(cls, spec):
        cfg = get_current_vllm_config_or_none()
        cd = cfg.cache_config.cache_dtype if cfg is not None else None
        if not is_oscar_dtype(cd):
            cd = B.LAST_OSCAR_DTYPE
        new = B.customize_spec_for_oscar(spec, cd)
        return new if new is not None else orig(spec)

    TurboQuantAttentionBackend.customize_spec = classmethod(customize_spec)
    TurboQuantAttentionBackend._qsa_oscar_patched = True


def _patch_qsa() -> None:
    global OscarQSAImpl, OscarQSAMetadataBuilder
    import torch

    # model must be imported before qsa (nvidia/qsa <-> model import cycle)
    from vllm.models.qwen4_exp.nvidia import model as _model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia import qsa as Q
    from vllm.models.qwen4_exp.common.qsa_indexer import qsa_kv_cache_dtype

    from . import backend as B

    if getattr(Q.Qwen4ExpQSAAttention, "_qsa_oscar_patched", False):
        return
    OscarQSAImpl = B.make_impl_cls()
    OscarQSAMetadataBuilder = B.make_builder_cls()
    Backend = Q.Qwen4ExpQSABackend
    Attn = Q.Qwen4ExpQSAAttention

    Backend.supported_kv_cache_dtypes = list(Backend.supported_kv_cache_dtypes) + [
        n for n in OSCAR_PRESETS if n not in Backend.supported_kv_cache_dtypes
    ]
    Backend.get_builder_cls = staticmethod(lambda: OscarQSAMetadataBuilder)

    orig_init = Attn.__init__

    def __init__(self, *, vllm_config, config, layer_id, topk_indices_buffer,
                 quant_config=None, reduce_results=True, prefix=""):
        cache_config = vllm_config.cache_config
        kw = dict(vllm_config=vllm_config, config=config, layer_id=layer_id,
                  topk_indices_buffer=topk_indices_buffer, quant_config=quant_config,
                  reduce_results=reduce_results, prefix=prefix)
        real = cache_config.cache_dtype if cache_config is not None else None
        if not is_oscar_dtype(real) or not is_oscar_dtype(qsa_kv_cache_dtype(cache_config, prefix)):
            return orig_init(self, **kw)
        # Build the layer as BF16-cache QSA, then switch the main cache to OSCAR.
        cache_config.cache_dtype = "auto"
        try:
            orig_init(self, **kw)
        finally:
            cache_config.cache_dtype = real
        self.kv_cache_dtype = real
        self.kv_cache_torch_dtype = torch.uint8
        # The fused prepare kernel writes BF16/FP8 K/V straight into the main
        # cache; OSCAR needs the separate norm/RoPE path + do_kv_cache_update.
        self.use_fused_qsa_prepare = False
        self.impl = OscarQSAImpl(
            self.num_heads, self.head_dim, self.scaling, self.num_kv_heads, real,
            max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
        )
        B.LAST_OSCAR_DTYPE = real

    orig_spec = Attn.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        if isinstance(getattr(self, "impl", None), OscarQSAImpl):
            return B.oscar_spec(self, vllm_config)
        return orig_spec(self, vllm_config)

    orig_bind = Attn.bind_kv_cache

    def bind_kv_cache(self, kv_cache):
        orig_bind(self, kv_cache)
        impl = getattr(self, "impl", None)
        if isinstance(impl, OscarQSAImpl):
            if kv_cache.dtype != torch.uint8 or kv_cache.shape[-1] != impl.fmt.slot:
                raise ValueError(
                    f"QSA OSCAR cache view mismatch: {tuple(kv_cache.shape)} {kv_cache.dtype}"
                )
            impl.window_state(self, kv_cache)  # eager window creation if possible

    Attn.__init__ = __init__
    Attn.get_kv_cache_spec = get_kv_cache_spec
    Attn.bind_kv_cache = bind_kv_cache
    Attn._qsa_oscar_patched = True

    # Kernel warmup: the stock warmup would compile the BF16/FP8 kernel against
    # the uint8 OSCAR cache (head_dim = slot/2 = 84, not a power of two).
    from vllm.models.qwen4_exp.nvidia.ops import qsa as QO

    orig_warm = QO.warmup_qsa_sparse_paged_attention

    def warmup_qsa_sparse_paged_attention(kv_cache, block_table, *, num_query_heads, selection_width):
        if kv_cache.dtype == torch.uint8 and B.LAST_OSCAR_DTYPE is not None:
            from .warmup import warmup_oscar_qsa

            return warmup_oscar_qsa(kv_cache, num_query_heads=num_query_heads,
                                    selection_width=selection_width,
                                    cache_dtype=B.LAST_OSCAR_DTYPE)
        return orig_warm(kv_cache, block_table, num_query_heads=num_query_heads,
                         selection_width=selection_width)

    QO.warmup_qsa_sparse_paged_attention = warmup_qsa_sparse_paged_attention


def install() -> None:
    """Idempotent. Call from a vLLM general plugin in every process."""
    global _installed
    if _installed:
        return
    _register_dtypes()
    _patch_turboquant_customize_spec()
    _accept_qsa_layer_types()
    _patch_qsa()
    _installed = True
    logger.info("qsa_oscar: installed (%s)", ", ".join(OSCAR_PRESETS))


def register() -> None:
    """Entry point usable directly as a vllm.general_plugins plugin."""
    install()

def _accept_qsa_layer_types() -> None:
    """TurboQuant's hybrid check looks for "full_attention"/"attention" in layer_types; at runtime Qwen4Exp names its
    full-attention layers "qwen_sparse_attention" (or "indexed_attention"). Treat those as full attention too."""
    from vllm.model_executor.layers.quantization.turboquant import config as tq_config

    original = tq_config._get_full_attention_layer_indices
    if getattr(original, "_qsa_oscar", False):
        return

    def indices(model_config):
        found = original(model_config)
        if found:
            return found
        layer_types = getattr(model_config.hf_text_config, "layer_types", None) or []
        return [i for i, t in enumerate(layer_types) if t in ("qwen_sparse_attention", "indexed_attention")]

    indices._qsa_oscar = True
    tq_config._get_full_attention_layer_indices = indices

