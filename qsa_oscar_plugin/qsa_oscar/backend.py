# SPDX-License-Identifier: Apache-2.0
"""OSCAR KV cache for Qwen4Exp QSA layers: impl, metadata builder and patches.

Nothing in the venv is edited; ``install()`` (see __init__.py) swaps these in.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace

import torch

from . import oscar_kv
from .ops import qsa_oscar_sparse_attention, qsa_oscar_store
from .oscar_kv import OscarFormat

logger = logging.getLogger("qsa_oscar")

# Same presets as production (bonsai_ext/vendor/tq_config.py): (kbits, vbits, recent)
OSCAR_PRESETS: dict[str, tuple[int, int, int]] = {
    "turboquant_k4v3_oscar": (4, 3, 256),
    "turboquant_k4v2_oscar": (4, 2, 1024),
    "turboquant_k3v3_oscar": (3, 3, 256),
    "turboquant_k3v2_oscar": (3, 2, 1024),
    "turboquant_k2v2_oscar": (2, 2, 1024),
}

# Set when an OSCAR QSA layer is built; read by the TurboQuant customize_spec
# fallback (platform block-size alignment runs without a config context).
LAST_OSCAR_DTYPE: str | None = None


def is_oscar_dtype(name) -> bool:
    return isinstance(name, str) and name in OSCAR_PRESETS


def window_enabled() -> bool:
    """QSA_OSCAR_WINDOW=1 enables the int8 recent-window staging (off by default)."""
    return os.environ.get("QSA_OSCAR_WINDOW", "0") == "1"


def oscar_format(cache_dtype: str, head_dim: int) -> OscarFormat:
    kbits, vbits, recent = OSCAR_PRESETS[cache_dtype]
    recent = int(os.environ.get("QSA_OSCAR_RECENT", recent))
    return OscarFormat(kbits, vbits, recent, head_dim, sink=0)


def _window_free_bytes(device) -> int:
    """Free bytes handed to oscar_kv.window_rows, scaled so the staging takes at
    most QSA_OSCAR_WINDOW_FRAC (default 0.05) of the free memory at creation."""
    device = torch.device(device)
    if device.type == "cpu":  # CPU tests only
        free = 1 << 30
    else:
        free = torch.accelerator.get_memory_info(device)[0]
    frac = float(os.environ.get("QSA_OSCAR_WINDOW_FRAC", "0.05"))
    return int(free * frac / oscar_kv.WINDOW_MEMORY_FRACTION)


def _base_impl_cls():
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl

    return Qwen4ExpQSAImpl


def make_impl_cls():
    Base = _base_impl_cls()

    class OscarQSAImpl(Base):
        """QSA impl whose main K/V cache holds OSCAR records."""

        def __init__(
            self,
            num_heads: int,
            head_size: int,
            scale: float,
            num_kv_heads: int,
            kv_cache_dtype: str,
            max_num_seqs: int = 256,
        ) -> None:
            if self.dcp_world_size != 1:
                raise NotImplementedError("Qwen4Exp QSA does not support DCP")
            if not is_oscar_dtype(kv_cache_dtype):
                raise NotImplementedError(f"not an OSCAR dtype: {kv_cache_dtype}")
            if head_size not in oscar_kv.SUPPORTED_HEAD_DIMS:
                raise NotImplementedError(
                    f"OSCAR QSA needs head_dim in {oscar_kv.SUPPORTED_HEAD_DIMS}"
                )
            self.num_heads = num_heads
            self.head_size = head_size
            self.scale = float(scale)
            self.num_kv_heads = num_kv_heads
            self.kv_cache_dtype = kv_cache_dtype
            self.fmt = oscar_format(kv_cache_dtype, head_size)
            self.use_window = window_enabled() and self.fmt.recent > 0
            self.max_num_seqs = max_num_seqs

        # -------------------------------------------------- recent window
        def window_state(self, layer, kv_cache: torch.Tensor):
            """(OscarWindow, this layer's staging) or (None, None). Created the
            first time both the builder's holder and the bound cache exist."""
            if not self.use_window or kv_cache.numel() == 0:
                return None, None
            try:
                holder = oscar_kv.get_window(layer.layer_name)
            except KeyError:
                return None, None
            stage = getattr(layer, "_oscar_stage", None)
            if stage is not None and stage[0].device != kv_cache.device:
                stage = None
            page = kv_cache.shape[2]
            if holder.win is None:
                rows = oscar_kv.window_rows(
                    self.fmt,
                    page,
                    self.max_num_seqs,
                    holder.num_layers,
                    self.num_kv_heads,
                    _window_free_bytes(kv_cache.device),
                )
                holder.win = oscar_kv.OscarWindow(
                    self.fmt, kv_cache.shape[0], page, rows, kv_cache.device
                )
                logger.info(
                    "QSA OSCAR recent window: %d staging pages of %d tokens "
                    "(%d windows) per layer, %d layers",
                    rows, page, rows // holder.win.pages_per_req, holder.num_layers,
                )
            if stage is None or stage[0].shape[0] != holder.win.rows:
                stage = holder.win.alloc_stage(self.num_kv_heads, kv_cache.device)
                layer._oscar_stage = stage
            return holder.win, stage

        # -------------------------------------------------- write / read
        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping) -> None:
            win, stage = self.window_state(layer, kv_cache)
            qsa_oscar_store(key, value, kv_cache, slot_mapping, self.fmt, win, stage)

        def forward(
            self,
            layer,
            query: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata,
            output: torch.Tensor,
            *,
            token_to_req: torch.Tensor,
            use_prefill_config: bool,
            output_gate: torch.Tensor,
        ) -> torch.Tensor:
            del use_prefill_config  # single tuning table (untuned)
            num_tokens = attn_metadata.num_actual_tokens
            output.zero_()
            if num_tokens == 0:
                return output
            topk_buffer = getattr(layer, "topk_indices_buffer", None)
            if topk_buffer is None:
                raise RuntimeError("QSA owner did not provide its top-k buffer")
            if query.dtype != torch.bfloat16:
                raise NotImplementedError("OSCAR QSA requires BF16 Q")
            win, stage = self.window_state(layer, kv_cache)
            qsa_oscar_sparse_attention(
                query[:num_tokens],
                kv_cache,
                topk_buffer[:num_tokens],
                attn_metadata.block_table,
                token_to_req[:num_tokens],
                output[:num_tokens],
                output_gate=output_gate[:num_tokens],
                fmt=self.fmt,
                softmax_scale=self.scale,
                win=win,
                stage=stage,
            )
            return output

    return OscarQSAImpl


def make_builder_cls():
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadataBuilder

    class OscarQSAMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
        """Unchanged QSA metadata; additionally maps this group's recent-window
        pages to staging rows each step (GPU-only, no host sync)."""

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self._oscar_holder = None
            cache_dtype = vllm_config.cache_config.cache_dtype
            if (
                window_enabled()
                and is_oscar_dtype(cache_dtype)
                and kv_cache_spec.dtype == torch.uint8
                and kv_cache_spec.state_content_bytes is not None
            ):
                self._oscar_holder = oscar_kv.WindowHolder()
                oscar_kv.register_window(layer_names, self._oscar_holder)
                # Create the window now (eagerly, outside any CUDA graph capture)
                # if the caches are already bound; otherwise bind_kv_cache does it.
                ctx = vllm_config.compilation_config.static_forward_context
                for name in layer_names:
                    layer = ctx.get(name)
                    impl = getattr(layer, "impl", None)
                    if impl is not None and hasattr(impl, "window_state"):
                        impl.window_state(layer, layer.kv_cache)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            md = super().build(common_prefix_len, common_attn_metadata, fast_build)
            holder = self._oscar_holder
            if holder is not None and holder.win is not None:
                cam = common_attn_metadata
                holder.win.update(
                    cam.block_table_tensor[: cam.num_reqs], cam.seq_lens[: cam.num_reqs]
                )
            return md

    return OscarQSAMetadataBuilder


def oscar_spec(layer, vllm_config):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, get_kv_quant_mode

    return FullAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=layer.num_kv_heads,
        head_size=layer.head_dim,
        head_size_v=layer.head_dim,
        dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode(layer.kv_cache_dtype),
        state_content_bytes=layer.impl.fmt.slot,
    )


def customize_spec_for_oscar(spec, cache_dtype: str | None):
    """state_content_bytes for the platform's hybrid block-size alignment."""
    if not is_oscar_dtype(cache_dtype) or spec.state_content_bytes is not None:
        return None
    return replace(spec, state_content_bytes=oscar_format(cache_dtype, spec.head_size).slot)
