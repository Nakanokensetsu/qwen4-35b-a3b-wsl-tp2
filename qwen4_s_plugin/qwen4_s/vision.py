"""Vision tower CPU offload for the Qwen4 hybrid (copied from bonsai_ext.models, local, Apache-2.0).

VLLM_VISION_CPU_OFFLOAD_GB > 0: the Qwen3-VL vision tower's blocks and final merger (Qwen4Exp builds
Qwen3_VisionTransformer) are moved to pinned CPU memory as each is built and bulk-copied to the GPU per forward
(not UVA zero-copy). No-op when the env var is unset.
"""

import os

_vision_offloader = None


def _offloader():
    global _vision_offloader
    if _vision_offloader is None:
        from vllm.model_executor.offloader.uva import UVAOffloader

        gb = float(os.environ.get("VLLM_VISION_CPU_OFFLOAD_GB", "0") or 0)
        _vision_offloader = UVAOffloader(int(gb * 1024**3))
        # Bulk-copy each module for its forward; UVA zero-copy makes every GEMM reread operand tiles over PCIe.
        _vision_offloader.uva_offloading = False
    return _vision_offloader


def _factory(orig, only_suffix=None):
    def make(*args, **kwargs):
        m = orig(*args, **kwargs)
        if float(os.environ.get("VLLM_VISION_CPU_OFFLOAD_GB", "0") or 0) <= 0:
            return m
        prefix = kwargs.get("prefix", "")
        if only_suffix is not None and not prefix.endswith(only_suffix):
            return m
        if any(p.is_meta for p in m.parameters()):  # pipeline-parallel ranks without the tower
            return m
        return _offloader().wrap_modules(iter([m]))[0]

    make.__qwen4_s__ = True
    return make


def install() -> None:
    if float(os.environ.get("VLLM_VISION_CPU_OFFLOAD_GB", "0") or 0) <= 0:
        return
    from vllm.model_executor.models import qwen3_vl

    if getattr(qwen3_vl.Qwen3_VisionBlock, "__qwen4_s__", False):
        return
    qwen3_vl.Qwen3_VisionBlock = _factory(qwen3_vl.Qwen3_VisionBlock)
    qwen3_vl.Qwen3_VisionPatchMerger = _factory(qwen3_vl.Qwen3_VisionPatchMerger, only_suffix=".merger")
