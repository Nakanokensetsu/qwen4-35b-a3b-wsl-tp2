"""quant_method "qwen4_s_hybrid": Mirai S trellis routed experts + a compressed-tensors checkpoint for everything else.

The config is the dense checkpoint's compressed-tensors quantization_config with quant_method "qwen4_s_hybrid" and
"qwen4_s_package" (the Mirai S package directory: trellis-*.safetensors and ngram-int4/). Linear layers, the head and
the embedding go through compressed-tensors exactly as for that checkpoint (so tensor parallelism works as usual);
the main model's routed experts read the Mirai trellis package (expert parallel: each rank keeps its own experts).
The MTP layer's experts (bf16 in Mirai S) are served from tools/make_mtp_w4.py's 4-bit compressed-tensors copy
(mtp-experts-w4.safetensors, group 128, symmetric) through vLLM's WNA16 MoE method (Marlin).
"""

import os
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

from qwen4_s.package import open_package
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from qwen4_s.quant import TrellisHeadMethod, TrellisMoEMethod, main_layer


@register_quantization_config("qwen4_s_hybrid")
class Qwen4SHybridConfig(CompressedTensorsConfig):
    package_dir: str | None = None
    # model.py: which Qwen4 S model-class swaps apply (the hybrid keeps vLLM's bf16 embedding and head)
    trellis_vocabulary = False
    ngram_int4 = True
    trellis_head = True  # lm_head from the Mirai package (int8 levels, vocabulary-split), not the bf16 checkpoint head

    @classmethod
    def get_name(cls) -> str:
        return "qwen4_s_hybrid"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Qwen4SHybridConfig":
        config = dict(config)
        package_dir = config.pop("qwen4_s_package")
        config["quant_method"] = "compressed-tensors"
        obj = super().from_config(config)
        obj.package_dir = package_dir
        # MTP drafter: its decoder layer is built as mtp.layers.<40+i> (Qwen4ExpMultiTokenPredictor) but the
        # checkpoint's ignore list says mtp.layers.<i> (vLLM remaps only `ignored_layers`; compressed-tensors calls
        # it `ignore`), so its bf16 layers would be built quantized. Add the drafter's names.
        import re

        from qwen4_s.quant import NUM_LAYERS

        extra = [re.sub(r"(?<=^mtp\.layers\.)\d+", lambda m: str(NUM_LAYERS + int(m[0])), x)
                 for x in obj.ignore if x.startswith("mtp.layers.")]
        obj.ignore = list(obj.ignore) + extra
        # hyper-connection linears quantized in the checkpoint (not in the ignore list): build them with this config
        obj.hc_int8 = not any("hyper_connection.input_mix_weight_up" in x for x in config.get("ignore", []))
        return obj

    def maybe_update_config(self, model_name: str, *args, **kwargs) -> None:
        """A relative "qwen4_s_package" (e.g. "." in the published checkpoint) is the model directory itself."""
        parent = getattr(super(), "maybe_update_config", None)
        if parent is not None:
            parent(model_name, *args, **kwargs)
        if self.package_dir is None or not os.path.isabs(self.package_dir):
            self.package_dir = os.path.normpath(os.path.join(model_name, self.package_dir or "."))

    def package(self):
        assert self.package_dir is not None
        return open_package(self.package_dir)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, ParallelLMHead) and self.trellis_head:
            return TrellisHeadMethod(self)
        if isinstance(layer, RoutedExperts):
            located = main_layer(prefix)
            if located is None:  # MTP draft layer: 4-bit copy (tools/make_mtp_w4.py)
                return _mtp_moe_method(layer, prefix)
            return TrellisMoEMethod(self, located[0], layer.moe_config)
        if prefix.endswith("linear_attn.in_proj_ba") and __import__("os").environ.get("QWEN4_BA_OVERLAP") == "1":
            # bf16 copy from tools/make_ba_bf16.py (the ignore list's in_proj_b / in_proj_a names do not reach the
            # fused module here), run by cuBLAS on vLLM's aux stream next to in_proj_qkvz
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            return UnquantizedLinearMethod()
        method = super().get_quant_method(layer, prefix)
        # W8A16 INT8 linears: our kernels instead of Marlin (qwen4_s.w8a16; QWEN4_W8A16=0 keeps Marlin)
        from qwen4_s import w8a16

        scheme = getattr(layer, "scheme", None)
        if (w8a16.ENABLED and method is not None and type(method).__name__ == "CompressedTensorsLinearMethod"
                and type(scheme).__name__ == "CompressedTensorsWNA16" and getattr(scheme, "num_bits", 0) == 8
                and getattr(scheme, "group_size", 0) == w8a16.GROUP):
            return w8a16.W8A16Method(method)
        return method


MTP_W4 = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {"group_0": {"targets": ["Linear"], "format": "pack-quantized", "input_activations": None,
                                  "output_activations": None,
                                  "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group",
                                              "group_size": 128, "dynamic": False, "actorder": None}}},
    "ignore": [],
}


def _mtp_moe_method(layer, prefix: str):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )

    return CompressedTensorsMoEMethod.get_moe_method(CompressedTensorsConfig.from_config(dict(MTP_W4)), layer, prefix)


def _quantize_hyper_connections() -> None:
    """vLLM builds the Qwen4Exp hyper-connection linears with quant_config=None (bf16, replicated on every rank).
    When the checkpoint stores them as compressed-tensors INT8, pass the model's quant config instead. Their fused
    kernels (hc_down_silu, hc_up_gate_mix) read a bf16 `.weight`; a 0x0 int8 placeholder makes them opt out, so the
    layers run through the INT8 linear path."""
    from vllm.config import get_current_vllm_config
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc

    if getattr(hc.GatedResidual.__init__, "_qwen4_s", False):
        return
    original_init = hc.GatedResidual.__init__

    def init(self, *args, **kwargs):
        quant_config = get_current_vllm_config().quant_config
        if not getattr(quant_config, "hc_int8", False):
            return original_init(self, *args, **kwargs)
        classes = hc.MergedColumnParallelLinear, hc.ReplicatedLinear

        def with_quant(cls):
            def make(*a, **kw):
                if kw.get("quant_config", 0) is None:
                    kw["quant_config"] = quant_config
                layer = cls(*a, **kw)
                if not hasattr(layer, "weight"):
                    layer.weight = torch.empty(0, 0, dtype=torch.int8)
                return layer

            return make

        hc.MergedColumnParallelLinear, hc.ReplicatedLinear = (with_quant(c) for c in classes)
        try:
            original_init(self, *args, **kwargs)
        finally:
            hc.MergedColumnParallelLinear, hc.ReplicatedLinear = classes

    init._qwen4_s = True
    hc.GatedResidual.__init__ = init
