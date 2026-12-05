"""vLLM quantization method "qwen4_s": the trellis linears, routed experts and output head of Qwen4 S.

The checkpoint's model-*.safetensors hold only what vLLM loads as usual (norms, router, hyper-connections, GDN
convolutions, the QSA indexer, the PLE projections, the bf16 MTP layer). Every trellis layer reads its matrices from
the trellis-*.safetensors files (FORMAT.md) after loading, keyed by its checkpoint names, so vLLM's weight loaders never
see the trellis format. Everything else (the MTP layer included) runs through vLLM's unquantized methods.
"""

import re
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from qwen4_s import ops
from qwen4_s.package import open_package

HF = "model.language_model.layers"
NUM_LAYERS = 40
# vLLM's fused linear (role under the decoder layer) -> its row blocks, the checkpoint tensors in output order
ROLES = {
    "linear_attn.in_proj_qkvz": ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"],
    "linear_attn.out_proj": ["linear_attn.out_proj.weight"],
    "self_attn.qkv_proj": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
    "self_attn.o_proj": ["self_attn.o_proj.weight"],
    "mlp.shared_expert.gate_up_proj": ["mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"],
    "mlp.shared_expert.down_proj": ["mlp.shared_expert.down_proj.weight"],
}
# A main-model decoder layer's module: "...model.layers.<n>.<role>"; the MTP drafter's layer is "mtp.layers.40".
LAYER = re.compile(r"(?:^|\.)model\.layers\.(\d+)\.(.+)$")


def main_layer(prefix: str) -> tuple[int, str] | None:
    match = LAYER.search(prefix)
    if match is None or int(match[1]) >= NUM_LAYERS:
        return None
    return int(match[1]), match[2]


def device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


@register_quantization_config("qwen4_s")
class Qwen4SConfig(QuantizationConfig):
    trellis_vocabulary = True  # model.py: trellis embedding / head
    ngram_int4 = True  # model.py: the package's int4 n-gram table

    def __init__(self) -> None:
        super().__init__()
        self.package_dir: str | None = None

    def __repr__(self) -> str:
        return "Qwen4SConfig()"

    @classmethod
    def get_name(cls) -> str:
        return "qwen4_s"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "Qwen4SConfig":
        assert config["format"] == "qwen4-s-trellis-v1", config["format"]
        return cls()

    def maybe_update_config(self, model_name: str, hf_config=None, revision: str | None = None) -> None:
        assert Path(model_name, "trellis.safetensors.index.json").is_file(), f"{model_name} is not a local Qwen4 S package"
        self.package_dir = model_name

    def package(self):
        assert self.package_dir is not None, "the package is located in maybe_update_config"
        return open_package(self.package_dir)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if isinstance(layer, ParallelLMHead):  # the target's; the MTP drafter shares it
            return TrellisHeadMethod(self)
        located = main_layer(prefix)
        if isinstance(layer, RoutedExperts):
            if located is None:  # the MTP layer's bf16 experts: vLLM's unquantized method
                return None
            return TrellisMoEMethod(self, located[0], layer.moe_config)
        if isinstance(layer, LinearBase):
            if located is None or located[1] not in ROLES:
                return UnquantizedLinearMethod()
            index, role = located
            return TrellisLinearMethod(self, [f"{HF}.{index}.{name}" for name in ROLES[role]])
        return None


class TrellisLinearMethod(LinearMethodBase):
    def __init__(self, config: Qwen4SConfig, names: list[str]) -> None:
        self.config = config
        self.names = names

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs) -> None:
        assert input_size_per_partition == input_size, "Qwen4 S runs with tensor parallel size 1"
        layer.trellis_out_features = sum(output_partition_sizes)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        linear = ops.Linear(self.config.package(), self.names, device())
        assert linear.out_features == layer.trellis_out_features, self.names
        layer.trellis = ops.register(linear)
        ops.compile_all()

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        assert bias is None
        y = ops.linear_op(x.reshape(-1, x.shape[-1]).contiguous(), layer.trellis)
        return y.reshape(*x.shape[:-1], y.shape[-1])


class TrellisMoEMethod(FusedMoEMethodBase):
    def __init__(self, config: Qwen4SConfig, index: int, moe) -> None:
        super().__init__(moe)
        self.config = config
        self.index = index

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype,
                       **extra_weight_attrs) -> None:
        # num_experts is the local count: 256, or 256 / EP size with expert parallelism (whole experts per rank,
        # so the intermediate size stays 512)
        assert 256 % num_experts == 0 and hidden_size == 2048 and intermediate_size_per_partition == 512, (
            num_experts, hidden_size, intermediate_size_per_partition)

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        experts = None
        if layer.expert_map is not None:  # global id -> local slot (-1: another rank's expert)
            expert_map = layer.expert_map.cpu()
            local = {int(expert_map[g]): g for g in range(expert_map.numel()) if expert_map[g] >= 0}
            experts = [local[slot] for slot in range(len(local))]
        layer.trellis = ops.Experts(self.config.package(), f"{HF}.{self.index}.mlp.experts", device(), experts)
        if layer.expert_map is not None:  # int32 copy read by the decode kernels (MAP_IN_KERNEL)
            layer._qwen4_emap = layer.expert_map.to(device=device(), dtype=torch.int32).contiguous()
        ops.compile_all()

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input) -> torch.Tensor:
        # runs inside vLLM's opaque MoE custom op, so plain eager code here
        if layer.expert_map is not None:  # vLLM passes global ids; other ranks' experts become -1 (skipped)
            trellis = layer.trellis
            if (MAP_IN_KERNEL and x.shape[0] <= ops.PAIR_TOKENS and topk_ids.dtype == torch.int32
                    and topk_ids.is_contiguous()):
                emap = getattr(layer, "_qwen4_emap", None)
                if emap is None:
                    emap = layer._qwen4_emap = layer.expert_map.to(torch.int32).contiguous()
                obj = ops.LAYERS[trellis] if isinstance(trellis, int) else trellis
                return obj.pairs(x.contiguous(), topk_weights, topk_ids, emap)
            topk_ids = layer.expert_map[topk_ids.long()].to(torch.int32)
        return layer.trellis(x.contiguous(), topk_weights, topk_ids.contiguous())


_HEADS: dict = {}
MAP_IN_KERNEL = __import__("os").environ.get("QWEN4_MOE_MAP_IN_KERNEL", "1") == "1"  # decode: emap read by the kernels


class TrellisHeadMethod(QuantizeMethodBase):
    def __init__(self, config: Qwen4SConfig) -> None:
        self.config = config

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        # A checkpoint that also ships a bf16 lm_head.weight (the hybrid's dense part) loads into this empty
        # placeholder and is dropped: the head comes from the package.
        from vllm.model_executor.utils import set_weight_attrs

        weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(weight, {"weight_loader": lambda param, loaded, *a, **k: None})
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        shard = getattr(layer, "shard_indices", None)
        rows = None if shard is None else (shard.org_vocab_start_index, shard.org_vocab_end_index)
        # the MTP drafter builds its own head and then takes the target's: reuse the one already built
        key = (device().index, rows)
        if key not in _HEADS:
            _HEADS[key] = ops.register(ops.Head(self.config.package(), "lm_head.weight", device(), rows))
        layer.trellis = _HEADS[key]
        ops.compile_all()

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        assert bias is None
        return ops.logits_op(x.reshape(-1, x.shape[-1]).contiguous(), layer.trellis).reshape(*x.shape[:-1], -1)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the head is never an input embedding (Qwen4 is untied)")
