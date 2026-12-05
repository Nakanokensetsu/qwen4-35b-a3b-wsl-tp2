"""Qwen4Exp model classes whose token embedding and output head are trellis matrices.

vLLM builds `embed_tokens` (VocabParallelEmbedding) and `lm_head` (ParallelLMHead) without a quantization config, so
each would allocate a bf16 [248320, 2048] table (1.02 GB) and expect it in the checkpoint. While these subclasses
construct, the two names in vLLM's Qwen4Exp modules build a trellis embedding and a head that asks our quantization
config instead. The MTP drafter gets placeholders: vLLM hands it the target's embedding and head after loading. The
classes register under vLLM's own names, so everything keyed on the architecture (the n-gram engram setup) still
applies, and they behave exactly like vLLM's unless the checkpoint is Qwen4 S. The package's n-gram table is int4
(ngram-int4/): NgramInt4Table replaces vLLM's pinned-host table.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.models.qwen4_exp.nvidia import model as qwen_model
from vllm.models.qwen4_exp.nvidia import mtp as qwen_mtp
from vllm.models.qwen4_exp.nvidia import ngram_embedding as qwen_ngram
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from qwen4_s import ops
from qwen4_s.quant import Qwen4SConfig, device
from qwen4_s.ssd_embedding import SSDEmbedding, ssd_embed_dir

EMBEDDING = "model.language_model.embed_tokens.weight"


class TrellisEmbedding(torch.nn.Module):
    def __init__(self, config: Qwen4SConfig) -> None:
        super().__init__()
        self.trellis = ops.register(ops.Embedding(config.package(), EMBEDDING, device()))
        ops.compile_all()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return ops.embed_op(ids.reshape(-1), self.trellis).view(*ids.shape, -1)


class SharedPlaceholder(torch.nn.Module):
    """The drafter's embedding or head before vLLM swaps in the target's."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        # the checkpoint's bf16 embed_tokens / lm_head weights are offered to the drafter too: accept and drop them
        self.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
        self.weight.weight_loader = lambda param, loaded, *a, **k: None

    def forward(self, *args, **kwargs):
        raise AssertionError("the MTP drafter uses the target's embedding and head")


@contextmanager
def swap_vocabulary(module, embedding, head):
    original = module.VocabParallelEmbedding, module.ParallelLMHead
    module.VocabParallelEmbedding, module.ParallelLMHead = embedding, head
    try:
        yield
    finally:
        module.VocabParallelEmbedding, module.ParallelLMHead = original


@contextmanager
def trellis_vocabulary(module, quant_config, embedding, head):
    if not getattr(quant_config, "trellis_vocabulary", False):
        yield
        return
    original = module.VocabParallelEmbedding, module.ParallelLMHead
    module.VocabParallelEmbedding = embedding
    module.ParallelLMHead = head
    try:
        yield
    finally:
        module.VocabParallelEmbedding, module.ParallelLMHead = original


class NgramInt4Table(torch.nn.Module):
    """vLLM's pinned-host n-gram table (Qwen4ExpPLEPinnedHostEmbedding) for an int4 table: the rows stay int4 in pinned
    host memory, and the side-stream lookup reads them through UVA and writes bf16 rows (so dequantize is a cast)."""

    supports_prefetch = True

    def __init__(self, directory: Path, num_embeddings: int, embedding_dim: int, *, params_dtype, padding_size, prefix,
                 embedding_method, num_ngram_heads: int, max_total_tokens: int, data_parallel_rank: int,
                 reduce_results: bool) -> None:
        super().__init__()
        del params_dtype, padding_size, prefix, embedding_method, reduce_results  # vLLM's bf16 table arguments
        assert embedding_dim == 128 and data_parallel_rank == 0, (embedding_dim, data_parallel_rank)
        self.codes, self.scales = ops.load_ngram_int4(directory)
        assert num_embeddings == len(self.codes), (num_embeddings, len(self.codes))
        self.org_vocab_size = num_embeddings  # vLLM's load_weights sizes checkpoint shards from it (the package has none)
        self.weight = self.codes  # vLLM logs the table's dtype, device and pinning
        self.codes_uva = get_accelerator_view_from_cpu_tensor(self.codes)
        self.scales_uva = get_accelerator_view_from_cpu_tensor(self.scales)
        self.stream = torch.cuda.Stream(device=self.codes_uva.device)
        self.rows = torch.empty(max_total_tokens, num_ngram_heads, embedding_dim, dtype=torch.bfloat16,
                                device=self.codes_uva.device)
        ops.compile_all()

    @eager_break_during_capture
    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        assert ngram_ids.dtype == torch.int64 and ngram_ids.is_contiguous()
        self.stream.wait_stream(torch.cuda.current_stream())
        ngram_ids.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            ops.kernel("ngram_int4_rows")(grid=(ngram_ids.numel(), 1, 1), block=(16, 1, 1),
                                          args=[self.codes_uva, self.scales_uva, ngram_ids, self.rows])

    @eager_break_during_capture
    def _finish(self, rows: torch.Tensor, output: torch.Tensor) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)
        output.copy_(rows[: output.shape[0]].flatten(-2))

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        output = self.rows.new_empty(total_tokens, self.rows.shape[1] * self.rows.shape[2])
        self._finish(self.rows, output)
        return output

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        return embeddings.to(output_dtype)


class NgramInt4DiskTable(qwen_ngram.Qwen4ExpPLEDiskOffloadEmbedding):
    """vLLM's disk-offload n-gram table (--engram-config '{"disk_offload": true}') for the int4 table: rows stay on the
    SSD in one file of 66-byte records (64 code bytes + bf16 scale; tools/ngram_int4_to_rows.py), not in host RAM.

    vLLM calls copy_ids_to_host / stage_rows each step after a stream sync (stage_checkpoint_rows): the step's distinct
    ids are gathered from the memory-mapped file (OS page cache, no pinned table) into a pinned buffer and copied to
    fixed device buffers; staged_rows (inside the forward, CUDA-graph safe) decodes them to bf16 with ngram_int4_rows."""

    supports_prefetch = False

    def __init__(self, path: Path, num_embeddings: int, embedding_dim: int, *, params_dtype, padding_size, prefix,
                 embedding_method, num_ngram_heads: int, max_total_tokens: int, data_parallel_rank: int,
                 reduce_results: bool) -> None:
        torch.nn.Module.__init__(self)
        del params_dtype, padding_size, prefix, embedding_method, reduce_results
        assert embedding_dim == 128 and data_parallel_rank == 0, (embedding_dim, data_parallel_rank)
        self.records = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 66)
        assert num_embeddings <= len(self.records), (num_embeddings, len(self.records))
        self.org_vocab_size = num_embeddings
        self.weight = torch.empty(0, embedding_dim, dtype=torch.uint8, device="cpu")  # vLLM logs the table's dtype / device
        self.heads = num_ngram_heads
        cap = max_total_tokens * num_ngram_heads
        dev = device()
        self._host_ids = torch.empty(max_total_tokens, num_ngram_heads, dtype=torch.long, device="cpu", pin_memory=True)
        self._host_rec = torch.empty(cap, 66, dtype=torch.uint8, device="cpu", pin_memory=True)
        self._host_inv = torch.empty(cap, dtype=torch.long, device="cpu", pin_memory=True)
        self._dev_rec = torch.zeros(cap, 66, dtype=torch.uint8, device=dev)
        self._dev_codes = torch.zeros(cap, 64, dtype=torch.uint8, device=dev)
        self._dev_scales = torch.zeros(cap, dtype=torch.bfloat16, device=dev)
        self._dev_inv = torch.arange(cap, dtype=torch.long, device=dev)  # identity: stage_rows keeps duplicates
        self._rows = torch.zeros(max_total_tokens, num_ngram_heads, embedding_dim, dtype=torch.bfloat16, device=dev)
        ops.compile_all()

    def accept_checkpoint_shard(self, *args, **kwargs) -> None:
        raise AssertionError("the int4 n-gram table is read from its record file, not the checkpoint")

    def bind_file_shards(self) -> None:
        pass

    def copy_ids_to_host(self, ids: torch.Tensor) -> None:
        self._host_ids[: ids.shape[0]].copy_(ids, non_blocking=True)

    def stage_rows(self, num_tokens: int) -> None:
        # No de-duplication (2026-12-05): a decode step has a handful of ids, and torch's unique / the inverse copy cost
        # more CPU time (GPU idle) than reading a duplicate 66-byte record. _dev_inv stays the identity.
        ids = self._host_ids[:num_tokens].numpy().reshape(-1)
        n = ids.shape[0]
        np.take(self.records, ids, axis=0, out=self._host_rec[:n].numpy())
        self._dev_rec[:n].copy_(self._host_rec[:n], non_blocking=True)
        self._dev_codes[:n].copy_(self._dev_rec[:n, :64])
        self._dev_scales[:n].copy_(self._dev_rec[:n, 64:].contiguous().view(torch.bfloat16).view(-1))

    def staged_rows(self, num_tokens: int) -> torch.Tensor:
        count = num_tokens * self.heads
        ops.kernel("ngram_int4_rows")(grid=(count, 1, 1), block=(16, 1, 1),
                                      args=[self._dev_codes, self._dev_scales, self._dev_inv[:count], self._rows])
        return self._rows[:num_tokens].flatten(-2)

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        return None

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        raise RuntimeError("the disk table has no prefetch")

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        return embeddings.to(output_dtype)  # staged_rows already decoded the int4 rows to bf16


@contextmanager
def int4_ngram_table(quant_config):
    """NgramInt4Table where vLLM builds its pinned-host table, reading the package's ngram-int4/ (FORMAT.md)."""
    if not getattr(quant_config, "ngram_int4", False):
        yield
        return
    directory = Path(quant_config.package_dir, "ngram-int4")

    def device_table(*args, **kwargs):
        raise AssertionError("the int4 n-gram table needs --engram-config with disk_offload (SSD) or cpu_offload")

    original_disk = qwen_ngram.Qwen4ExpPLEDiskOffloadEmbedding
    records = Path(quant_config.package_dir, "ngram-int4.rows")
    if not records.exists():
        records = Path(str(quant_config.package_dir) + "-ngram-int4.rows")

    class DiskTable(NgramInt4DiskTable):  # built where vLLM builds its disk table; isinstance checks still hold
        def __init__(self, *args, **kwargs):
            super().__init__(records, *args, **kwargs)

    original = qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding, qwen_ngram.Qwen4ExpPLEDeviceEmbedding
    qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding = lambda *args, **kwargs: NgramInt4Table(directory, *args, **kwargs)
    qwen_ngram.Qwen4ExpPLEDeviceEmbedding = device_table
    qwen_ngram.Qwen4ExpPLEDiskOffloadEmbedding = DiskTable
    try:
        yield
    finally:
        qwen_ngram.Qwen4ExpPLEPinnedHostEmbedding, qwen_ngram.Qwen4ExpPLEDeviceEmbedding = original
        qwen_ngram.Qwen4ExpPLEDiskOffloadEmbedding = original_disk


class Qwen4SForConditionalGeneration(qwen_model.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        config = vllm_config.quant_config
        if not getattr(config, "trellis_vocabulary", False):
            # the hybrid: token embedding on SSD (QWEN4_SSD_EMBED_DIR) or vLLM's; head from the package if trellis_head
            embedding, head = qwen_model.VocabParallelEmbedding, qwen_model.ParallelLMHead
            directory = ssd_embed_dir()
            if directory:
                def embedding(num_embeddings, embedding_dim, *args, **kwargs):
                    return SSDEmbedding(num_embeddings, embedding_dim, directory)
            if getattr(config, "trellis_head", False):
                original_head = qwen_model.ParallelLMHead

                def head(vocab: int, hidden: int, prefix: str = "", **kwargs):
                    kwargs.pop("quant_config", None)
                    return original_head(vocab, hidden, quant_config=config, prefix=prefix, **kwargs)
            with swap_vocabulary(qwen_model, embedding, head), int4_ngram_table(config):
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        original_head = qwen_model.ParallelLMHead

        def head(vocab: int, hidden: int, prefix: str = "", **kwargs):
            return original_head(vocab, hidden, quant_config=config, prefix=prefix, **kwargs)

        trellis_index = json.load(open(Path(config.package_dir, "trellis.safetensors.index.json")))["weight_map"]
        original_embedding = qwen_model.VocabParallelEmbedding  # a bf16 embedding ships in the dense part
        embedding = (lambda *args, **kwargs: TrellisEmbedding(config)) if f"{EMBEDDING}.trellis" in trellis_index else original_embedding
        with trellis_vocabulary(qwen_model, config, embedding, head), int4_ngram_table(config):
            super().__init__(vllm_config=vllm_config, prefix=prefix)


def _drop_int8_ba(weights):
    """QWEN4_BA_OVERLAP=1: in_proj_b / in_proj_a come as bf16 from ba-bf16.safetensors (tools/make_ba_bf16.py); the
    dense files still hold their int8 copies, which the loader reads regardless of the index. Drop those."""
    import re

    pat = re.compile(r"\.linear_attn\.in_proj_[ab]\.weight_(packed|scale|shape)$")
    for name, tensor in weights:
        if not pat.search(name):
            yield name, tensor


def _load_weights_without_int8_ba(cls):
    original = cls.load_weights

    def load_weights(self, weights):
        if __import__("os").environ.get("QWEN4_BA_OVERLAP") == "1":
            weights = _drop_int8_ba(weights)
        return original(self, weights)

    cls.load_weights = load_weights
    return cls


_load_weights_without_int8_ba(Qwen4SForConditionalGeneration)


class Qwen4SMTP(qwen_mtp.Qwen4ExpMTP):
    """Untested: the drafter's own layer is bf16; it borrows the target's trellis embedding and head."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        if not getattr(vllm_config.quant_config, "trellis_vocabulary", False) and not getattr(
                vllm_config.quant_config, "trellis_head", False):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        # hybrid (trellis head, SSD embedding) too: no throwaway bf16 tables, vLLM swaps in the target's after loading
        with swap_vocabulary(qwen_mtp, lambda *args, **kwargs: SharedPlaceholder(),
                             lambda *args, **kwargs: SharedPlaceholder()):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        return
        with trellis_vocabulary(qwen_mtp, vllm_config.quant_config, lambda *args, **kwargs: SharedPlaceholder(),
                                lambda *args, **kwargs: SharedPlaceholder()):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
