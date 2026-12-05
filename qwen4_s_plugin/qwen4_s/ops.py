"""Qwen4 S trellis layers on CUDA: runtime-compiled kernels (kernels.cu) behind torch custom ops.

A stored matrix (FORMAT.md) is moved to the GPU once, re-laid out as interleaved big-endian words (kernels.cu). Per call
the input is rotated and quantized to two int8 planes once, then:
  linear / head:  resident as level bytes, decoded once at load (decoding the trellis per call is ALU-bound, ~2.5x
                  slower at one token than reading bytes); 1 token: levels_gemv (dp4a); 2-8 tokens: levels_mma (int8
                  tensor cores, as fast at 8 tokens as at 1); longer: cuBLAS int8 GEMM.
  routed experts: trellis words (kept compressed: decoded per call); <= PAIR_TOKENS tokens: the (token, expert) pairs
                  grouped by expert (moe_route), each expert's chunks decoded once for its pairs, then silu * up,
                  rotation, the down gemv the same way and the weighted sum; longer: every expert decoded to bf16 once
                  and one torch._grouped_mm per matrix. A slot whose expert id is -1 (vLLM's "no expert", e.g. in
                  CUDA-graph warmup) contributes nothing.
All paths but the bf16 grouped one finish the same exact int32 dot products, so a token's output does not depend on its
batch.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open

from qwen4_s.package import Matrix, Package, tape_bytes

SOURCE = (Path(__file__).parent / "kernels.cu").read_text()
LEVELS_TOKENS = 8  # cuBLAS int8 GEMM needs 2 tokens > 16 rows; levels_mma takes up to 8 tokens (N = 8)
PAIR_TOKENS = 64  # every CUDA-graph batch (max_cudagraph_capture_size 64) stays on this sync-free path
TRANSFORM_THREADS = {2048: 128, 4096: 256, 512: 32}  # kernels.cu TRANSFORM(..., WARPS): 32 WARPS
import os as _os
DEQUANT_CHUNK = int(_os.environ.get("QWEN4_DEQUANT_CHUNK", "16"))
MOE_FUSED = _os.environ.get("QWEN4_MOE_FUSED", "1") == "1"  # long inputs: moe_mma (fused decode + int8 MMA)
# auto: mma2 (B=2) when an expert gets <= 8 pairs on average, else mma (measured 2026-12-05, 1 layer x 128 experts:
# 256 tok mma2 0.69 / mma 0.82 ms; 512+ tok mma fastest; mma3 / mma4 / mma2 B=4,8 never better)
MOE_KERNEL = _os.environ.get("QWEN4_MOE_KERNEL", "auto")
FORCE_B = None  # tests: force mma2's n-tiles per pass
SPLIT_CTAS = 296  # levels_gemv / levels_mma split a matrix's columns until it has about this many CTAs (2 per B200 SM)


@cache
def module() -> "torch.cuda._utils._CudaModule":
    binary, _ = torch.cuda._utils._nvrtc_compile(SOURCE, "levels", nvcc_options=["-std=c++17"])
    return torch.cuda._utils._cuda_load_module(binary)


@cache
def kernel(name: str):
    return getattr(module(), name)


def compile_all() -> None:
    """Compile and look up every kernel up front, so nothing compiles during CUDA graph capture."""
    names = [f"{kind}_{n}" for kind in ("transform", "rotate") for n in TRANSFORM_THREADS]
    names += ["act_transform_512", "act_rotate_512", "moe_route", "moe_combine", "levels", "expert_dequant", "embed_rows",
              "decode_rows", "ngram_int4_rows"]
    names += [f"moe_gemv_{site}_{pairs}" for site in ("gate_up", "down") for pairs in ("p1", "p4", "p1_m")]
    names += ["moe_route_m", "moe_combine_m", "router_gemv_f32", "router_gemv_bf16"]
    names += ["moe_mma_gate_up", "moe_mma_down"]
    names += [f"moe_mma2_{site}_b{b}" for site in ("gate_up", "down") for b in (1, 2, 4, 8)]
    names += ["moe_mma3_gate_up", "moe_mma3_down", "moe_mma4_gate_up", "moe_mma4_down"]
    names += [f"w8a16_gemv_m{m}" for m in (1, 2, 4, 8)]
    names += [f"prefill_output_{out}" for out in ("bf16", "f32")]
    names += [f"{kind}_{out}" for kind in ("levels_gemv", "levels_mma") for out in ("bf16", "f32")]
    for name in names:
        kernel(name)


def row_words(cols: int, bits: int) -> int:
    return (16 + (cols // 2 - 1) * bits + 31) // 32


def kernel_words(tapes: torch.Tensor, rows: int, cols: int, bits: int) -> torch.Tensor:
    """Byte tapes [rows * tape_bytes] -> int32 words [rows / 32, W, 32]: each row's stream as big-endian words, 32 rows
    interleaved per word."""
    assert rows % 32 == 0
    stride, words = tape_bytes(cols, bits), row_words(cols, bits)
    padded = torch.zeros(rows, 4 * words, dtype=torch.uint8, device=tapes.device)
    padded[:, :stride] = tapes.view(rows, stride)
    big_endian = padded.view(rows, words, 4).flip(-1).contiguous().view(torch.int32).view(rows, words)
    return big_endian.view(rows // 32, 32, words).transpose(1, 2).contiguous()


@dataclass
class Stored:
    """A stored matrix (E = 1) or expert stack in kernel layout."""

    rows: int
    cols: int
    bits: list[int]
    words: torch.Tensor  # int32, all experts' kernel words back to back
    word_offset: torch.Tensor  # int64 [E]: first word of each expert
    bits_gpu: torch.Tensor  # uint8 [E]
    scales: torch.Tensor  # float32 [E, rows]

    @staticmethod
    def load(matrix: Matrix, device: torch.device, experts: list[int] | None = None) -> "Stored":
        """experts: the global expert ids to keep, in local-slot order (expert parallelism); None keeps all."""
        experts = list(range(len(matrix.bits))) if experts is None else experts
        parts, offsets, total = [], [], 0
        for expert in experts:
            bits = matrix.bits[expert]
            size = matrix.rows * tape_bytes(matrix.cols, bits)
            tape = matrix.tapes[matrix.offsets[expert] : matrix.offsets[expert] + size].to(device)
            part = kernel_words(tape, matrix.rows, matrix.cols, bits)
            parts.append(part.view(-1))
            offsets.append(total)
            total += part.numel()
        parts.append(torch.zeros(32, dtype=torch.int32, device=device))  # the last chunk's next-word read stays in bounds
        bits = [matrix.bits[e] for e in experts]
        return Stored(matrix.rows, matrix.cols, bits, torch.cat(parts),
                      torch.tensor(offsets, dtype=torch.int64, device=device),
                      torch.tensor(bits, dtype=torch.uint8, device=device), matrix.scales[experts].to(device))

    @staticmethod
    def stack(blocks: list["Stored"]) -> "Stored":
        """Row blocks that read the same input (E = 1, same cols and T) as one matrix: one kernel launch."""
        first = blocks[0]
        assert all(len(b.bits) == 1 and b.bits == first.bits and b.cols == first.cols for b in blocks)
        words = torch.cat([b.words[:-32] for b in blocks] + [first.words[-32:]])  # one zero pad at the end
        return Stored(sum(b.rows for b in blocks), first.cols, first.bits, words, first.word_offset, first.bits_gpu,
                      torch.cat([b.scales for b in blocks], dim=1))


class Rotation:
    """x_rot = R (signs * x), R = kron(H, Q), quantized (transform_<cols>) or as bf16 (rotate_<cols>)."""

    def __init__(self, package: Package, cols: int, device: torch.device) -> None:
        signs, q = package.rotation(cols)
        self.cols = cols
        self.signs = signs.to(device)
        self.small_q = q.reshape(-1).contiguous().to(device)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert x.data_ptr() % 16 == 0  # the transform kernels load x in vectors
        tokens = x.shape[0]
        q = torch.empty(tokens, self.cols // 4, 2, dtype=torch.int32, device=x.device)
        stats = torch.empty(tokens, 8, dtype=torch.float32, device=x.device)
        kernel(f"transform_{self.cols}")(grid=(tokens, 1, 1), block=(TRANSFORM_THREADS[self.cols], 1, 1),
                                         args=[x, self.signs, self.small_q, q, stats])
        return q, stats

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        assert x.data_ptr() % 16 == 0
        out = torch.empty_like(x)
        kernel(f"rotate_{self.cols}")(grid=(x.shape[0], 1, 1), block=(TRANSFORM_THREADS[self.cols], 1, 1),
                                      args=[x, self.signs, self.small_q, out])
        return out


@cache
def rotation(package: Package, cols: int, device: torch.device) -> Rotation:
    return Rotation(package, cols, device)


def planes(q: torch.Tensor) -> torch.Tensor:
    """q [tokens, cols / 4, 2] words -> int8 [2 * tokens, cols]: plane 0 of every token, then plane 1."""
    tokens, groups, _ = q.shape
    return q.permute(2, 0, 1).contiguous().view(torch.int8).view(2 * tokens, 4 * groups)


class Resident:
    """A matrix as level + 54 bytes [rows, cols] (int8), with its row scales [rows]. levels_gemv (32-row CTAs) and
    levels_mma (16-row CTAs) cut the columns into split_one / split_few slices when the matrix has too few row blocks to
    fill the GPU; acc and counter are the slices' int32 sums and arrival counts (zero between calls; the kernels reset
    them)."""

    def __init__(self, levels: torch.Tensor, scales: torch.Tensor) -> None:
        self.rows, self.cols = levels.shape
        self.levels, self.scales = levels, scales
        self.split_one = max(1, min(-(-SPLIT_CTAS // (self.rows // 32)), self.cols // 16 // 128))  # >= 4 steps a lane
        self.split_few = max(1, min(-(-SPLIT_CTAS // (self.rows // 16)), self.cols // 64 // 8))  # >= 1 span a warp
        used = max(self.split_one, self.split_few) > 1  # unsplit calls never touch them
        self.acc = torch.zeros(LEVELS_TOKENS, 2, self.rows * used, dtype=torch.int32, device=levels.device)
        self.counter = torch.zeros(self.rows // 16 * used, dtype=torch.int32, device=levels.device)

    @staticmethod
    def decode(block: Stored) -> "Resident":
        """A stored matrix (E = 1) decoded once."""
        assert len(block.bits) == 1
        levels = torch.empty(block.rows, block.cols, dtype=torch.int8, device=block.words.device)
        kernel("levels")(grid=(block.rows // 32, 1, 1), block=(256, 1, 1),
                         args=[block.words, block.bits[0], block.cols, levels])
        return Resident(levels, block.scales[0].contiguous())


def matmul(x: torch.Tensor, rotate: Rotation, matrix: Resident, dtype: torch.dtype) -> torch.Tensor:
    """[tokens, matrix.rows] (bf16 or float32) = the matrix applied to x."""
    tokens = x.shape[0]
    suffix = {torch.bfloat16: "bf16", torch.float32: "f32"}[dtype]
    out = torch.empty(tokens, matrix.rows, dtype=dtype, device=x.device)
    q, stats = rotate.quantize(x)
    if tokens == 1:
        kernel(f"levels_gemv_{suffix}")(grid=(matrix.rows // 32, matrix.split_one, 1), block=(256, 1, 1),
                                        args=[matrix.levels, matrix.cols, matrix.scales, q, stats, out, matrix.acc,
                                              matrix.counter])
        return out
    if tokens <= LEVELS_TOKENS:
        kernel(f"levels_mma_{suffix}")(grid=(matrix.rows // 16, matrix.split_few, 1), block=(256, 1, 1),
                                       args=[matrix.levels, matrix.cols, matrix.scales, q, tokens, stats, out,
                                             matrix.acc, matrix.counter])
        return out
    products = torch._int_mm(planes(q), matrix.levels.t())
    kernel(f"prefill_output_{suffix}")(grid=(-(-matrix.rows // 256), tokens, 1), block=(256, 1, 1),
                                       args=[products, tokens, matrix.rows, matrix.scales, stats, out])
    return out


class Linear:
    """vLLM's fused linear: the stored matrices of its row blocks, stacked (they share one input)."""

    def __init__(self, package: Package, names: list[str], device: torch.device) -> None:
        self.matrix = Resident.decode(Stored.stack([Stored.load(package.matrix(name), device) for name in names]))
        self.rotation = rotation(package, self.matrix.cols, device)
        self.out_features = self.matrix.rows

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return matmul(x, self.rotation, self.matrix, torch.bfloat16)


class Head:
    """lm_head: float32 logits (the MTP drafter shares it)."""

    def __init__(self, package: Package, name: str, device: torch.device, rows: tuple[int, int] | None = None) -> None:
        """rows: this rank's vocabulary rows [start, end) under tensor parallelism (None: all)."""
        matrix = Resident.decode(Stored.load(package.matrix(name), device))
        if rows is not None and rows != (0, matrix.rows):
            start, end = rows
            assert start % 32 == 0 and (end - start) % 32 == 0, rows
            levels = matrix.levels[start:end].contiguous()
            scales = matrix.scales[start:end].contiguous()
            del matrix
            # no torch.cuda.empty_cache() here: under WSL the released blocks still count as used for a while, and
            # vLLM's KV sizing on rank 0 lost ~0.7 GiB to it (2026-12-05). The caching allocator reuses them anyway.
            matrix = Resident(levels, scales)
        self.matrix = matrix
        self.rotation = rotation(package, self.matrix.cols, device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return matmul(x, self.rotation, self.matrix, torch.float32)


class Experts:
    """Routed experts of one layer: gate_up [256, 1024, 2048] and down [256, 2048, 512]."""

    def __init__(self, package: Package, prefix: str, device: torch.device, experts: list[int] | None = None) -> None:
        self.gate_up = Stored.load(package.matrix(f"{prefix}.gate_up_proj"), device, experts)
        self.down = Stored.load(package.matrix(f"{prefix}.down_proj"), device, experts)
        self.rotate_in = rotation(package, self.gate_up.cols, device)
        self.rotate_down = rotation(package, self.down.cols, device)
        self.identity = torch.arange(1025, dtype=torch.int32, device=device)  # one token: each pair its own group

    def __call__(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= PAIR_TOKENS:
            return self.pairs(x, topk_weights, topk_ids)
        if MOE_FUSED:
            return self.fused(x, topk_weights, topk_ids)
        return self.grouped(x, topk_weights, topk_ids)

    def fused(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """A long input on int8 tensor cores (moe_mma): pairs sorted by expert on the device (no host sync, no
        1024-pair limit), each expert's trellis decoded once per 32-row group and 64-pair batch, the same integer
        products as moe_gemv. "No expert" / other ranks' slots (-1) sort past the last group and are skipped."""
        tokens, topk = topk_ids.shape
        count, experts = tokens * topk, len(self.gate_up.bits)
        flat = topk_ids.reshape(-1).long()
        flat = torch.where(flat < 0, experts, flat)
        order64 = torch.argsort(flat, stable=True)
        ends = torch.searchsorted(flat[order64], torch.arange(1, experts + 1, device=x.device))
        group_start = torch.zeros(experts + 1, dtype=torch.int32, device=x.device)
        group_start[1:] = ends.to(torch.int32)
        order = order64.to(torch.int32)
        q, stats = self.rotate_in.quantize(x)
        g, d, r = self.gate_up, self.down, self.rotate_down
        gate_up = torch.zeros(count, g.rows, dtype=torch.bfloat16, device=x.device)
        name_up, name_down = "moe_mma_gate_up", "moe_mma_down"
        rows_per_cta = 32
        kind = MOE_KERNEL
        if kind == "auto":
            kind = "mma2" if tokens * topk / 256 <= 8 else "mma"
        if kind == "mma4":  # moe_mma rounds, MMA spread over all 8 warps for any pair count
            name_up, name_down = "moe_mma4_gate_up", "moe_mma4_down"
        if kind == "mma3":  # 128 rows per CTA: activation fragments reused over 4x the rows
            name_up, name_down, rows_per_cta = "moe_mma3_gate_up", "moe_mma3_down", 128
        if kind == "mma2":  # per-warp decode + MMA (B n-tiles per pass)
            b = FORCE_B or 2
            name_up, name_down = f"moe_mma2_gate_up_b{b}", f"moe_mma2_down_b{b}"
        kernel(name_up)(grid=(g.rows // rows_per_cta, experts, 1), block=(256, 1, 1),
                                  args=[g.words, g.word_offset, g.bits_gpu, g.scales, group_start, order, topk, q,
                                        stats, gate_up])
        down_q = torch.empty(count, d.cols // 4, 2, dtype=torch.int32, device=x.device)
        down_stats = torch.empty(count, 8, dtype=torch.float32, device=x.device)
        kernel("act_transform_512")(grid=(count, 1, 1), block=(32, 1, 1),
                                    args=[gate_up, r.signs, r.small_q, down_q, down_stats])
        y = torch.empty(count, d.rows, dtype=torch.bfloat16, device=x.device)
        kernel(name_down)(grid=(d.rows // rows_per_cta, experts, 1), block=(256, 1, 1),
                               args=[d.words, d.word_offset, d.bits_gpu, d.scales, group_start, order, 1, down_q,
                                     down_stats, y])
        out = torch.empty(tokens, d.rows, dtype=torch.bfloat16, device=x.device)
        kernel("moe_combine")(grid=(tokens, d.rows // 256, 1), block=(256, 1, 1),
                              args=[y, topk_weights.float().contiguous(), topk_ids.to(torch.int32).contiguous(), topk,
                                    d.rows, out])
        return out

    def pairs(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
              emap: torch.Tensor | None = None) -> torch.Tensor:
        """emap: global expert id -> this rank's slot (int32, -1 elsewhere). Given, topk_ids are vLLM's global ids and
        the kernels map them in place (no separate index / cast launches per layer, 2026-12-05)."""
        tokens, topk = topk_ids.shape
        count = tokens * topk
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()  # the kernels read vLLM's ids in place
        assert count <= 1024  # moe_route's one CTA
        mapped = ""
        if tokens == 1:  # top-k experts are distinct: every pair is its own group
            group_expert, group_start, order, pairs = topk_ids, self.identity[: count + 1], self.identity[:count], "p1"
            if emap is not None:
                mapped = "_m"
        else:
            pairs = "p4"
            order = torch.empty(count, dtype=torch.int32, device=x.device)
            group_expert = torch.empty(count, dtype=torch.int32, device=x.device)
            group_start = torch.empty(count + 1, dtype=torch.int32, device=x.device)
            if emap is None:
                kernel("moe_route")(grid=(1, 1, 1), block=(1024, 1, 1),
                                    args=[topk_ids, count, order, group_expert, group_start])
            else:
                kernel("moe_route_m")(grid=(1, 1, 1), block=(1024, 1, 1),
                                      args=[topk_ids, emap, count, order, group_expert, group_start])
        q, stats = self.rotate_in.quantize(x)
        g, d, r = self.gate_up, self.down, self.rotate_down
        gate_up = torch.empty(count, g.rows, dtype=torch.bfloat16, device=x.device)
        ge = [group_expert, emap] if mapped else [group_expert]
        kernel(f"moe_gemv_gate_up_{pairs}{mapped}")(grid=(g.rows // 32, count, 1), block=(256, 1, 1),
                                                    args=[g.words, g.word_offset, g.bits_gpu, g.scales, *ge,
                                                          group_start, order, topk, q, stats, gate_up])
        down_q = torch.empty(count, d.cols // 4, 2, dtype=torch.int32, device=x.device)
        down_stats = torch.empty(count, 8, dtype=torch.float32, device=x.device)
        kernel("act_transform_512")(grid=(count, 1, 1), block=(32, 1, 1),
                                    args=[gate_up, r.signs, r.small_q, down_q, down_stats])
        y = torch.empty(count, d.rows, dtype=torch.bfloat16, device=x.device)
        kernel(f"moe_gemv_down_{pairs}{mapped}")(grid=(d.rows // 32, count, 1), block=(256, 1, 1),
                                                 args=[d.words, d.word_offset, d.bits_gpu, d.scales, *ge, group_start,
                                                       order, 1, down_q, down_stats, y])
        out = torch.empty(tokens, d.rows, dtype=torch.bfloat16, device=x.device)
        if emap is None:
            kernel("moe_combine")(grid=(tokens, d.rows // 256, 1), block=(256, 1, 1),
                                  args=[y, topk_weights.float().contiguous(), topk_ids, topk, d.rows, out])
        else:
            kernel("moe_combine_m")(grid=(tokens, d.rows // 256, 1), block=(256, 1, 1),
                                    args=[y, topk_weights.float().contiguous(), topk_ids, emap, topk, d.rows, out])
        return out

    @staticmethod
    def dequant(stored: Stored, first: int = 0, last: int | None = None) -> torch.Tensor:
        """Experts [first, last) of a stack as rotated bf16 weights [last - first, rows, cols]."""
        last = len(stored.bits) if last is None else last
        out = torch.empty(last - first, stored.rows, stored.cols, dtype=torch.bfloat16, device=stored.words.device)
        kernel("expert_dequant")(grid=(last - first, stored.rows // 32, 1), block=(256, 1, 1),
                                 args=[stored.words, stored.word_offset[first:last], stored.bits_gpu[first:last],
                                       stored.scales[first:last], stored.rows, stored.cols, out])
        return out

    def _grouped_mm_chunked(self, rows: torch.Tensor, stored: Stored, offsets: torch.Tensor, ends: list[int],
                            out: torch.Tensor) -> None:
        """out[s:e] = rows[s:e] @ expert^T per expert group, decoding DEQUANT_CHUNK experts at a time (bounded bf16
        temporary instead of every expert at once). Rows past the last group (other ranks' / no-expert slots) are left
        unwritten; moe_combine skips them."""
        experts = len(stored.bits)
        for first in range(0, experts, DEQUANT_CHUNK):
            last = min(experts, first + DEQUANT_CHUNK)
            start, end = (ends[first - 1] if first else 0), ends[last - 1]
            if end == start:
                continue
            weights = self.dequant(stored, first, last).transpose(1, 2)
            out[start:end] = torch._grouped_mm(rows[start:end], weights, offs=offsets[first:last] - start)

    def grouped(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """A long input routes to nearly every expert: the pairs are sorted by expert, the experts are decoded to bf16
        DEQUANT_CHUNK at a time and run as torch._grouped_mm over their pairs, and moe_combine sums each token's slots
        in order like the pairs path. One host sync per call (the group ends), long inputs only (eager)."""
        tokens, topk = topk_ids.shape
        count, experts = tokens * topk, len(self.gate_up.bits)
        flat = topk_ids.reshape(-1).long()
        flat = torch.where(flat < 0, experts, flat)  # "no expert" / other ranks' slots sort past the last group: skipped
        order = torch.argsort(flat, stable=True)
        offsets = torch.searchsorted(flat[order], torch.arange(1, experts + 1, device=x.device)).to(torch.int32)
        ends = offsets.tolist()
        rows = torch.index_select(self.rotate_in.rotate(x), 0, order // topk)
        gate_up = torch.zeros(count, self.gate_up.rows, dtype=torch.bfloat16, device=x.device)
        self._grouped_mm_chunked(rows, self.gate_up, offsets, ends, gate_up)
        hidden = torch.empty(count, self.down.cols, dtype=torch.bfloat16, device=x.device)
        r = self.rotate_down
        kernel("act_rotate_512")(grid=(count, 1, 1), block=(32, 1, 1), args=[gate_up, r.signs, r.small_q, hidden])
        y_sorted = torch.zeros(count, self.down.rows, dtype=torch.bfloat16, device=x.device)
        self._grouped_mm_chunked(hidden, self.down, offsets, ends, y_sorted)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(count, device=x.device)
        y = torch.index_select(y_sorted, 0, rank)
        out = torch.empty(tokens, self.down.rows, dtype=torch.bfloat16, device=x.device)
        ids = topk_ids.to(torch.int32).contiguous()
        kernel("moe_combine")(grid=(tokens, self.down.rows // 256, 1), block=(256, 1, 1),
                              args=[y, topk_weights.float().contiguous(), ids, topk, self.down.rows, out])
        return out


class Embedding:
    """Token embedding rows decoded on lookup (byte tapes kept as stored)."""

    def __init__(self, package: Package, name: str, device: torch.device) -> None:
        matrix = package.matrix(name)
        assert matrix.experts == 1 and matrix.cols == 2048
        self.tapes = matrix.tapes.to(device)
        self.scales = matrix.scales[0].contiguous().to(device)
        self.bits, self.row_bytes, self.cols = matrix.bits[0], tape_bytes(matrix.cols, matrix.bits[0]), matrix.cols
        signs, q = package.rotation(matrix.cols)
        self.signs, self.small_q = signs.to(device), q.reshape(-1).contiguous().to(device)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.reshape(-1).to(torch.int32)
        out = torch.empty(ids.numel(), self.cols, dtype=torch.bfloat16, device=ids.device)
        kernel("embed_rows")(grid=(ids.numel(), 1, 1), block=(256, 1, 1),
                             args=[ids, self.tapes, self.row_bytes, self.bits, self.scales, self.signs, self.small_q, out])
        return out


def load_ngram_int4(directory: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The int4 n-gram table (FORMAT.md: directory/shard_NNN.safetensors) in pinned host memory: codes uint8 [rows, 64]
    and scales bf16 [rows], the checkpoint's 128 shards back to back."""
    files = sorted(directory.glob("shard_*.safetensors"))
    assert len(files) == 128, f"{directory}: {len(files)} shards"
    sizes = []
    for file in files:
        with safe_open(file, "pt") as handle:
            sizes.append(handle.get_slice("scales").get_shape()[0])
    codes = torch.empty(sum(sizes), 64, dtype=torch.uint8, device="cpu", pin_memory=True)  # vLLM builds under cuda
    scales = torch.empty(sum(sizes), dtype=torch.bfloat16, device="cpu", pin_memory=True)
    start = 0
    for file, size in zip(files, sizes):
        with safe_open(file, "pt") as handle:
            codes[start : start + size] = handle.get_tensor("codes")
            scales[start : start + size] = handle.get_tensor("scales")
        start += size
    return codes, scales


# torch.compile and CUDA graphs see opaque ops; the layers live in registries indexed by an int.
LAYERS: list = []


def register(layer) -> int:
    LAYERS.append(layer)
    return len(LAYERS) - 1


@torch.library.custom_op("qwen4_s::linear", mutates_args=())
def linear_op(x: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](x)


@linear_op.register_fake
def _(x: torch.Tensor, layer: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], LAYERS[layer].out_features, dtype=torch.bfloat16)


@torch.library.custom_op("qwen4_s::logits", mutates_args=())
def logits_op(x: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](x)


@logits_op.register_fake
def _(x: torch.Tensor, layer: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], LAYERS[layer].matrix.rows, dtype=torch.float32)


@torch.library.custom_op("qwen4_s::embed", mutates_args=())
def embed_op(ids: torch.Tensor, layer: int) -> torch.Tensor:
    return LAYERS[layer](ids)


@embed_op.register_fake
def _(ids: torch.Tensor, layer: int) -> torch.Tensor:
    return ids.new_empty(ids.numel(), LAYERS[layer].cols, dtype=torch.bfloat16)


ROUTER_MAX_TOKENS = 16


def router_gemv(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """MoE router logits for <= ROUTER_MAX_TOKENS tokens: x [M, K] bf16, weight [N, K] bf16 -> [M, N] out_dtype."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    name = "router_gemv_f32" if out_dtype == torch.float32 else "router_gemv_bf16"
    kernel(name)(grid=(n, 1, 1), block=(256, 1, 1), args=[x.contiguous(), weight, out, m, n, k])
    return out
