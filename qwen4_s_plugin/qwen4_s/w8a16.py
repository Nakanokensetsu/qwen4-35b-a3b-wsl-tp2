"""W8A16 INT8 linears of the hybrid (compressed-tensors pack-quantized, group 128, symmetric) without Marlin.

Marlin reached ~50% of the memory bandwidth on these shapes at decode (profile 2026-12-05). The weights stay as
stored (bytes w + 128, row-major [N, K]; scales bf16 [N, K / 128]), so memory does not grow:
  M <= 8 : w8a16_gemv_m{1,2,4,8} (kernels.cu): each weight byte read once, fp32 accumulation
  M > 8  : Triton GEMM that turns each int8 tile into bf16 in registers and runs tl.dot per 128-column group
QWEN4_W8A16=0 keeps vLLM's Marlin path.
"""

import os

import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.linear import LinearMethodBase

from qwen4_s import ops

ENABLED = os.environ.get("QWEN4_W8A16", "0") == "1"  # 既定は切(本番のMarlinに全域で負けた 2026-12-05 tools/bench_marlin_vs_w8a16.py)
GEMV_MAX = int(os.environ.get("QWEN4_W8A16_GEMV_MAX", "2"))  # これ以下の行数は専用GEMV、超えたらTriton(実測で決める)
GROUP = 128


@triton.jit
def _w8a16_mm(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_sn, stride_ym,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :], mask=m_mask[:, None], other=0.0)
        wb = tl.load(w_ptr + offs_n[None, :] * stride_wn + (k0 + offs_k)[:, None], mask=n_mask[None, :], other=128)
        w = (wb.to(tl.int32) - 128).to(tl.bfloat16)  # [BLOCK_K, BLOCK_N]
        s = tl.load(s_ptr + offs_n * stride_sn + k0 // GROUP_K, mask=n_mask, other=0.0).to(tl.float32)
        acc += tl.dot(x, w, out_dtype=tl.float32) * s[None, :]
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(tl.bfloat16),
             mask=m_mask[:, None] & n_mask[None, :])


# (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages) by token count; 実測で決める(tools/tune_w8a16.py)
CONFIGS = {16: (16, 64, 128, 4, 3), 32: (32, 64, 128, 4, 3), 128: (64, 128, 64, 4, 3), 1 << 30: (128, 128, 64, 8, 3)}


def matmul(x: torch.Tensor, wbytes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16, wbytes uint8 [N, K] (w + 128), scales bf16 [N, K / 128] -> [M, N] bf16."""
    m, k = x.shape
    n = wbytes.shape[0]
    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    if m <= GEMV_MAX:
        mt = 1 if m == 1 else 2 if m == 2 else 4 if m <= 4 else 8
        if mt != m:  # pad the tokens up to the kernel's M (rows of zeros)
            xp = torch.zeros(mt, k, dtype=x.dtype, device=x.device)
            xp[:m] = x
            yp = torch.empty(mt, n, dtype=torch.bfloat16, device=x.device)
        else:
            xp, yp = x, y
        r = 4 if mt <= 2 else 2
        ops.kernel(f"w8a16_gemv_m{mt}")(grid=((n + 8 * r - 1) // (8 * r), 1, 1), block=(256, 1, 1),
                                       args=[wbytes, scales, xp, yp, n, k])
        if yp is not y:
            y.copy_(yp[:m])
        return y
    bm, bn, bk, warps, stages = next(c for limit, c in sorted(CONFIGS.items()) if m <= limit)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _w8a16_mm[grid](x, wbytes, scales, y, m, n, k, x.stride(0), wbytes.stride(0), scales.stride(0), y.stride(0),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_K=GROUP, num_warps=warps, num_stages=stages)
    return y


class W8A16Method(LinearMethodBase):
    """Wraps vLLM's CompressedTensorsLinearMethod for a W8A16 INT8 (group 128) layer: same parameters and loaders,
    but after loading the packed weights are kept as bytes (a view, no copy) instead of being repacked for Marlin."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def create_weights(self, layer, *args, **kwargs):
        return self.inner.create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        packed = layer.weight_packed.data  # int32 [N, K / 4]
        n = packed.shape[0]
        layer.w8_bytes = packed.contiguous().view(torch.uint8).view(n, -1)  # [N, K] bytes w + 128
        layer.w8_scales = layer.weight_scale.data.to(torch.bfloat16).contiguous()  # [N, K / 128]
        assert layer.w8_bytes.shape[1] == layer.w8_scales.shape[1] * GROUP, (layer.w8_bytes.shape, layer.w8_scales.shape)
        ops.compile_all()

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        shape = x.shape
        y = matmul(x.reshape(-1, shape[-1]).contiguous(), layer.w8_bytes, layer.w8_scales)
        if bias is not None:
            y = y + bias
        return y.reshape(*shape[:-1], y.shape[-1])

    def __getattr__(self, name):  # anything else (e.g. embedding hooks) from the wrapped method
        return getattr(self.inner, name)
