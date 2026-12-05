"""QWEN4_FUSE_BA=1: GDN層の in_proj_ba(int8, 各ランク32行)を in_proj_qkvz(int8)の後ろにつなげ、Marlin 1回で計算する(2026-12-05)。

in_proj_ba だけの Marlin は64行に詰めて1回約12µs(30層で約0.36ms/トークン)かかっていた。どちらも同じ入力
(hidden_states)なので、重み(compressed-tensors の weight_packed [N, K/4] と weight_scale [N, K/128])を出力方向に
連結し、Marlin の作り直し前(process_weights_after_loading の前)に1つの行列にする。forward では連結した出力を
qkvz 部分と ba 部分に分けて返す(qkvz_input を使う経路は使わない前提: Qwen4Exp は渡さない)。
"""
import dataclasses
import os

import torch

ENABLED = os.environ.get("QWEN4_FUSE_BA", "0") == "1"
PAD = int(os.environ.get("QWEN4_FUSE_BA_PAD", "256"))  # 256: 1行 28.3→17.5µs、512行 +6%(GPU1単体試験 2026-12-05)


class _FusedQKVZ(torch.nn.Module):
    def __init__(self, inner, nq: int, nb: int) -> None:
        super().__init__()
        self.inner = inner
        self.nq, self.nb = nq, nb
        self.__dict__["ba_out"] = None

    def forward(self, x):
        out, bias = self.inner(x)
        self.__dict__["ba_out"] = out[..., self.nq: self.nq + self.nb].contiguous()
        return out[..., : self.nq].contiguous(), bias


class _BAFromFused(torch.nn.Module):
    def __init__(self, fused: _FusedQKVZ, original) -> None:
        super().__init__()
        self.__dict__["fused"] = fused  # not a child: avoid processing / state-dict duplication
        self.original = original  # keeps vLLM's post-load pass happy (its weights stay loaded, unused)

    def forward(self, x):
        return self.fused.ba_out, None


def _fuse(gdn) -> bool:
    q, b = gdn.in_proj_qkvz, gdn.in_proj_ba
    sq, sb = getattr(q, "scheme", None), getattr(b, "scheme", None)
    kq, kb = getattr(sq, "kernel", None), getattr(sb, "kernel", None)
    if kq is None or kb is None or type(kq).__name__ != "MarlinLinearKernel" or type(kb) is not type(kq):
        return False
    if q.input_size_per_partition != b.input_size_per_partition or getattr(gdn, "_ba_stream", None) is not None:
        return False
    nq, nb, k = q.output_size_per_partition, b.output_size_per_partition, q.input_size_per_partition
    pad = (-(nq + nb)) % PAD  # zero rows so the fused N stays on Marlin's wide tiles (32 extra rows alone slow prefill)
    for name in ("weight_packed", "weight_scale"):
        pq, pb = getattr(q, name), getattr(b, name)
        if pq.shape[1:] != pb.shape[1:] or pq.shape[0] != nq or pb.shape[0] != nb:
            return False
        parts = [pq.data, pb.data]
        if pad:
            filler = torch.zeros(pad, *pb.shape[1:], dtype=pb.dtype, device=pb.device)
            if name == "weight_packed":  # symmetric int8 codes are stored as value + 128: zero weight = 0x80808080
                filler.fill_(-2139062144)
            parts.append(filler)
        pq.data = torch.cat(parts, 0)
    nb_total = nb + pad
    q.output_size_per_partition = nq + nb_total
    q.output_partition_sizes = list(q.output_partition_sizes) + list(b.output_partition_sizes) + ([pad] if pad else [])
    c = kq.config
    full_k, full_n = c.full_weight_shape
    cfg = dataclasses.replace(c, partition_weight_shape=(k, nq + nb_total), full_weight_shape=(full_k, full_n + nb_total))
    sq.kernel = type(kq)(cfg, w_q_param_name=kq.w_q_name, w_s_param_name=kq.w_s_name,
                         w_zp_param_name=getattr(kq, "w_zp_name", None))
    fused = _FusedQKVZ(q, nq, nb)
    gdn.in_proj_qkvz = fused
    gdn.in_proj_ba = _BAFromFused(fused, b)
    return True


def install() -> None:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.model_executor.model_loader import base_loader as bl

    orig = bl.process_weights_after_loading
    if getattr(orig, "_qwen4_fuse_ba", False):
        return

    def snap(tag):
        free, total = torch.cuda.mem_get_info()
        print(f"fuse_ba mem {tag}: dev={torch.cuda.current_device()} used={(total - free) / 2**30:.3f} "
              f"reserved={torch.cuda.memory_reserved() / 2**30:.3f} allocated={torch.cuda.memory_allocated() / 2**30:.3f}",
              flush=True)

    def process_weights_after_loading(model, *a, **k):
        snap("before fuse")
        n = 0
        for m in list(model.modules()):
            if isinstance(m, QwenGatedDeltaNetAttention) and _fuse(m):
                n += 1
        if n:
            print(f"fuse_ba: fused in_proj_ba into in_proj_qkvz in {n} GDN layers pid={os.getpid()}", flush=True)
        snap("after fuse")
        # find which module's post-load step grows GPU memory outside torch (rank 0 gained 0.67 GiB, 2026-12-05)
        names = {id(m): n for n, m in model.named_modules()}
        patched = {}

        def nontorch():
            free, total = torch.cuda.mem_get_info()
            return (total - free - torch.cuda.memory_reserved()) / 2**20

        for m in model.modules():
            qm = getattr(m, "quant_method", None)
            cls = type(qm) if qm is not None else None
            if cls is None or cls in patched or not hasattr(cls, "process_weights_after_loading"):
                continue
            original = cls.process_weights_after_loading

            def wrapped(self, layer, *aa, __orig=original, **kk):
                before = nontorch()
                out = __orig(self, layer, *aa, **kk)
                torch.cuda.synchronize()
                grew = nontorch() - before
                if abs(grew) >= 20:
                    print(f"fuse_ba nontorch {grew:+.0f} MiB in {names.get(id(layer), '?')} ({type(self).__name__}) "
                          f"dev={torch.cuda.current_device()}", flush=True)
                return out

            patched[cls] = original
            cls.process_weights_after_loading = wrapped
        try:
            r = orig(model, *a, **k)
        finally:
            for cls, original in patched.items():
                cls.process_weights_after_loading = original
        snap("after process")
        return r

    process_weights_after_loading._qwen4_fuse_ba = True
    bl.process_weights_after_loading = process_weights_after_loading
