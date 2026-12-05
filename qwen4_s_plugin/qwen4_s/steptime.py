"""QWEN4_STEPTIME=1: 生成1ステップの準備の内訳を、プロファイラなしで測ってログに出す(2026-12-05)。

測るもの(ワーカーのCPU側の実時間、200ステップごとの平均):
- step: execute_model 全体
- embed_wait: SSD埋め込みの input_ids.cpu()(=前のステップのGPU計算が終わるのを待つ時間)
- embed_rest: その後の不足行の読み出しと転送
- ngram_sync: n-gram表の行番号をCPUへ写すための同期待ち
- ngram_stage: n-gram表の行の読み出し(SSD/ページキャッシュ)
- after_sync: 最後の同期が終わってから、モデルの実行(CUDA graph の起動)を呼ぶまで
"""
import collections
import logging
import os
import time

log = logging.getLogger("vllm.qwen4_s.steptime")
ENABLED = os.environ.get("QWEN4_STEPTIME", "0") == "1"
_acc = collections.defaultdict(float)
_n = collections.Counter()
_last_sync = [0.0]
LAST = {}  # this step's parts (seconds), read by qwen4_s.stalllog for slow steps


def _add(key, dt):
    _acc[key] += dt
    _n[key] += 1
    LAST[key] = LAST.get(key, 0.0) + dt


def install() -> None:
    import torch
    from vllm.models.qwen4_exp.nvidia import model_state as ms
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as ne
    from vllm.v1.worker.gpu import model_runner as mr

    from qwen4_s import ssd_embedding

    def embed_forward(self, input_ids):
        out = self._gpu_rows(input_ids)
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return out
        t0 = time.perf_counter()
        ids = input_ids.cpu().numpy()
        t1 = time.perf_counter()
        import numpy as np

        miss = np.nonzero(self.slot_cpu[ids] < 0)[0]
        if len(miss):
            rows = torch.from_numpy(np.ascontiguousarray(self.table[ids[miss]]))
            out[torch.from_numpy(miss).to(out.device)] = rows.view(torch.bfloat16).to(out.device)
        t2 = time.perf_counter()
        _add("embed_wait", t1 - t0)
        _add("embed_rest", t2 - t1)
        _add("embed_miss_rows", len(miss))
        _last_sync[0] = t2
        return out

    ssd_embedding.SSDEmbedding.forward = embed_forward

    orig_stage = ne.stage_checkpoint_rows

    def stage(modules, input_ids, query_start_loc, ngram_context):
        num_tokens = input_ids.shape[0]
        t0 = time.perf_counter()
        for module, embedding in modules:
            ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            embedding.copy_ids_to_host(ids)
        if input_ids.device.type != "cpu":
            with ne.gpu_sync_allowed():
                torch.accelerator.current_stream().synchronize()
        t1 = time.perf_counter()
        for _, embedding in modules:
            embedding.stage_rows(num_tokens)
        t2 = time.perf_counter()
        _add("ngram_sync", t1 - t0)
        _add("ngram_stage", t2 - t1)
        _last_sync[0] = t2

    ne.stage_checkpoint_rows = stage
    ms.stage_checkpoint_rows = stage

    orig_exec = mr.GPUModelRunner.execute_model
    orig_run = None
    cm = None
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as cu

        cm = cu
    except Exception:  # noqa: BLE001
        pass

    def execute_model(self, *a, **k):
        t0 = time.perf_counter()
        _last_sync[0] = 0.0
        r = orig_exec(self, *a, **k)
        _add("step", time.perf_counter() - t0)
        if _n["step"] % 200 == 0:
            parts = " ".join(f"{key}={_acc[key] / max(1, _n[key]) * (1e3 if key != 'embed_miss_rows' else 1):.3f}"
                             for key in ("step", "embed_wait", "embed_rest", "ngram_sync", "ngram_stage", "after_sync",
                                         "embed_miss_rows"))
            log.warning("QWEN4_STEPTIME (ms, mean of %d) %s", _n["step"], parts)
            _acc.clear()
            _n.clear()
        return r

    mr.GPUModelRunner.execute_model = execute_model

    if cm is not None and hasattr(cm, "CudaGraphManager"):
        pass
    # time from the last sync to the graph replay
    import torch.cuda.graphs as tg

    orig_replay = tg.CUDAGraph.replay

    def replay(self):
        if _last_sync[0]:
            _add("after_sync", time.perf_counter() - _last_sync[0])
            _last_sync[0] = 0.0
        return orig_replay(self)

    tg.CUDAGraph.replay = replay
    log.warning("QWEN4_STEPTIME installed pid=%d", os.getpid())
