"""QWEN4_STALLLOG=1: まれな全体停止(8本同時で0.68秒、2026-12-05)の正体を捕まえる。
- 全プロセス: Python の GC が STALL_GC_MS(既定30)ms 以上かかったら世代と時間をログ
- ワーカー: execute_model が STALL_STEP_MS(既定150)ms 以上かかったら、そのステップのトークン数・リクエスト数と時刻をログ
"""
import gc
import logging
import os
import time

log = logging.getLogger("vllm.qwen4_s.stall")
GC_MS = float(os.environ.get("QWEN4_STALL_GC_MS", "30"))
STEP_MS = float(os.environ.get("QWEN4_STALL_STEP_MS", "150"))
_gc_t0 = [0.0]


def _gc_cb(phase, info):
    if phase == "start":
        _gc_t0[0] = time.perf_counter()
    elif _gc_t0[0]:
        ms = (time.perf_counter() - _gc_t0[0]) * 1000
        if ms >= GC_MS:
            log.warning("QWEN4_STALL gc gen%d %.0f ms collected=%d pid=%d", info.get("generation", -1), ms,
                        info.get("collected", 0), os.getpid())


def install() -> None:
    if _gc_cb not in gc.callbacks:
        gc.callbacks.append(_gc_cb)
    try:
        from vllm.v1.worker.gpu import model_runner as mr
    except Exception:  # noqa: BLE001
        return
    orig = mr.GPUModelRunner.execute_model
    if getattr(orig, "_qwen4_stall", False):
        return

    def execute_model(self, scheduler_output, *a, **k):
        try:
            from qwen4_s import steptime

            steptime.LAST.clear()
            last = steptime.LAST
        except Exception:  # noqa: BLE001
            last = {}
        t0 = time.perf_counter()
        r = orig(self, scheduler_output, *a, **k)
        ms = (time.perf_counter() - t0) * 1000
        if ms >= STEP_MS:
            try:
                n_tok = scheduler_output.total_num_scheduled_tokens
                n_req = len(scheduler_output.num_scheduled_tokens)
                new = len(scheduler_output.scheduled_new_reqs)
            except Exception:  # noqa: BLE001
                n_tok = n_req = new = -1
            parts = " ".join(f"{k}={v * 1000:.0f}" for k, v in last.items() if k != "embed_miss_rows")
            log.warning("QWEN4_STALL step %.0f ms tokens=%d reqs=%d new=%d | %s miss=%d", ms, n_tok, n_req, new, parts,
                        int(last.get("embed_miss_rows", 0)))
        return r

    execute_model._qwen4_stall = True
    mr.GPUModelRunner.execute_model = execute_model
