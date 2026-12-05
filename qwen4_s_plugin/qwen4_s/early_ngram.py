"""QWEN4_EARLY_NGRAM=1: n-gram(SSD)表の行番号の計算とCPUへの転送を、埋め込みの準備より前に積む(2026-12-05)。

vLLM の Qwen4ExpModelState.prepare_inputs は stage_checkpoint_rows で
  行番号の計算 → CPUへ転送 → ストリーム同期 → 行の読み出し
をする。その直前に SSD 埋め込み(qwen4_s.ssd_embedding)が input_ids.cpu() で一度同期しているので、
1トークンごとに2回待ち合わせていた(2回目は GPU が空のまま 0.23 ms、QWEN4_STEPTIME 実測)。

ここでは prepare_inputs_embeds の前に「行番号の計算とCPUへの非同期転送」だけを積む。埋め込みの同期が
それも待つので、prepare_inputs では同期せずに行を読むだけになる。埋め込みが同期しない場合(全部GPUにある等)に
備え、行を読む前に転送完了のイベントを待つ(既に終わっていれば即座に返る)。
"""
import os

import torch

ENABLED = os.environ.get("QWEN4_EARLY_NGRAM", "0") == "1"
EARLY_BASE = os.environ.get("QWEN4_EARLY_BASE", "1") == "1"


def install() -> None:
    from vllm.models.qwen4_exp.nvidia import model_state as ms

    cls = ms.Qwen4ExpModelState
    if getattr(cls.prepare_inputs, "_qwen4_early", False):
        return
    base_prepare_inputs = ms.MambaHybridModelState.prepare_inputs
    orig_embeds = cls.prepare_inputs_embeds
    orig_prepare = cls.prepare_inputs

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        self._qwen4_early = None
        if self.uses_ngram_embedding and self.disk_offload_modules and input_batch.input_ids.is_cuda:
            num_reqs_padded = input_batch.num_reqs_after_padding
            qsl = self.ple_query_start_loc
            qsl[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
            qsl[num_reqs_padded + 1:].copy_(input_batch.query_start_loc[-1])
            ctx = self._prepare_ngram_context(input_batch, req_states)
            for module, embedding in self.disk_offload_modules:
                ids = module.compute_ngram_ids(input_batch.input_ids, qsl, ctx)
                embedding.copy_ids_to_host(ids)
            done = torch.cuda.Event()
            done.record()
            # the rest of prepare_inputs (Mamba/hybrid state indices) does not read the token values either: build it
            # here too, so after the wait only the n-gram rows are read (QWEN4_EARLY_BASE=0 keeps it after the wait)
            # (not with an EVS pruner: prepare_inputs_embeds may stage mrope position updates that prepare_inputs reads)
            base = (base_prepare_inputs(self, input_batch, req_states)
                    if EARLY_BASE and getattr(self, "mm_pruner", None) is None else None)
            self._qwen4_early = (input_batch, qsl, ctx, done, base)
        return orig_embeds(self, scheduled_encoder_inputs, input_batch, req_states)

    def prepare_inputs(self, input_batch, req_states):
        early = getattr(self, "_qwen4_early", None)
        self._qwen4_early = None
        if early is None or early[0] is not input_batch:
            return orig_prepare(self, input_batch, req_states)
        _, qsl, ctx, done, base = early
        model_inputs = base if base is not None else base_prepare_inputs(self, input_batch, req_states)
        import time as _t

        t0 = _t.perf_counter()
        done.synchronize()
        t1 = _t.perf_counter()
        num_tokens = input_batch.input_ids.shape[0]
        for _, embedding in self.disk_offload_modules:
            embedding.stage_rows(num_tokens)
        t2 = _t.perf_counter()
        try:
            from qwen4_s import steptime

            steptime._add("ngram_done_wait", t1 - t0)
            steptime._add("ngram_stage", t2 - t1)
        except Exception:  # noqa: BLE001
            pass
        model_inputs.update(query_start_loc=qsl, ngram_context=ctx)
        return model_inputs

    prepare_inputs._qwen4_early = True
    cls.prepare_inputs_embeds = prepare_inputs_embeds
    cls.prepare_inputs = prepare_inputs
    print(f"early_ngram: installed pid={os.getpid()}", flush=True)
