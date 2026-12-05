#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (hybrid) on 2x 12 GB GPUs: TP=2 + expert parallel, vLLM 0.34.0 + plugins.
# Every speedup is an environment variable (defaults = what I run).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
MODEL_DIR=${MODEL_DIR:-$ROOT/models/Qwen4-35B-A3B-hybrid-vllm-tp2}
C=$ROOT/cuda130/nvidia/cu13
export CUDA_HOME=$C PATH=$C/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0}
export TORCH_EXTENSIONS_DIR=$ROOT/torch_ext MAX_JOBS=${MAX_JOBS:-1} VLLM_CACHE_ROOT=$ROOT/vllm_cache TORCH_CPP_LOG_LEVEL=ERROR
export QWEN4_SSD_EMBED_DIR=${QWEN4_SSD_EMBED_DIR-$MODEL_DIR/embed_ssd}   # token embedding on SSD, frequent rows on GPU
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0}
export QSA_OSCAR_WINDOW=${QSA_OSCAR_WINDOW:-1}           # recent tokens of the QSA KV kept in int8
export QWEN4_AR_INT8=${QWEN4_AR_INT8:-1}                 # prefill all-reduce (>= 192 rows) exchanged as int8
export QWEN4_SHM_AR=${QWEN4_SHM_AR:-1}                   # small all-reduces (<= 32 KiB) through host shared memory
export QWEN4_EARLY_NGRAM=${QWEN4_EARLY_NGRAM:-1}         # one host sync per decode step instead of two
export QWEN4_FUSE_BA=${QWEN4_FUSE_BA:-1}                 # GDN in_proj_ba fused into in_proj_qkvz (one Marlin call)
export QWEN4_STEPTIME=${QWEN4_STEPTIME:-0} QWEN4_STALLLOG=${QWEN4_STALLLOG:-0}   # diagnostics (step parts / slow steps)
# With QWEN4_FUSE_BA=1, rank 0's free-memory reading during the lm_head setup is ~0.7 GiB low under WSL2 (the device
# usage itself does not change), so vLLM's automatic KV sizing can come out at zero. Pin the KV size instead (bytes per
# GPU; 0.86 GiB = 311,918 tokens here). Empty = automatic.
KVBYTES=${KVBYTES-923000000}
EXTRA=(--no-enable-extensible-kv-cache
       --cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 64 96 128 192 256 384 512)
[[ -n $KVBYTES ]] && EXTRA+=(--kv-cache-memory-bytes "$KVBYTES")
B=$ROOT/bonsai-27b-wsl-tp2
if [[ ${SCHED:-1} == 1 && -d $B/bonsai_ext/src ]]; then   # shortest-first prefill, per-step cap while others decode
  export PYTHONPATH=$B/script_ban:$B/bonsai_ext/src${PYTHONPATH:+:$PYTHONPATH}
  export VLLM_STEP_PREFILL_CAP=${VLLM_STEP_PREFILL_CAP:-512} VLLM_PREFILL_EVERY=${VLLM_PREFILL_EVERY:-0} \
         VLLM_STEP_CAP_INCL_DECODE=${VLLM_STEP_CAP_INCL_DECODE:-1}
  EXTRA+=(--scheduling-policy priority --scheduler-cls bonsai_ext.scheduler.BonsaiScheduler
          --logits-processors script_ban:ScriptBanProcessor)
fi
MM=(--language-model-only)
if [[ ${VISION:-1} == 1 ]]; then   # image input; the vision tower lives in pinned CPU memory
  export VLLM_VISION_CPU_OFFLOAD_GB=${VLLM_VISION_CPU_OFFLOAD_GB:-1}
  MM=(--limit-mm-per-prompt '{"image":4,"video":0}'
      --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}')
fi
exec venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name "${SERVED_NAME:-qwen4}" \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  "${MM[@]}" "${EXTRA[@]}" \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --engram-config '{"disk_offload": true}' \
  --kv-cache-dtype "${KV:-turboquant_k3v2_oscar}" \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-num-batched-tokens "${BATCH:-2048}" \
  --max-model-len "${LEN:-131072}" \
  --gpu-memory-utilization "${MEM:-0.72}" \
  --max-num-seqs "${SEQS:-24}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
