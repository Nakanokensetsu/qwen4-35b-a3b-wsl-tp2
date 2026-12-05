#!/usr/bin/env bash
# Install stock vLLM 0.34.0 + the qwen4_s plugin (Mirai S trellis experts, TP=2/EP, our speedups) + qsa_oscar (OSCAR KV
# for the QSA layers) into ./venv. The scheduler and the script-ban logits processor come from bonsai-27b-wsl-tp2.
# Needs: uv (https://docs.astral.sh/uv/), git, an NVIDIA driver that supports CUDA 13.0, ~25 GB free disk.
set -euo pipefail
cd "$(dirname "$0")"

# 1. Python venv with vLLM 0.34.0, torch 2.14.0 (CUDA 13.0) and every other package pinned to the versions I run
[ -d venv ] || uv venv --python 3.12 venv
uv pip install --python venv/bin/python --torch-backend=cu130 -r requirements-lock.txt

# 2. CUDA 13.0 compiler for the plugins' JIT kernels (pip wheels, no system CUDA install needed)
[ -d cuda130 ] || uv pip install --python venv/bin/python --link-mode=copy --target cuda130 \
  "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-runtime==13.0.96" "nvidia-cuda-cccl==13.0.85" \
  "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88"
NV=$(venv/bin/python -c "import nvidia,os;print(os.path.join(list(nvidia.__path__)[0],'cu13','include'))")
cp -rn "$NV"/. cuda130/nvidia/cu13/include/ 2>/dev/null || true
ln -sf libcudart.so.13 cuda130/nvidia/cu13/lib/libcudart.so
ln -sfn lib cuda130/nvidia/cu13/lib64
for d in /usr/lib/wsl/lib /usr/lib/x86_64-linux-gnu; do
  [ -e "$d/libcuda.so" ] && { ln -sf "$d/libcuda.so" cuda130/nvidia/cu13/lib/libcuda.so; break; }
done

# 3. The two vLLM plugins in this repository (vLLM itself stays stock)
uv pip install --python venv/bin/python -e ./qwen4_s_plugin -e ./qsa_oscar_plugin

# 4. Scheduler (shortest-first prefill with a per-step cap) and script-ban logits processor, used from source
[ -d bonsai-27b-wsl-tp2 ] || git clone --depth 1 https://github.com/Nakanokensetsu/bonsai-27b-wsl-tp2.git

venv/bin/python -c "import vllm, qwen4_s, qsa_oscar; print('vllm', vllm.__version__, '/ plugins ok')"
echo "done. next: ./prepare_model.sh"
