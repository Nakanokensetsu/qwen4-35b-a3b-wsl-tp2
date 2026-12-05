#!/usr/bin/env bash
# Download the ready-to-serve hybrid checkpoint (~27 GB): Mirai S trellis experts + halofx INT8 dense + the int4 n-gram
# table as 66-byte records for SSD offload + the token embedding for SSD offload.
set -euo pipefail
cd "$(dirname "$0")"
venv/bin/hf download nakanokensetsu/Qwen4-35B-A3B-hybrid-vllm-tp2 --local-dir models/Qwen4-35B-A3B-hybrid-vllm-tp2
echo "done. next: ./serve.sh"
