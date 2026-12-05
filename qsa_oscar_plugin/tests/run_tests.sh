#!/bin/bash
# CPU (Triton interpreter) by default: no GPU is touched (CUDA_VISIBLE_DEVICES="").
# TEST_DEVICE=cuda runs test_store/test_attention compiled on GPU 0 -- ONLY when
# production is stopped / the GPU is free.
set -e
cd "$(dirname "$0")"
PY=${PY:-$(dirname "$0")/../../venv/bin/python}
export TEST_THREADS=${TEST_THREADS:-4}
filter() { grep -v -E "^W1204|deprecated|RuntimeWarning|output = op\(" || true; }
$PY test_store.py 2>&1 | filter
$PY test_attention.py 2>&1 | filter
if [ "${TEST_DEVICE:-cpu}" = cpu ]; then $PY test_integration.py 2>&1 | filter; fi
