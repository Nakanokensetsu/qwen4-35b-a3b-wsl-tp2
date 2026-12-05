# OSCAR KV cache for Qwen4Exp QSA layers (vLLM 0.34) — design note

Date: 2026-12-04. Target: `vllm/models/qwen4_exp/nvidia/qsa.py` (+ `ops/qsa.py`) in
`./venv` (vLLM 0.34.0, torch 2.14+cu130, Triton 3.8). Reference format:
production OSCAR `oscar_kv.py` (copied verbatim to `qsa_oscar/oscar_kv.py`,
sha256 712885b8…, identical to `bonsai_ext/src/bonsai_ext/vendor/oscar_kv.py`).
Line numbers below refer to the venv files.

## 1. How QSA allocates and indexes its main KV cache

* **Spec**: `Qwen4ExpQSAAttention.get_kv_cache_spec` (qsa.py:492) returns a plain
  `FullAttentionSpec(block_size=cache_config.block_size, num_kv_heads=Hk/TP,
  head_size=head_size_v=256, dtype=bf16|uint8, kv_quant_mode=…)`. No custom
  `get_kv_cache_shape`: vLLM 0.34 derives the per-layer view generically.
* **Page size** (`AttentionSpec.page_size_bytes`, kv_cache_interface.py ~600):
  `num_heads * block_size * state_content_size_bytes`, where
  `state_content_size_bytes = state_content_bytes` if set, else
  `(head_size + head_size_v) * dtype_size` (bf16: 1024 B, fp8: 512 B per token-head).
* **View**: `create_kv_cache_views` gives each layer a `[B, H, N, C]` view
  (`compute_layer_kv_cache_shape_bytes`, kv_cache_interface.py:364): B = blocks,
  H = KV heads, N = tokens per block, C = state bytes (in units of `spec.dtype`).
  Qwen4 is hybrid (GDN + QSA + indexer caches) and the indexer backend asks for a
  block-outermost layout (BLNHC/BLHNC, common/qsa_indexer.py:762), so all layers'
  pages of one block are packed together (`_get_packed_kv_cache_groups`,
  kv_cache_planning.py:958). The QSA view is therefore strided: block stride =
  packed block size, position stride = H*C (or C), head stride = C (or N*C).
* **Indexing**: QSA impl does `kv_cache.transpose(1, 2).split(head_size, -1)` →
  `key_cache/value_cache [B, N, H, D]`. Writes: `reshape_and_cache_flash` with
  `slot = block * N + offset` (qsa.py:197-216). Reads: the Triton split-K kernel
  `_qsa_sparse_paged_gqa_splitk_kernel` (ops/qsa.py:74) gets, per query row, a
  **packed selection buffer** `[rows, TOPK + 1]` of request-local logical token
  positions chosen by the indexer (trailing column = valid count, used only as the
  tile-loop bound, ops/qsa.py:125/148; entries past it are -1), maps each through
  the block table (`physical_page = block_table[req, pos // N]`), loads the K/V row,
  does online softmax (exp2 domain, `-1e20` masking), rounds the attention output
  to BF16, multiplies by `sigmoid(output_gate)` in fp32, and for split-K merges
  partials with `_qsa_merge_splitk_kernel` (ops/qsa.py:276).
* There is **no causal mask** in the kernel: the indexer only selects positions
  ≤ the query's own position. The selection may include the current token, which
  is why K/V are written before attention (`_run_qsa`, qsa.py:567).

## 2. OSCAR slot layout mapped onto it

* Per (token, KV head) one OSCAR record of `slot` bytes, unchanged from production:
  `[K record | V record]`, each = low 2-bit plane (W = D/4 bytes) [+ high plane]
  + fp16 scale + fp16 min, in the Hadamard-rotated basis. Head_dim 256:
  K3 = 64 + 32 + 4 = 100 B, V2 = 64 + 4 = 68 B, **slot = 168 B**
  (K3V3 200, K2V2 136, K4V3 232).
* Spec: same `FullAttentionSpec` but `dtype=torch.uint8`,
  `state_content_bytes=fmt.slot` (the same mechanism the newer Qwen4 image uses for
  its nvfp4 QSA cache, `vllm-qwen4-image/.../qsa.py:976-990`). The view becomes
  `[B, Hk, N, 168]` uint8 — exactly one OSCAR record per (block, head, position).
  Kernels take the three strides from the view (any layout); the record only has to
  be contiguous (stride(3) == 1).
* Alignment: fp16 scale/min sit at even offsets; the production window checksum read
  the scale/min word as one int32 (needs 4-byte alignment). A packed page is not
  guaranteed to start 4-aligned, so the new read kernel reads it as two int16
  (`_staged2`). Store-side int32 writes go to the separate staging tensors only.
* Platform block-size alignment for hybrids (`_align_hybrid_block_size`,
  platforms/interface.py:998) sizes a `turboquant_*` attention page through
  `TurboQuantAttentionBackend.customize_spec`. bonsai_ext's vendored backend already
  returns the OSCAR slot (168); for stock vLLM `install()` patches that classmethod so
  it does too (stock would assume 4bit_nc = 262 B and mis-pad the mamba page).
* `--kv-cache-dtype turboquant_k3v2_oscar` must be registered
  (`register_kv_cache_dtype`): `install()` registers it the same way bonsai_ext does
  (uint8 storage, generic mode TURBOQUANT_4BIT_NC) unless already registered.
  Side effects of the `turboquant_` prefix in stock 0.34: boundary skip layers
  (arg_utils.py:2371, returns [] for hybrids) and flash_attn_version forced to 2
  (arg_utils.py:2801; irrelevant to QSA/GDN, may affect a vision tower).

## 3. Write path

* `Qwen4ExpQSAAttention.__init__` rejects non-BF16/FP8 dtypes (qsa.py:304, 412) and
  the impl does too (qsa.py:187). The patch builds the layer with the cache dtype
  temporarily set to `auto`, then sets `kv_cache_dtype`, `kv_cache_torch_dtype=uint8`,
  swaps in `OscarQSAImpl`, and **forces `use_fused_qsa_prepare = False`**
  (qsa.py:440): the fused prepare kernel writes BF16/FP8 K/V straight into the main
  cache from inside the indexer (qsa_indexer.py:276-310). With it off, the layer uses
  the existing unfused path: `_project_qkv_gate` (norm/RoPE/gate) and the indexer's
  "unfused reference path", then `impl.do_kv_cache_update`.
* `OscarQSAImpl.do_kv_cache_update` → `qsa_oscar_store`: grid (tokens, Hk), one warp
  per token-head, reusing `oscar_kv._quant_vec` unchanged (rotate, |x| quantile
  clip, asymmetric 2/3-bit codes, norm-corrected fp16 scale/min). Adds an upper slot
  bound; slots < 0 are skipped (padding). Optional staging write (see §6).

## 4. Read path (sparse attention)

`qsa_oscar_sparse_attention` has the QSA contract (same arguments, same packed
selection buffer, same block-table mapping and masking, same BF16-round-then-gate
epilogue, same split-K partial format) and differs only in what a tile loads:

* `K`: codes + scale/min of the selected rows; `score = sc·(q_rot·code) + mn·Σq_rot`
  as four W-wide fp16 tensor-core dots (codes 0..7 are exact in fp16) — no dequant.
* `V`: `Σ p·v = (p·sc)·code + Σ(p·mn)`, again four W-wide dots plus a row term.
* Grid (rows, Hk, splits), BLOCK_M = max(16, next_pow2(GQA group)), BLOCK_N = 32,
  splits ≈ 96 programs / (rows·Hk) capped at 32 and at the tile count. Runtime
  `num_splits` (not constexpr) so batch-size changes do not trigger recompiles; the
  variants are {BLOCK_N} × {direct, split} × {window on/off}.
* Split > 1 reuses QSA's own `_qsa_merge_splitk_kernel` unchanged.

## 5. Hadamard rotation

H is the orthonormal Sylvester Hadamard (H = Hᵀ = H⁻¹). Stored K/V are `kH`, `vH`.
`(qH)·(kH) = q·k`, and `Σ p (vH) = (Σ p v) H`. So each program rotates its Q tile
in-kernel (`oscar_kv._fwht` on the (BLOCK_M, 256) fp32 tile, then fp16), and rotates
its normalised output back with the same `_fwht` before the epilogue / partial store.
No workspace, no extra launch; the split partials are already in the unrotated basis,
which is what lets the stock merge kernel be reused.

## 6. Recent-window int8 staging

Implemented, **off by default** (`QSA_OSCAR_WINDOW=1` to enable). Same semantics as
production: `OscarWindow` maps each physical page that holds one of the last `recent`
tokens (1024 for K3V2) of a request to a staging row; the store also writes an int8
copy (per token-head absmax) + checksum there; a read uses the staged copy only if the
page still owns the row and the checksum matches the K record, else the codes. In the
sparse kernel a tile is checked per token; tiles with no staged token take the
codes-only fast path, others dequantize both sources to fp16 (as production's window
tiles do).

Integration: `OscarQSAMetadataBuilder` (subclass of the QSA builder, installed via
`Qwen4ExpQSABackend.get_builder_cls`) registers one `WindowHolder` per KV-cache group
and calls `win.update(block_table, seq_lens)` in `build()` (GPU-only, no host sync).
The window and per-layer staging tensors are created eagerly in `bind_kv_cache` or in
the builder's `__init__` (whichever runs second), i.e. outside CUDA-graph capture.

What is lost with it off (v1 default): the last 1024 tokens are read at 3/2-bit like
every other token. Production chose `recent=1024` for K3V2 precisely because K3V2
without the window lost accuracy, so expect a quality gap until the window is enabled.
Caveats with it on: (a) the staging memory is allocated after the KV-cache sizing
(QSA's profiling branch, qsa.py:519, never touches the main cache), so it is not in the
profiler's budget; it is capped to `QSA_OSCAR_WINDOW_FRAC` (default 5%) of the free
memory at creation and always ≥ one window; (b) Qwen4's hybrid block size is large
(mamba page alignment), so a "page" may be hundreds of tokens and staging is
page-granular; (c) `sink` = 0 (production presets also have 0).

## 7. Interactions

* **Indexer**: untouched (own FP8/BF16 caches, never reads the main cache).
* **Prefix caching**: records are a pure function of the token's K/V, so shared /
  cached blocks stay valid. Staging is keyed by physical page + checksum, so block
  reuse can never surface a stale int8 copy.
* **CUDA graphs**: `_run_qsa` is `eager_break_during_capture`, but in FULL mode the
  decorator runs it inside the graph (breakable_cudagraph.py:116). The new kernels
  have no host syncs; the split count is a function of the (fixed) row count; partial
  buffers come from the graph pool exactly as in the stock kernel; window/staging are
  created before capture and only updated by the (eager) metadata builder.
* **Spec decode / MTP**: MTP layers use the same `Qwen4ExpQSAAttention` class, so they
  get OSCAR too. Draft rows are written and later overwritten like BF16; `skip_topk`
  reuse of step-0 selections is format-independent.
* **Prefill quality note**: QSA attends every token (also within the current prefill
  chunk) from the cache, so prefill queries see quantized K/V. Production TurboQuant on
  Bonsai attends in-chunk keys at full precision; QSA cannot without a second read path.
* **Warmup**: the stock QSA warmup would compile the BF16 kernel against the uint8
  cache (head_dim = 84); `install()` redirects it to `qsa_oscar/warmup.py`, which
  compiles the OSCAR store + both attention variants with empty selections.
* **Not supported**: DCP/PCP (same as stock QSA), KV connectors (QSA backend says
  no), `--kv-cache-dtype-skip-layers` per-layer mixing is honoured (skipped layers stay
  BF16) but untested.

## 8. KV bytes per token per rank (Qwen4-35B-A3B, TP=2 → 1 KV head/rank, 10 QSA layers)

| main QSA cache | per layer | 10 layers | + indexer compressed cache (bf16, 128 d / 4 tok, replicated) |
|---|---|---|---|
| BF16 | 1024 B | 10,240 B | 10,880 B |
| FP8 e4m3 | 512 B | 5,120 B | 5,760 B |
| OSCAR K3V2 | 168 B | 1,680 B | 2,320 B |

Main cache: 6.1× smaller than BF16, 3.05× smaller than FP8; with the (unchanged)
indexer cache 4.7× / 2.5×. MTP adds one more QSA layer (+168 B vs +1024 B). GDN state
and the indexer raw-key ring are per request, not per token. With the window on, add
staging ≈ rows × 10 layers × page × 524 B (bounded as in §6).

## 9. Files

* `qsa_oscar/__init__.py` — `install()` / `register()`: dtype registration,
  TurboQuant `customize_spec` fallback, QSA class patches, warmup redirect.
* `qsa_oscar/backend.py` — `OscarQSAImpl`, `OscarQSAMetadataBuilder`, spec helper.
* `qsa_oscar/ops.py` — `qsa_oscar_store`, `qsa_oscar_sparse_attention` (Triton).
* `qsa_oscar/oscar_kv.py` — verbatim production copy (format, quantizer, window).
* `qsa_oscar/warmup.py` — kernel warmup.
* `tests/` — CPU (TRITON_INTERPRET=1) tests; `run_tests.sh`.

## 10. Tests (CPU, `tests/run_tests.sh`, ~2.5 min, ~1.3 GB RSS, no GPU touched)

* `test_store.py` (a): store kernel vs the torch format reference (`tests/ref.py`)
  for K3V2/K2V2/K4V3, 2 KV heads, padded block stride, -1 slots.
* `test_attention.py` (c) original BF16 QSA kernel vs the torch reference;
  (b) OSCAR kernel vs dequantize-selected-rows + fp64 softmax reference, direct and
  split-K; (b') same with window staging.
* `test_integration.py`: `install()`, dtype registration, spec/page size, platform
  `customize_spec` hook, `OscarQSAImpl.do_kv_cache_update/forward`, builder window.
* The Triton 3.8 interpreter needs three harness-only fixes (applied at runtime in
  `tests/common.py`, venv untouched): no libdevice (`div_rn` → IEEE `/`, `rint` →
  round-half-even), bf16 `tl.dot` multiplies raw uint16 bits, and
  `bool & reduced-compare` fails in `np.bitwise_and`.

## 11. Trying it on a GPU (not done here; needs free GPUs)

1. Kernel tests compiled for real (GPU 0 only, small tensors):
   `cd qsa_oscar_plugin/tests && TEST_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 ./run_tests.sh`
   (runs store + attention; watch `free -g` while Triton compiles).
2. Make the plugin load in every vLLM process, either
   `venv/bin/python -m pip install --no-deps -e qsa_oscar_plugin`
   (entry point `vllm.general_plugins: qsa_oscar = qsa_oscar:register`), or call
   `qsa_oscar.install()` from an existing plugin's `register()` (after
   `bonsai_ext.register()` if bonsai_ext is loaded too).
3. First boot eager, small: `QSA_OSCAR_WINDOW=0 vllm serve <qwen4_exp model dir> -tp 2
   --kv-cache-dtype turboquant_k3v2_oscar --enforce-eager --max-model-len 32768
   --max-num-seqs 4`. Check the log for `qsa_oscar: installed`, the hybrid block size
   line, and `GPU KV cache size: … tokens` (compare with the same command and
   `--kv-cache-dtype fp8`).
4. Correctness: greedy outputs on short prompts vs the fp8 run; a long-context
   retrieval prompt (≥ 8k tokens, so the indexer selects a sparse subset).
5. Drop `--enforce-eager` (CUDA graphs), then add MTP, then `QSA_OSCAR_WINDOW=1`
   (compare quality and KV token count again).
