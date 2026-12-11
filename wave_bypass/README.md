# `wave_bypass`: Sub-Quadratic Wave-Attention & O(1) KV-Vessel Engine

`wave_bypass` is a standalone, hardware-hardened JAX/XLA acceleration subpackage integrated within the **Egregore** monorepo. It replaces legacy O(N²) Softmax attention and O(N) KV-cache bottlenecks with O(N) Taylor-Fourier wave contraction and constant O(1) incremental KV-vessels, while providing a zero-copy DLPack docking rail for **Egregore v5.4** homeostatic residual control.

---

## 1. Module Architecture

| Module | Role & Responsibility |
| :--- | :--- |
| `local_rectifier.py` | On-chip register normalization kernel (`FP32` `rsqrt` & Gemma `1.0 + gamma` offset protection) with 3rd-order skewness damping. |
| `torus_rope.py` | Closed torus manifold Rotary Position Embedding (`FP32` phase confinement via `jax.lax.rem`) supporting HuggingFace `half_split` and dynamic `rope_base`. |
| `taylor_glu.py` | Transcendental-free SwiGLU activation using Horner's Method inline FMA fusion within a bounded `[-2.5, 2.5]` Taylor domain. |
| `spmd_lanes.py` | Rank-aware SPMD sharding fences (`3D`/`4D`) and automatic local/cluster hardware mesh bootstrapper. |
| `wave_decoder.py` | Single-rail Taylor-Fourier wave contraction decoder with `FP32` orthogonal basis synthesis. |
| `multi_head_wave_attention.py` | MHA & GQA (`num_kv_heads`) wave attention orchestrator combining **chunked causal wave scanning** (`_chunked_causal_wave_scan`) for prefill/training with O(1) incremental `context_vessel` updates and autoregressive `position_offset`. |
| `wave_hijacker.py` | Zero-copy PyTorch \(\leftrightarrow\) JAX `DLPack` runtime hijacker (`LlamaAttention` / `GemmaAttention` / `Gemma2Attention`) with `seen_tokens` tracking and inline `Egregore v5.4` docking. |

---

## 2. Production Hardening Over Standalone PoC
Compared to standalone experimental prototypes, this integrated package enforces strict numerical and memory invariants:
* **True `bfloat16` Zero-Copy FFI:** Replaced legacy `__cuda_array_interface__` (`float32`-only) capsules with bidirectional `DLPack` transfers (`jax.dlpack.from_dlpack` / `torch.from_dlpack`) supporting native `bfloat16`, boolean masks, and safe CPU fallback.
* **Mixed-Precision Phase Integrity:** Forced `FP32` evaluation for sequence indices (`seq_len >= 256`), Fourier grid axes, `rsqrt` energy normalization, and Gemma's `1.0 + gamma` scaling offsets.
* **HuggingFace Backbone Parity (GQA & Autoregressive RoPE):** Supports native `half_split` complex rotation, automatic `rope_theta` extraction (`10000.0` / `500000.0`), Grouped-Query Attention (`num_kv_heads`) broadcasting, and incremental `seen_tokens` position offsets during token-by-token generation.
* **Chunked Causal Wave Scanning (Zero Future-Token Leakage):** Replaced global sequence contraction during prefill and training with a hybrid block-causal scan (`_chunked_causal_wave_scan`, `chunk_size=64`) combining `FP32`-accumulated inter-chunk state recurrence and lower-triangular intra-chunk GEMM—eliminating future-token leakage (`0.000000` cross-chunk drift) while retaining a zero-overhead `T=1` fast-path for autoregressive decoding.
* **Bounded Polynomial Stability:** Restricted `HomeostaticTaylorGluCore` inputs to `[-2.5, 2.5]` with output clamping to prevent cubic skewness inversion spikes under massive outliers.
* **Inline Egregore Docking:** Executes `apply_gemma_residual_bridge` directly inside the XLA execution graph prior to returning tensors to PyTorch, avoiding redundant host-device roundtrips.

---



## 3. Quick Integration Example

```python
from wave_bypass import patch_llama_model_with_wave_attention, initialize_wave_serving_engine
import CR_egregore_jax_test_v5_4_ventilation as egregore

# Hot-swap legacy Softmax attention layers with Wave-Attention + Egregore v5.4 bridge
model = patch_llama_model_with_wave_attention(
    model,
    mesh_shape=64,
    alpha=0.01,
    egregore_bridge_fn=egregore.apply_gemma_residual_bridge,
    egregore_context=egregore_ctx,
)
```

---

### wave_bypass/test_wave_bypass_modules.py
```text
====================================================================================
[UNIT TEST] wave_bypass Hardened Modules Verification (bfloat16 & JIT)
====================================================================================
[PASS] 1. LocalHomeostaticRectifier | Shape: (2, 16, 1024, 128) | Max Abs: 0.9453
[PASS] 2. TorusTopologyRotaryEmbedding | Pos(512 vs 513) Diff: 1.102945
[PASS] 3. HomeostaticTaylorGluCore | Spike Clamped Max: 0.0001 (Limit: 10.0)
[PASS] 4. UpgradedSoftmaxBypassingDecoder | Output Shape: (2, 128, 2048)
[PASS] 5. MultiHeadWaveAttention | O(1) Vessel Shape: (2, 16, 64, 128)
------------------------------------------------------------------------------------
[SUCCESS] All wave_bypass unit modules verified cleanly!
```
---

### wave_bypass/test_gqa_autoregressive_rope.py
```text
======================================================================================
[VERIFY] GQA (16Q : 4KV) & Autoregressive RoPE position_offset Check
======================================================================================
[PASS] 1. JAX GQA (16Q:4KV) & Offset Phase Shift | Diff(pos=10 vs pos=0): 0.041284
[HIJACK SUCCESS] Hot-swapped 1 legacy attention layers with Wave-Attention + Egregore docking rails.
[PASS] 2. Hijacker GQA & seen_tokens Tracking | Tokens: 12 -> 15 | Vessel: (2, 16, 64, 128)
[PASS] 3. Chunked Causal Ordering (T=70) | Max Future Leakage: 0.000000
--------------------------------------------------------------------------------------
[SUCCESS] GQA, Autoregressive RoPE Offset & Causal Scan Verified Cleanly!
```
