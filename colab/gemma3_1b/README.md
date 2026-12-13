# Google Colab Execution Guide (Gemma-3-1B on 15 GB T4 GPU)

This directory contains self-contained, sequential code blocks (`01_` through `18_`) designed for step-by-step execution inside a **Google Colab T4 GPU (15 GB VRAM)** notebook.

## How to Run
1. Open a new Google Colab notebook and select **Runtime > Change runtime type > T4 GPU**.
2. Create separate code cells and **copy-paste the contents of each file in numerical order (`01` → `16`)** and run them sequentially.
3. For the final full-model benchmarks (`17` and `18`), **restart the Colab runtime** before running each script so VRAM and `XLA_PYTHON_CLIENT_MEM_FRACTION` are cleanly initialized.

---

## Step-by-Step File Overview

### Phase 1: Memory & Core Topology Engine
* **`01_gpu_memory_guard.py`**: Sets `XLA_PYTHON_CLIENT_MEM_FRACTION` and PyTorch `expandable_segments` before importing frameworks to prevent OOM on 15 GB T4.
* **`02_topo_core_v5_4.py`**: Loads the stateless JAX/XLA topo-geometric core engine (`v5.4`) with 3-RMS outlier clipping and unit-norm (`L2 = 1.0`) conservation.
* **`03_experience_replay_gate.py`**: Initializes the inference-time epistemic surprise & lock-in filter (`SAVE` vs `DROP`).
* **`04_sleep_replay_buffer.py`**: Sets up the lossless `bfloat16 <-> uint16` asynchronous disk buffer.
* **`05_sleep_consolidation_orchestrator.py`**: Connects daytime inference gating with offline sleep-time orthogonal ventilation.

### Phase 2: Wave-Bypass Attention & FFI Hijacker
* **`06_bypass_local_rectifier.py`**: On-chip SRAM `rsqrt` homeostatic rectifier.
* **`07_bypass_taylor_glu.py`**: Horner's method polynomial GLU core.
* **`08_bypass_spmd_lanes.py`**: Hardware SPMD device mesh sharding rules.
* **`09_bypass_torus_rope.py`**: Closed torus manifold Rotary Position Embedding (`FP32` phase confinement).
* **`10_bypass_wave_decoder.py`**: Single-rail Taylor-Fourier wave contraction decoder (`O(1)` KV-vessel).
* **`11_bypass_multi_head_wave_attention.py`**: Multi-head GQA wave attention with chunked causal scan (`0.000000` future leakage).
* **`12_bypass_wave_hijacker.py`**: Zero-copy DLPack FFI runtime hot-swapper and `jax.vjp` autograd bridge.

### Phase 3: Unit & Integration Sanity Checks
* **`13_test_gqa_autoregressive_rope.py`**: Verifies GQA broadcasting, `seen_tokens` offset tracking, and causal masking.
* **`14_test_wave_bypass_modules.py`**: Validates all sub-kernels in `wave_bypass`.
* **`15_test_unified_wave_egregore.py`**: Verifies end-to-end docking between `wave_bypass` and the `v5.4` core.

### Phase 4: Real Model Serving & VJP Distillation
* **`16_hf_login_and_model_loader.py`**: Authenticates with HuggingFace (`HF_TOKEN`) and loads `google/gemma-3-1b-pt`.
* **`17_test_gemma3_1b_serving_profile.py`**: *(Run in fresh runtime)* Benchmarks `O(1)` VRAM scaling up to 3,602 tokens and decoding speed (`12.76 tok/s`).
* **`18_test_gemma3_1b_hybrid_distill.py`**: *(Run in fresh runtime)* Executes 480-step PyTorch $\leftrightarrow$ JAX VJP distillation on the 4 global layers (`CE Loss: 7.73 -> 0.91`).
