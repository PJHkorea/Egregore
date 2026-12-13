# Google Colab Execution Guide (TinyLlama-1.1B Full-Layer Stress Test on 15 GB T4 GPU)

This folder provides 18 ordered scripts (`01_` through `18_`) to run the **worst-case full-layer (22/22 layers)** wave-attention stress benchmark on a single **Google Colab T4 GPU (15 GB VRAM)**.

## How to Run
1. Open a Colab notebook and choose **Runtime > Change runtime type > T4 GPU**.
2. Paste and execute files `01_` through `16_` sequentially in separate cells.
3. For the full-model benchmarks (`17_` and `18_`), **restart the Colab runtime** before running each script so VRAM and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.35` are cleanly initialized.

---

## Step-by-Step File Overview

### Phase 1: Memory & Core Topology Engine (`01_` – `05_`)
* **`01_` – `05_`**: Configures GPU memory limits (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.35` and `expandable_segments:True`) for 22-layer JAX execution and loads the stateless `v5.4` topo-geometric core alongside the asynchronous sleep-replay memory pipeline.

### Phase 2: Wave-Bypass Kernels & FFI Bridge (`06_` – `12_`)
* **`06_` – `12_`**: Builds the `O(1)` Taylor-Fourier wave decoder, closed torus RoPE, and the zero-copy DLPack FFI hot-swapper with `jax.vjp` backpropagation support.

### Phase 3: Unit & Integration Sanity Checks (`13_` – `15_`)
* **`13_` – `15_`**: Validates GQA phase offsets, causal chunk scanning (`0.000000` future leakage), and end-to-end docking between `wave_bypass` and the `v5.4` engine.

### Phase 4: TinyLlama-1.1B Full-Layer Serving & VJP Distillation (`16_` – `18_`)
* **`16_hf_login_and_model_loader.py`**: Loads `TinyLlama/TinyLlama-1.1B-Chat-v1.0` onto CUDA (no gated token required).
* **`17_test_tinyllama_serving_profile.py`**: *(Fresh runtime)* Hot-swaps **all 22 GQA attention layers (100%)** and benchmarks strict `O(1)` VRAM invariance (`+2.0%` from 62 to 1,802 tokens).
* **`18_test_tinyllama_wave_distill.py`**: *(Fresh runtime)* Verifies end-to-end PyTorch \(\leftrightarrow\) JAX VJP gradient flow all the way back to Layer 0 over 480 steps (`CE Loss: 10.97 -> 4.66`).

---

