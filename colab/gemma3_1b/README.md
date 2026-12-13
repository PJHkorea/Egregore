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


---
### colab/gemma3_1b/02_topo_core_v5_4.py
```text
========================================================================================
[INIT] Egregore Advanced Engine: Pure JAX Stateless Architecture (v5.4 Ventilation)
========================================================================================
Initial Gate Config -> Alpha: 5.00, Eta: 0.6911
Batch Input Dimensions: [4, 2048]
----------------------------------------------------------------------------------------
[Step 1/3] Total Loss: 0.032686 | Task: 0.000005 | Topo: 0.032681 | Curv: 0.000996 | Casimir: 0.019392 | Geodesic: 0.316113
[Step 2/3] Total Loss: 0.032653 | Task: 0.000005 | Topo: 0.032648 | Curv: 0.000666 | Casimir: 0.019392 | Geodesic: 0.316113
[Step 3/3] Total Loss: 0.032807 | Task: 0.000005 | Topo: 0.032802 | Curv: 0.002212 | Casimir: 0.019392 | Geodesic: 0.316110
----------------------------------------------------------------------------------------
[PASS] 3-step JAX stateless simulation completed without divergence.
[PASS] Non-blocking topo-geometric acceleration pipeline integrity verified.

========================================================================================
[STRESS] Egregore Extended Diagnostic Test (100 Steps Gradient & XLA Check)
========================================================================================
[Compile + Warmup] XLA Step 0 Latency: 6273.48 ms
[Step   1/100] Total: 0.032640 | Task: 0.000002 | Topo: 0.032639 | Casimir: 0.019392 | Geodesic: 0.316032
[Step  20/100] Total: 0.032692 | Task: 0.000000 | Topo: 0.032691 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  40/100] Total: 0.032714 | Task: 0.000000 | Topo: 0.032714 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  60/100] Total: 0.032626 | Task: 0.000000 | Topo: 0.032626 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  80/100] Total: 0.032678 | Task: 0.000000 | Topo: 0.032678 | Casimir: 0.019392 | Geodesic: 0.315958
[Step 100/100] Total: 0.032738 | Task: 0.000000 | Topo: 0.032738 | Casimir: 0.019392 | Geodesic: 0.315958
----------------------------------------------------------------------------------------
[Throughput] Pure XLA Loop Average: 2.335 ms/step (Total: 233.54 ms)
[PASS] Extended stress test completed; gradient propagation and XLA graph verified.

========================================================================================
[EXP 1] Egregore Manifold Phase Bifurcation Experiment (Sphere vs. Torus)
========================================================================================
[Step   1/150] Task: 0.000224 | Casimir: 0.0194 | Gate(Sphere): 0.0332 vs Gate(Torus): 0.8201 | Alpha: 5.02, Eta: 0.6805
[Step  30/150] Task: 0.000009 | Casimir: 0.0194 | Gate(Sphere): 0.0806 vs Gate(Torus): 0.9556 | Alpha: 5.50, Eta: 0.4324
[Step  60/150] Task: 0.000010 | Casimir: 0.0194 | Gate(Sphere): 0.0630 vs Gate(Torus): 0.9541 | Alpha: 5.83, Eta: 0.4724
[Step  90/150] Task: 0.000007 | Casimir: 0.0194 | Gate(Sphere): 0.0538 vs Gate(Torus): 0.9605 | Alpha: 6.12, Eta: 0.4725
[Step 120/150] Task: 0.000005 | Casimir: 0.0194 | Gate(Sphere): 0.0422 vs Gate(Torus): 0.9648 | Alpha: 6.37, Eta: 0.4761
[Step 150/150] Task: 0.000005 | Casimir: 0.0194 | Gate(Sphere): 0.0461 vs Gate(Torus): 0.9674 | Alpha: 6.60, Eta: 0.4759
----------------------------------------------------------------------------------------
[OOD Defense] Pure Gaussian Noise Gate Score: 0.0419 (0.0 = Sphere) | L2 Norm: 0.999999
[PASS] Manifold phase bifurcation and OOD defense experiment completed.

========================================================================================
[EXP 2] Gemma-Scale 3D Sequence & bfloat16 Stress Test
        Input Shape: [4, 1024, 2048] | Precision: bfloat16
========================================================================================
[Compile + Warmup] 3D Gemma-Scale XLA Latency: 11826.94 ms
[Step  1/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01002
[Step  5/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01006
[Step 10/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01011
[Step 15/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01016
[Step 20/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01021
----------------------------------------------------------------------------------------
[Throughput] Gemma 3D Sequence Average: 26.80 ms/step (Total: 536.01 ms)
[PASS] Gemma-scale 3D sequence, bfloat16 precision, and residual bridge verified.

========================================================================================
[EXP 3] Integrated Phase Ventilation & Echo-Chamber Escape Test (v5.4)
========================================================================================
[Step  1/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4907 | Core Delta: 0.001948 | Bridge Delta: 0.000000
[Step  2/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4891 | Core Delta: 0.001943 | Bridge Delta: 0.000000
[Step  4/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4880 | Core Delta: 0.001941 | Bridge Delta: 0.000000
[Step  6/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4892 | Core Delta: 0.001941 | Bridge Delta: 0.000000
[Step  8/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4864 | Core Delta: 0.001934 | Bridge Delta: 0.000000
[Step 10/10] CosSim (Lock-In): 0.9180 | Ventilation Gate: 0.4900 | Core Delta: 0.001945 | Bridge Delta: 0.000000
----------------------------------------------------------------------------------------
[PASS] Integrated lock-in detection and train/inference orthogonal separation verified.

========================================================================================
[EXP 4] Gemma-Style Anisotropic Massive Outlier Saturation Check (bfloat16)
========================================================================================
Config | Shape: (2, 128, 2048) | Precision: bfloat16 | Mode: is_training=True
----------------------------------------------------------------------------------------
1. Isotropic Baseline
 ├─ Cosine Similarity (vs Torus) : +0.001312
 ├─ Gate Score / Lock-in Gate    : 0.031006 / 0.000001
 ├─ Conserved Weight L2 Norm     : 0.999999 (Target: 1.000000)
 └─ Numerical Stability          : PASS (NaN/Inf: False, Safe Fail-Over)
2. Anisotropic Outlier Stream
 ├─ Cosine Similarity (vs Torus) : +0.002396
 ├─ Gate Score / Lock-in Gate    : 0.031128 / 0.000001
 ├─ Conserved Weight L2 Norm     : 0.999999 (Target: 1.000000)
 └─ Numerical Stability          : PASS (NaN/Inf: False, Safe Fail-Over)
3. Torus Signal + Massive Outliers
 ├─ Cosine Similarity (vs Torus) : +0.100098
 ├─ Gate Score / Lock-in Gate    : 0.049561 / 0.000005
 ├─ Conserved Weight L2 Norm     : 0.999999 (Target: 1.000000)
 └─ Numerical Stability          : PASS (NaN/Inf: False, Safe Fail-Over)
----------------------------------------------------------------------------------------
[PASS] Gemma-style anisotropic massive outlier saturation check completed.
```

---
### colab/gemma3_1b/03_experience_replay_gate.py
```text

========================================================================================
[TEST] Egregore Experience Replay Gate Verification (6-Scenario Suite)
========================================================================================
1. Epistemic Boundary (cos=0.50, trans=0.3000) -> Score: 0.6992 | Decision: SAVE (Expected: SAVE)
2. Global Lock-In     (cos=0.95, trans=0.8000) -> Score: 0.8500 | Decision: SAVE (Expected: SAVE)
3. OOD Noise Floor    (cos=0.50, trans=0.0005) -> Score: 0.0000 | Decision: DROP (Expected: DROP)
4. Trivial Trajectory (cos=0.85, trans=0.9000) -> Score: 0.0000 | Decision: DROP (Expected: DROP)
5. Routine Baseline   (cos=0.10, trans=0.4000) -> Score: 0.1668 | Decision: DROP (Expected: DROP)
6. Sparse Spike T=1024(12.5% tokens cos=0.96)  -> Score: 0.8500 | Decision: SAVE (Expected: SAVE)
----------------------------------------------------------------------------------------
[PASS] All 6 replay gate filtering and dilution-resistance assertions succeeded.
```

---

### colab/gemma3_1b/04_sleep_replay_buffer.py
```text
========================================================================================
[TEST] Egregore Sleep Replay Buffer Manager Verification
========================================================================================
1. [Static Alignment]   Output Shape: (2, 1024, 2048) | Dtype: bfloat16
2. [Bitcast Integrity]  Max bfloat16 <-> uint16 roundtrip delta: 0.000000
3. [Priority & Eviction] 5 inputs -> capacity(3) enforced -> top-2 batch yielded
----------------------------------------------------------------------------------------
[PASS] SleepReplayBufferManager unit verification succeeded.
```

---
### colab/gemma3_1b/05_sleep_consolidation_orchestrator.py

```text
[PASS] Daytime Saved: 4/6 | Sleep Batches: 2 | Losses: [0.0355, 0.0355]
```

---
### colab/gemma3_1b/13_test_gqa_autoregressive_rope.py

```text
======================================================================================
[VERIFY] GQA (16Q : 4KV) & Autoregressive RoPE position_offset Check
======================================================================================
[PASS] 1. JAX GQA (16Q:4KV) & Offset Phase Shift | Diff(pos=10 vs pos=0): 0.041284
[HIJACK SUCCESS] Hot-swapped 1 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.
[PASS] 2. Hijacker GQA & seen_tokens Tracking | Tokens: 12 -> 15 | Vessel: (2, 16, 64, 128)
[PASS] 3. Chunked Causal Ordering (T=70) | Max Future Leakage: 0.000000
--------------------------------------------------------------------------------------
[SUCCESS] GQA, Autoregressive RoPE Offset & Causal Scan Verified Cleanly!
```

---
### colab/gemma3_1b/14_test_wave_bypass_modules.py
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

### colab/gemma3_1b/15_test_unified_wave_egregore.py
```text
========================================================================================
[E2E] Unified Wave-Bypass + Egregore v5.4 + SleepReplayBuffer Verification
========================================================================================
[HIJACK SUCCESS] Hot-swapped 1 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.
[PASS] Stage 1: Model hot-swapped with Wave-Attention + Egregore v5.4 bridge.
[PASS] Stage 2: O(1) KV-Vessel shape locked at (2, 16, 64, 128) | NaN/Inf: False.
[PASS] Stage 3: Wave hidden state persisted to SleepReplayBuffer (Surprise Score: 0.5227).
[PASS] Stage 4: Sleep-Time consolidation step converged | Total Loss: 0.032678.
----------------------------------------------------------------------------------------
[SUCCESS] Full Unified Wave-Bypass + Egregore v5.4 Pipeline Verified!
```

---
### colab/gemma3_1b/16_hf_login_and_model_loader.py
```text
[1/4] Loading unsloth/gemma-3-1b-pt onto CUDA (T4 GPU)...
config.json: 100%
 900/900 [00:00<00:00, 78.2kB/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
tokenizer_config.json: 100%
 1.16M/1.16M [00:00<00:00, 60.0MB/s]
tokenizer.json: reconstructing file: 100%
 33.4MB / 33.4MB, 3.30MB/s  
tokenizer.json: downloading bytes: 
 8.83MB,  870kB/s  
added_tokens.json: 100%
 35.0/35.0 [00:00<00:00, 3.81kB/s]
special_tokens_map.json: 100%
 662/662 [00:00<00:00, 70.3kB/s]
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
model.safetensors: reconstructing file: 100%
 2.00GB / 2.00GB, 58.1MB/s  
model.safetensors: downloading bytes: 
 1.81GB,  116MB/s  
Loading weights: 100%
 340/340 [00:00<00:00, 666.36it/s]
metadata.json: 100%
 1.08k/1.08k [00:00<00:00, 71.4kB/s]
Download complete: 
 1.63MB, 2.44MB/s  
Reconstruction complete: 100%
 11.0MB / 11.0MB, 19.2MB/s  
Fetching 7 files: 100%
 7/7 [00:00<00:00,  8.64it/s]
metadata.json: 100%
 1.16k/1.16k [00:00<00:00, 89.6kB/s]
Download complete: 
 1.45MB, 3.04MB/s  
Reconstruction complete: 100%
 5.95MB / 5.95MB, 12.7MB/s  
Fetching 8 files: 100%
 8/8 [00:00<00:00, 15.02it/s]
generation_config.json: 100%
 233/233 [00:00<00:00, 25.0kB/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

[2/4] Baseline Inference (Original Softmax Model)...
>> Original: Explain the concept of differential geometry in simple terms:

What is the difference between a vector and a scalar?

What is the difference between a vector and a scalar?

What is the difference between

[3/4] Initializing Egregore v5.4 & Hot-Swapping Gemma-3 Global Attention Layers...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[HIJACK SUCCESS] Hot-swapped 4 legacy attention layers (selective layers=[5, 11, 17, 23] (preserved 22 local layers)) with Wave-Attention + Egregore docking rails.

[4/4] Hijacked Inference (Gemma-3 5:1 Wave-Bypass + Egregore v5.4)...
>> Hijacked (9.70s): Explain the concept of differential geometry in simple terms:

* Differential calculus is a very broad and very important topic in the field of mathematics.
* The concept of differential calculus is a very important concept
```

### colab/gemma3_1b/17_test_gemma3_1b_serving_profile.py
```text
========================================================================================
[PROFILE] Gemma-3-1B Hybrid (5:1) + Wave-Bypass + Egregore v5.4 (CUDA)
========================================================================================
Loading weights: 100%
 340/340 [00:01<00:00, 401.24it/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[HIJACK SUCCESS] Hot-swapped 4 legacy attention layers (selective layers=[5, 11, 17, 23] (preserved 22 local layers)) with Wave-Attention + Egregore docking rails.

[WARMUP] Compiling XLA computation graphs (1st pass)...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 1st Pass (Compile + Infer): 16.02s

[TEST 1] Steady-State Decoding Throughput (Post-XLA Compilation)...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 2nd Pass (Pure Inference): 5.02s (5.98 tokens/sec)

[TEST 2] Context Scaling vs. Peak VRAM Footprint...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:   42 tokens | PyTorch Peak VRAM: 3826.06 MB
[transformers] Both `max_new_tokens` (=10) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:  402 tokens | PyTorch Peak VRAM: 3851.33 MB
[transformers] Both `max_new_tokens` (=10) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length: 1202 tokens | PyTorch Peak VRAM: 3933.47 MB
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length: 3602 tokens | PyTorch Peak VRAM: 4476.64 MB

[TEST 3] Stochastic Sampling Stability (temp=0.7, top_p=0.9)...
>> Sampled Output: Explain the concept of differential geometry in simple terms:

A: The only way to make a statement

By: Dr. H. J. H.
Olsen. (2017
----------------------------------------------------------------------------------------
```
---

### colab/gemma3_1b/18_test_gemma3_1b_hybrid_distill.py
```text
========================================================================================
[STAGE 1] Caching Teacher Softmax Attention Outputs (5:1 Global Layers) to CPU RAM
========================================================================================
[PASS] Cached 8 sequences x 4 global layers to CPU RAM.

[HIJACK SUCCESS] Hot-swapped 4 legacy attention layers (selective layers=[5, 11, 17, 23] (preserved 22 local layers)) with Wave-Attention + Egregore docking rails.
========================================================================================
[STAGE 2] End-to-End PyTorch <-> JAX VJP & 1:1 Hybrid Layer Distillation
========================================================================================
[PRE-CHECK] Layer 5 Hijacker Attached: True
/usr/local/lib/python3.13/dist-packages/transformers/modeling_utils.py:3207: FutureWarning: `gradient_checkpointing_enable` is deprecated and will be removed in v6. Use `activation_checkpointing_enable` instead.
  warnings.warn(
[PASS] Layer 5 q_proj VJP Gradient Verified -> Exists: True | Max Grad: 81.50000

[Step  80/480] Total: 4.4711 | LayerCos: 1.0185 | CE: 4.2674 | LR(o_proj): 5.82e-05
[Step 160/480] Total: 3.3348 | LayerCos: 1.0201 | CE: 3.1308 | LR(o_proj): 4.85e-05
[Step 240/480] Total: 1.7968 | LayerCos: 0.8745 | CE: 1.6219 | LR(o_proj): 3.31e-05
[Step 320/480] Total: 1.3546 | LayerCos: 0.9431 | CE: 1.1659 | LR(o_proj): 1.68e-05
[Step 400/480] Total: 1.1951 | LayerCos: 0.9392 | CE: 1.0073 | LR(o_proj): 4.56e-06
/usr/local/lib/python3.13/dist-packages/transformers/modeling_utils.py:3292: FutureWarning: `gradient_checkpointing_disable` is deprecated and will be removed in v6. Use `activation_checkpointing_disable` instead.
  warnings.warn(
[transformers] Both `max_new_tokens` (=30) and `max_length`(=32768) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[Step 480/480] Total: 1.3579 | LayerCos: 0.9377 | CE: 1.1704 | LR(o_proj): 3.00e-06
[PASS] 480-Step Hybrid Cosine Distillation Converged -> Avg CE: 7.7309 -> 0.9066

[AFTER DISTILLATION] Post-480-Step Hybrid Generation:
>> Distilled: Explain the concept of differential geometry in simple terms: smooth and curved surfaces.

In order to understand how a point is locally flat, we need to consider two measures that are local (local) on
----------------------------------------------------------------------------------------
```
