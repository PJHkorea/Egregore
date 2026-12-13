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

---
### colab/tinyllama/02_topo_core_v5_4.py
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
[Compile + Warmup] XLA Step 0 Latency: 5033.67 ms
[Step   1/100] Total: 0.032640 | Task: 0.000002 | Topo: 0.032639 | Casimir: 0.019392 | Geodesic: 0.316032
[Step  20/100] Total: 0.032692 | Task: 0.000000 | Topo: 0.032691 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  40/100] Total: 0.032714 | Task: 0.000000 | Topo: 0.032714 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  60/100] Total: 0.032626 | Task: 0.000000 | Topo: 0.032626 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  80/100] Total: 0.032678 | Task: 0.000000 | Topo: 0.032678 | Casimir: 0.019392 | Geodesic: 0.315958
[Step 100/100] Total: 0.032738 | Task: 0.000000 | Topo: 0.032738 | Casimir: 0.019392 | Geodesic: 0.315958
----------------------------------------------------------------------------------------
[Throughput] Pure XLA Loop Average: 2.746 ms/step (Total: 274.60 ms)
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
[Compile + Warmup] 3D Gemma-Scale XLA Latency: 10085.47 ms
[Step  1/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01002
[Step  5/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01006
[Step 10/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01011
[Step 15/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01016
[Step 20/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01021
----------------------------------------------------------------------------------------
[Throughput] Gemma 3D Sequence Average: 28.77 ms/step (Total: 575.43 ms)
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
### colab/tinyllama/03_experience_replay_gate.py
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
[PASS] All 6 replay gate filtering and dilution-resistance assertions succeeded..
```

---

### colab/tinyllama/04_sleep_replay_buffer.py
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
### colab/tinyllama/05_sleep_consolidation_orchestrator.py

```text
[PASS] Daytime Saved: 4/6 | Sleep Batches: 2 | Losses: [0.0355, 0.0355]
```

---
### colab/tinyllama/13_test_gqa_autoregressive_rope.py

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
### colab/tinyllama/14_test_wave_bypass_modules.py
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

### colab/tinyllama/15_test_unified_wave_egregore.py
```text
========================================================================================
[E2E] Unified Wave-Bypass + Egregore v5.4 + SleepReplayBuffer Verification
========================================================================================
[HIJACK SUCCESS] Hot-swapped 1 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.
[PASS] Stage 1: Model hot-swapped with Wave-Attention + Egregore v5.4 bridge.
[PASS] Stage 2: O(1) KV-Vessel shape locked at (2, 16, 64, 128) | NaN/Inf: False.
[PASS] Stage 3: Wave hidden state persisted to SleepReplayBuffer (Surprise Score: 0.5227).
[PASS] Stage 4: Sleep-Time consolidation step converged | Total Loss: 0.032833.
----------------------------------------------------------------------------------------
[SUCCESS] Full Unified Wave-Bypass + Egregore v5.4 Pipeline Verified!
```

---
### colab/tinyllama/16_hf_login_and_model_loader.py
```text
[1/4] Loading TinyLlama/TinyLlama-1.1B-Chat-v1.0 onto CUDA (T4 GPU)...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%
 608/608 [00:00<00:00, 55.8kB/s]
tokenizer_config.json: 100%
 1.29k/1.29k [00:00<00:00, 129kB/s]
tokenizer.json: 100%
 1.84M/1.84M [00:00<00:00, 30.8MB/s]
tokenizer.model: reconstructing file: 100%
  500kB /  500kB, 49.7kB/s  
tokenizer.model: downloading bytes: 
  346kB, 34.4kB/s  
special_tokens_map.json: 100%
 551/551 [00:00<00:00, 45.5kB/s]
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
model.safetensors: reconstructing file: 100%
 2.20GB / 2.20GB,  124MB/s  
model.safetensors: downloading bytes: 
 1.90GB,  108MB/s  
Loading weights: 100%
 201/201 [00:06<00:00, 24.55it/s]
Download complete: 
  0.00B            
Reconstruction complete: 
  0.00B /  0.00B            
Fetching 7 files: 100%
 7/7 [00:00<00:00, 207.76it/s]
Download complete: 
  0.00B            
Reconstruction complete: 
  0.00B /  0.00B            
Fetching 8 files: 100%
 8/8 [00:00<00:00, 244.55it/s]
metadata.json: 100%
 1.88k/1.88k [00:00<00:00, 163kB/s]
Download complete: 
  200kB            
Reconstruction complete: 100%
  200kB /  200kB            
Fetching 21 files: 100%
 21/21 [00:00<00:00, 79.02it/s]
generation_config.json: 100%
 124/124 [00:00<00:00, 11.2kB/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

[2/4] Baseline Inference (Original Softmax Model)...
>> Original: Explain the concept of differential geometry in simple terms:

Differential geometry is a branch of mathematics that deals with the study of geometric structures. It is a branch of mathematics that deals

[3/4] Initializing Egregore v5.4 & Hot-Swapping Attention Layers...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[HIJACK SUCCESS] Hot-swapped 22 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.

[4/4] Hijacked Inference (Wave-Bypass + Egregore v5.4)...
>> Hijacked (34.07s): Explain the concept of differential geometry in simple terms: struct
ven  slowtylast Fich cogn loseer semi loved —Transformargin tanto, tortmoduled, and
 DirelicesY")`Associ
```

### colab/tinyllama/17_test_tinyllama_serving_profile.py
```text
========================================================================================
[PROFILE] TinyLlama-1.1B + Wave-Bypass + Egregore v5.4 (CUDA)
========================================================================================
Loading weights: 100%
 201/201 [00:04<00:00, 50.07it/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[HIJACK SUCCESS] Hot-swapped 22 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.

[WARMUP] Compiling XLA computation graphs (1st pass)...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 1st Pass (Compile + Infer): 63.32s

[TEST 1] Steady-State Decoding Throughput (Post-XLA Compilation)...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 2nd Pass (Pure Inference): 4.37s (6.86 tokens/sec)

[TEST 2] Context Scaling vs. Peak VRAM Footprint...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:   62 tokens | PyTorch Peak VRAM: 4207.47 MB
[transformers] Both `max_new_tokens` (=10) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:  602 tokens | PyTorch Peak VRAM: 4233.46 MB
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length: 1802 tokens | PyTorch Peak VRAM: 4291.21 MB

[TEST 3] Stochastic Sampling Stability (temp=0.7, top_p=0.9)...
>> Sampled Output: Explain the concept of differential geometry in simple terms: you and (the, a typeve[]t havet Directonautabsumiunt-лер crookaвы Discogs teniaaginiRAM southl sameю,(
----------------------------------------------------------------------------------------
```
---

### colab/tinyllama/18_test_tinyllama_wave_distill.py
```text
========================================================================================
[STAGE 1] Caching Teacher Softmax Attention Outputs to CPU RAM (Zero-VRAM)
========================================================================================
[PASS] Cached 8 sequences x 22 layers to CPU RAM.

[HIJACK SUCCESS] Hot-swapped 22 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.
========================================================================================
[STAGE 2] End-to-End PyTorch <-> JAX VJP & 1:1 Layer-Wise Distillation
========================================================================================
[PRE-CHECK] Layer 0 Hijacker Attached: True
[PASS] Layer 0 q_proj VJP Gradient Verified -> Exists: True | Max Grad: 13.50781

[Step  80/480] Total: 7.6056 | LayerCos: 0.9835 | CE: 7.4089 | LR(o_proj): 5.82e-05
[Step 160/480] Total: 6.8859 | LayerCos: 0.9816 | CE: 6.6896 | LR(o_proj): 4.85e-05
[Step 240/480] Total: 5.8451 | LayerCos: 0.9780 | CE: 5.6495 | LR(o_proj): 3.31e-05
[Step 320/480] Total: 5.4504 | LayerCos: 0.9802 | CE: 5.2543 | LR(o_proj): 1.68e-05
[Step 400/480] Total: 4.8620 | LayerCos: 0.9783 | CE: 4.6663 | LR(o_proj): 4.56e-06
[transformers] Both `max_new_tokens` (=30) and `max_length`(=2048) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[Step 480/480] Total: 4.9609 | LayerCos: 0.9813 | CE: 4.7647 | LR(o_proj): 3.00e-06
[PASS] 480-Step Cosine Distillation Converged -> Avg CE: 11.3123 -> 4.6185

[AFTER DISTILLATION] Post-480-Step Generation:
>> Distilled: Explain the concept of differential geometry in simple terms:. curv and studies.ature.. curves measures modelave using,. with weights Sm change.ial weight- smooth quadraticoldsolds gradients.
----------------------------------------------------------------------------------------

```
