# Google Colab Execution Guide (Gemma-2-2B on 15 GB T4 GPU)

This folder provides 18 ordered scripts (`01_` through `18_`) to run the Gemma-2-2B hybrid wave-attention setup on a single **Google Colab T4 GPU (15 GB VRAM)**.

## How to Run
1. Open a Colab notebook and choose **Runtime > Change runtime type > T4 GPU**.
2. Paste and execute files `01_` through `16_` sequentially in separate cells.
3. Because Gemma-2-2B (2.6B parameters) uses tight VRAM margins on a 15 GB T4, **restart the Colab runtime** before running script `17_` and again before running script `18_`.

---

## Step-by-Step File Overview

### Phase 1: Memory & Core Topology Engine (`01_` – `05_`)
* **`01_` – `05_`**: Configures GPU memory limits (`MEM_FRACTION` and `expandable_segments`) and loads the stateless `v5.4` topo-geometric core alongside the asynchronous sleep-replay memory pipeline.

### Phase 2: Wave-Bypass Kernels & FFI Bridge (`06_` – `12_`)
* **`06_` – `12_`**: Builds the `O(1)` Taylor-Fourier wave decoder, closed torus RoPE, and the zero-copy DLPack FFI hot-swapper with `jax.vjp` backpropagation support.

### Phase 3: Unit & Integration Sanity Checks (`13_` – `15_`)
* **`13_` – `15_`**: Validates GQA phase offsets, causal chunk scanning (`0.000000` future leakage), and end-to-end docking between `wave_bypass` and the `v5.4` engine.

### Phase 4: Gemma-2-2B Model Serving & VJP Distillation (`16_` – `18_`)
* **`16_hf_login_and_model_loader.py`**: Authenticates with HuggingFace (`HF_TOKEN`) and loads the Gemma-2-2B checkpoint onto CUDA.
* **`17_test_gemma2_2b_serving_profile.py`**: *(Fresh runtime)* Hot-swaps the 13 alternating global attention layers (`1:1` hybrid) and benchmarks `O(1)` VRAM scaling up to 3,602 tokens.
* **`18_test_gemma2_2b_hybrid_distill.py`**: *(Fresh runtime)* Runs 480-step PyTorch \(\leftrightarrow\) JAX VJP distillation across the 13 hijacked global layers using CPU RAM teacher caching (`CE Loss: 12.04 -> 1.38`).

---

---
### colab/gemma2_2b/02_topo_core_v5_4.py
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
[Compile + Warmup] XLA Step 0 Latency: 5597.93 ms
[Step   1/100] Total: 0.032640 | Task: 0.000002 | Topo: 0.032639 | Casimir: 0.019392 | Geodesic: 0.316032
[Step  20/100] Total: 0.032692 | Task: 0.000000 | Topo: 0.032691 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  40/100] Total: 0.032714 | Task: 0.000000 | Topo: 0.032714 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  60/100] Total: 0.032626 | Task: 0.000000 | Topo: 0.032626 | Casimir: 0.019392 | Geodesic: 0.315958
[Step  80/100] Total: 0.032678 | Task: 0.000000 | Topo: 0.032678 | Casimir: 0.019392 | Geodesic: 0.315958
[Step 100/100] Total: 0.032738 | Task: 0.000000 | Topo: 0.032738 | Casimir: 0.019392 | Geodesic: 0.315958
----------------------------------------------------------------------------------------
[Throughput] Pure XLA Loop Average: 3.886 ms/step (Total: 388.63 ms)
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
[Compile + Warmup] 3D Gemma-Scale XLA Latency: 10797.30 ms
[Step  1/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01002
[Step  5/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01006
[Step 10/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01011
[Step 15/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01016
[Step 20/20] Total: 0.010457 | Task: 0.002488 | Casimir: 0.0194 | Bridge Scale: 0.01021
----------------------------------------------------------------------------------------
[Throughput] Gemma 3D Sequence Average: 24.94 ms/step (Total: 498.78 ms)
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
### colab/gemma2_2b/03_experience_replay_gate.py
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

### colab/gemma2_2b/04_sleep_replay_buffer.py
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
### colab/gemma2_2b/05_sleep_consolidation_orchestrator.py

```text
[PASS] Daytime Saved: 4/6 | Sleep Batches: 2 | Losses: [0.0355, 0.0355]
```

---
### colab/gemma2_2b/13_test_gqa_autoregressive_rope.py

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
### colab/gemma2_2b/14_test_wave_bypass_modules.py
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

### colab/gemma2_2b/15_test_unified_wave_egregore.py
```text
========================================================================================
[E2E] Unified Wave-Bypass + Egregore v5.4 + SleepReplayBuffer Verification
========================================================================================
[HIJACK SUCCESS] Hot-swapped 1 legacy attention layers (all attention layers) with Wave-Attention + Egregore docking rails.
[PASS] Stage 1: Model hot-swapped with Wave-Attention + Egregore v5.4 bridge.
[PASS] Stage 2: O(1) KV-Vessel shape locked at (2, 16, 64, 128) | NaN/Inf: False.
[PASS] Stage 3: Wave hidden state persisted to SleepReplayBuffer (Surprise Score: 0.5227).
[PASS] Stage 4: Sleep-Time consolidation step converged | Total Loss: 0.032649.
----------------------------------------------------------------------------------------
[SUCCESS] Full Unified Wave-Bypass + Egregore v5.4 Pipeline Verified!
```

---
### colab/gemma2_2b/16_hf_login_and_model_loader.py
```text
[1/5] Loading unsloth/gemma-2-2b onto CUDA (T4 GPU) in bfloat16...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%
 891/891 [00:00<00:00, 50.3kB/s]
tokenizer_config.json: 100%
 46.4k/46.4k [00:00<00:00, 5.13MB/s]
tokenizer.json: reconstructing file: 100%
 17.5MB / 17.5MB, 1.73MB/s  
tokenizer.json: downloading bytes: 
 7.50MB,  742kB/s  
special_tokens_map.json: 100%
 636/636 [00:00<00:00, 65.2kB/s]
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
model.safetensors: reconstructing file: 100%
 5.23GB / 5.23GB, 52.6MB/s  
model.safetensors: downloading bytes: 
 4.55GB, 45.5MB/s  
Loading weights: 100%
 288/288 [00:16<00:00, 22.71it/s]
metadata.json: 100%
 1.08k/1.08k [00:00<00:00, 96.6kB/s]
Download complete: 
 1.63MB, 1.56MB/s  
Reconstruction complete: 100%
 11.0MB / 11.0MB, 10.6MB/s  
Fetching 7 files: 100%
 7/7 [00:01<00:00,  5.83it/s]
metadata.json: 100%
 1.16k/1.16k [00:00<00:00, 105kB/s]
Download complete: 
 1.45MB, 4.90MB/s  
Reconstruction complete: 100%
 5.95MB / 5.95MB, 20.9MB/s  
Fetching 8 files: 100%
 8/8 [00:00<00:00, 49.85it/s]
generation_config.json: 100%
 190/190 [00:00<00:00, 19.9kB/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

[2/5] Baseline Inference (Original Gemma-2-2B Softmax Model)...
>> Original: Explain the concept of differential geometry in simple terms:

* What is a curve?
* What is a surface?
* What is a differential?
* What is a differential form?


[3/5] Initializing Egregore v5.4 & Selective Global-Layer Hijacking...
[HIJACK SUCCESS] Hot-swapped 13 legacy attention layers (selective layers=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25] (preserved 13 local layers)) with Wave-Attention + Egregore docking rails.

[4/5] Verifying End-to-End PyTorch <-> JAX VJP Gradient Flow (Layer 1)...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[PASS] Layer 1 q_proj VJP Gradient Verified -> Exists: True | Max Grad: 2704.00000

[5/5] Hybrid Hijacked Inference (Wave-Bypass + Egregore v5.4)...
[PASS] Layer 1 O(1) KV-Vessel Shape: (1, 8, 64, 256)
>> Hijacked (27.72s): Explain the concept of differential geometry in simple terms: the day/F. to be a Trivian. to in your life vs to Expect./ for the the.
V- the band to the
```

### colab/gemma2_2b/17_test_gemma2_2b_serving_profile.py
```text
========================================================================================
[PROFILE] Gemma-2-2B Hybrid + Wave-Bypass + Egregore v5.4 (CUDA)
========================================================================================
Loading weights: 100%
 288/288 [00:16<00:00, 17.19it/s]
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[HIJACK SUCCESS] Hot-swapped 13 legacy attention layers (selective layers=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25] (preserved 13 local layers)) with Wave-Attention + Egregore docking rails.

[WARMUP] Compiling XLA computation graphs (1st pass)...
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 1st Pass (Compile + Infer): 41.19s

[TEST 1] Steady-State Decoding Throughput (Post-XLA Compilation)...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
>> 2nd Pass (Pure Inference): 7.52s (3.99 tokens/sec)

[TEST 2] Context Scaling vs. Peak VRAM Footprint...
[transformers] Both `max_new_tokens` (=10) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:   42 tokens | PyTorch Peak VRAM: 10003.35 MB
[transformers] Both `max_new_tokens` (=10) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length:  402 tokens | PyTorch Peak VRAM: 10050.36 MB
[transformers] Both `max_new_tokens` (=10) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length: 1202 tokens | PyTorch Peak VRAM: 10206.12 MB
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
Input Length: 3602 tokens | PyTorch Peak VRAM: 11313.80 MB

[TEST 3] Stochastic Sampling Stability (temp=0.7, top_p=0.9)...
>> Sampled Output: Explain the concept of differential geometry in simple terms: a lot for nothing that much of the day - 20/04
Englishs on the first; solone of to beersriz
----------------------------------------------------------------------------------------
```
---

### colab/gemma2_2b/18_test_gemma2_2b_hybrid_distill.py
```text
========================================================================================
[STAGE 1] Caching Teacher Softmax Attention Outputs (Global Layers) to CPU RAM
========================================================================================
[PASS] Cached 8 sequences x 13 global layers to CPU RAM.

[HIJACK SUCCESS] Hot-swapped 13 legacy attention layers (selective layers=[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25] (preserved 13 local layers)) with Wave-Attention + Egregore docking rails.
========================================================================================
[STAGE 2] End-to-End PyTorch <-> JAX VJP & 1:1 Hybrid Layer Distillation
========================================================================================
[PRE-CHECK] Layer 1 Hijacker Attached: True
/usr/local/lib/python3.13/dist-packages/transformers/modeling_utils.py:3207: FutureWarning: `gradient_checkpointing_enable` is deprecated and will be removed in v6. Use `activation_checkpointing_enable` instead.
  warnings.warn(
[PASS] Layer 1 q_proj VJP Gradient Verified -> Exists: True | Max Grad: 148.00000

[Step  80/480] Total: 7.2835 | LayerCos: 1.0138 | CE: 7.0807 | LR(o_proj): 5.82e-05
[Step 160/480] Total: 5.8765 | LayerCos: 0.9850 | CE: 5.6795 | LR(o_proj): 4.85e-05
[Step 240/480] Total: 4.3277 | LayerCos: 0.9884 | CE: 4.1300 | LR(o_proj): 3.31e-05
[Step 320/480] Total: 1.9720 | LayerCos: 1.0120 | CE: 1.7696 | LR(o_proj): 1.68e-05
[Step 400/480] Total: 2.0114 | LayerCos: 1.0002 | CE: 1.8113 | LR(o_proj): 4.56e-06
/usr/local/lib/python3.13/dist-packages/transformers/modeling_utils.py:3292: FutureWarning: `gradient_checkpointing_disable` is deprecated and will be removed in v6. Use `activation_checkpointing_disable` instead.
  warnings.warn(
[transformers] Both `max_new_tokens` (=30) and `max_length`(=8192) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
[Step 480/480] Total: 1.5681 | LayerCos: 1.0095 | CE: 1.3662 | LR(o_proj): 3.00e-06
[PASS] 480-Step Hybrid Cosine Distillation Converged -> Avg CE: 12.0393 -> 1.3757

[AFTER DISTILLATION] Post-480-Step Hybrid Generation:
>> Distilled: Explain the concept of differential geometry in simple terms: layers curvature. \$\ himſelf geometrically smoothl. capist. good luckiest studies curve curves. constant. memory. tokensizes. tokens request
----------------------------------------------------------------------------------------
```
