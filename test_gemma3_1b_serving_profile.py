"""
Hybrid Serving Throughput & O(1) VRAM Profiling Benchmark
(HuggingFace Gemma-3-1B 5:1 Global-Layer Wave-Bypass + Egregore v5.4).
File: test_gemma3_1b_serving_profile.py
"""

import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.15"

import sys
import time
import torch
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

import CR_egregore_jax_test_v5_4_ventilation as eng
from wave_bypass.wave_hijacker import initialize_wave_serving_engine # 먼저 wave_bypass/test_wave_bypass_modules.py 사용 추후 wave_bypass/wave_hijacker.py 전체교체예정


def run_gemma3_1b_serving_profile():
    model_id = "unsloth/gemma-3-1b-pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print("=" * 88)
    print(f"[PROFILE] Gemma-3-1B Hybrid (5:1) + Wave-Bypass + Egregore v5.4 ({device.upper()})")
    print("=" * 88)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=load_dtype,
        device_map=device,
    )
    model.eval()

    # Initialize Egregore v5.4 context (attn_inner_dim=1024 for 1B, 2048 for 4B) and hot-swap 5:1 global layers
    text_cfg = getattr(model.config, "text_config", model.config)
    dim = text_cfg.num_attention_heads * getattr(
        text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads
    )
    num_layers = text_cfg.num_hidden_layers
    global_layer_indices = list(range(5, num_layers, 6))

    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(2026), 3)
    cfg = eng.initialize_enterprise_topology_context(dim, use_bfloat16=(device == "cuda"))
    bases = (
        eng.build_spherical_manifold_base(dim, cfg),
        eng.build_toroidal_manifold_base(dim, cfg),
    )
    egregore_params = {
        "gate": {
            "gate_alpha_slope": jnp.float32(5.0),
            "gate_raw_eta_threshold": jnp.float32(0.85),
        },
        "hypernet": eng.initialize_hypernetwork_weights(k1, dim, jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k2, (dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {"residual_scale": jnp.float32(0.01)},
    }
    egregore_ctx = {
        "rng": k0,
        "params": egregore_params,
        "anchors": bases,
        "config": cfg,
    }

    model = initialize_wave_serving_engine(
        pytorch_model=model,
        mesh_shape=64,
        alpha=0.01,
        egregore_bridge_fn=eng.apply_gemma_residual_bridge,
        egregore_context=egregore_ctx,
        target_layer_indices=global_layer_indices,
    )
    model.eval()

    prompt = "Explain the concept of differential geometry in simple terms:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # 1. Warmup XLA compilation
    print("\n[WARMUP] Compiling XLA computation graphs (1st pass)...")
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=30, do_sample=False, use_cache=True)
    print(f">> 1st Pass (Compile + Infer): {time.perf_counter() - t0:.2f}s")

    # 2. Post-compilation steady-state decoding throughput
    print("\n[TEST 1] Steady-State Decoding Throughput (Post-XLA Compilation)...")
    t1 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=30, do_sample=False, use_cache=True)
    elapsed_2nd = time.perf_counter() - t1
    print(f">> 2nd Pass (Pure Inference): {elapsed_2nd:.2f}s ({30 / elapsed_2nd:.2f} tokens/sec)")

    # 3. Sequence length scaling vs. PyTorch Peak VRAM (Hybrid O(1) KV-Vessel check)
    print("\n[TEST 2] Context Scaling vs. Peak VRAM Footprint...")
    for repeat_n in (5, 50, 150, 450):
        long_prompt = "Differential geometry studies smooth manifolds and curvature. " * repeat_n
        long_inputs = tokenizer(long_prompt, return_tensors="pt").to(device)
        seq_len = long_inputs["input_ids"].shape[1]

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model.generate(**long_inputs, max_new_tokens=10, do_sample=False, use_cache=True)
        peak_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
        )
        print(f"Input Length: {seq_len:4d} tokens | PyTorch Peak VRAM: {peak_mb:.2f} MB")

    # 4. Stochastic sampling stability check
    print("\n[TEST 3] Stochastic Sampling Stability (temp=0.7, top_p=0.9)...")
    with torch.no_grad():
        sample_out = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
        )
    print(">> Sampled Output:", tokenizer.decode(sample_out[0], skip_special_tokens=True))
    print("-" * 88)


if __name__ == "__main__":
    run_gemma3_1b_serving_profile()
