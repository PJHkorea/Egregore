"""
End-to-End Real-World LLM Runtime Hijacking & Autoregressive Generation Test
(HuggingFace TinyLlama-1.1B + wave_bypass + Egregore v5.4).
File: test_tinyllama_wave_hijack.py
"""

import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"

import time
import torch
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

import CR_egregore_jax_test_v5_4_ventilation as eng
from wave_bypass.wave_hijacker import initialize_wave_serving_engine


def run_tinyllama_hijack_test():
    # 1. Load open-access LLaMA architecture model (D=2048 & GQA compatible)
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[1/4] Loading {model_id} onto {device.upper()}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=load_dtype,
        device_map=device,
    )
    model.eval()

    # 2. Baseline inference (Original Softmax attention)
    prompt = "Explain the concept of differential geometry in simple terms:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    print("\n[2/4] Baseline Inference (Original Softmax Model)...")
    with torch.no_grad():
        base_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    print(">> Original:", tokenizer.decode(base_out[0], skip_special_tokens=True))

    # 3. Initialize Egregore v5.4 context and hot-swap attention layers
    print("\n[3/4] Initializing Egregore v5.4 & Hot-Swapping Attention Layers...")
    dim = model.config.hidden_size  # 2048
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(42), 3)

    cfg = eng.initialize_enterprise_topology_context(dim, use_bfloat16=False)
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
    )
    model.eval()

    # 4. Hijacked autoregressive generation test
    print("\n[4/4] Hijacked Inference (Wave-Bypass + Egregore v5.4)...")
    t0 = time.perf_counter()
    with torch.no_grad():
        hijacked_out = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
            use_cache=True,
        )
    elapsed = time.perf_counter() - t0
    print(f">> Hijacked ({elapsed:.2f}s):", tokenizer.decode(hijacked_out[0], skip_special_tokens=True))


if __name__ == "__main__":
    run_tinyllama_hijack_test()
