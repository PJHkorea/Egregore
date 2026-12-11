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


# 1. 무료/무토큰 LLaMA 아키텍처 모델 로드 (Gemma-2B와 동일한 D=2048 & GQA 지원)
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print(f"[1/4] Loading {MODEL_ID} onto CUDA (T4 GPU)...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cuda",
)
model.eval()

# 2. 하이재킹 전(순정 Softmax 모델) 기준 문장 생성
prompt = "Explain the concept of differential geometry in simple terms:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("\n[2/4] Baseline Inference (Original Softmax Model)...")
with torch.no_grad():
    base_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
print(">> Original:", tokenizer.decode(base_out[0], skip_special_tokens=True))

# 3. Egregore v5.4 컨텍스트 초기화 및 레이어 실시간 하이재킹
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

# 위쪽 셀에 정의된 initialize_wave_serving_engine 함수 직접 호출
model = eng.initialize_wave_serving_engine(
    pytorch_model=model,
    mesh_shape=64,
    alpha=0.01,
    egregore_bridge_fn=eng.apply_gemma_residual_bridge,
    egregore_context=egregore_ctx,
)
model.eval()

# 4. 하이재킹된 모델 문장 생성 테스트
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
