!pip install -q -U transformers accelerate

import sys
import time
import torch
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

# 위쪽 셀에서 메모리에 로드된 현재 노트북 환경 참조
eng = sys.modules[__name__]

# 1. 무료/무토큰 Gemma-3 아키텍처 모델 로드 (4B 테스트 시 "unsloth/gemma-3-4b-pt"로 변경)
MODEL_ID = "unsloth/gemma-3-1b-pt"
print(f"[1/4] Loading {MODEL_ID} onto CUDA (T4 GPU)...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Gemma-3는 가중치 범위가 넓어 T4(FP16) 오버플로우 방지를 위해 bfloat16(에뮬레이션) 또는 float32 권장
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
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

# 3. Egregore v5.4 컨텍스트 초기화 및 5:1 글로벌 레이어 선택적 하이재킹
print("\n[3/4] Initializing Egregore v5.4 & Hot-Swapping Gemma-3 Global Attention Layers...")
text_cfg = getattr(model.config, "text_config", model.config)
num_layers = text_cfg.num_hidden_layers
dim = text_cfg.num_attention_heads * getattr(
    text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads
)  # gemma-3-1b: 4 * 256 = 1024 / gemma-3-4b: 8 * 256 = 2048
global_layer_indices = list(range(5, num_layers, 6))  # 5:1 주기 글로벌 레이어 [5, 11, 17, 23]

k0, k1, k2 = jax.random.split(jax.random.PRNGKey(42), 3)

cfg = eng.initialize_enterprise_topology_context(dim, use_bfloat16=True)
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

# 위쪽 셀에 정의된 initialize_wave_serving_engine 함수 호출 (target_layer_indices 전달)
model = eng.initialize_wave_serving_engine(
    pytorch_model=model,
    mesh_shape=64,
    alpha=0.01,
    egregore_bridge_fn=eng.apply_gemma_residual_bridge,
    egregore_context=egregore_ctx,
    target_layer_indices=global_layer_indices,
)
model.eval()

# 4. 하이재킹된 모델 문장 생성 테스트
print("\n[4/4] Hijacked Inference (Gemma-3 5:1 Wave-Bypass + Egregore v5.4)...")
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
