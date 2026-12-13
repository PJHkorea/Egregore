!pip install -q -U transformers accelerate

import sys
import time
import torch
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

# 위쪽 셀에서 메모리에 로드된 현재 노트북 환경 참조
eng = sys.modules[__name__]

# 1. 공개 Gemma-2-2B 모델 로드 (무토큰 다운로드, D=2304, 26레이어, GQA)
MODEL_ID = "unsloth/gemma-2-2b"
print(f"[1/5] Loading {MODEL_ID} onto CUDA (T4 GPU) in bfloat16...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()

# 2. 하이재킹 전(순정 Softmax 모델) 기준 문장 생성
prompt = "Explain the concept of differential geometry in simple terms:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("\n[2/5] Baseline Inference (Original Gemma-2-2B Softmax Model)...")
with torch.no_grad():
    base_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
print(">> Original:", tokenizer.decode(base_out[0], skip_special_tokens=True))

# 3. Egregore v5.4 컨텍스트 초기화 & 홀수(Global) 레이어 선택 하이재킹
print("\n[3/5] Initializing Egregore v5.4 & Selective Global-Layer Hijacking...")
# 수정: 어텐션 내부 차원(8 * 256 = 2048)으로 일치시킴
dim = model.config.num_attention_heads * getattr(
    model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads
)
num_layers = model.config.num_hidden_layers  # 26
global_layer_indices = list(range(1, num_layers, 2))  # 홀수 인덱스 13개만 선택

k0, k1, k2 = jax.random.split(jax.random.PRNGKey(2026), 3)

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


# 새로 추가한 target_layer_indices 인자로 글로벌 레이어 13개만 핫스왑
model = eng.initialize_wave_serving_engine(
    pytorch_model=model,
    mesh_shape=64,
    alpha=0.01,
    egregore_bridge_fn=eng.apply_gemma_residual_bridge,
    egregore_context=egregore_ctx,
    target_layer_indices=global_layer_indices,
)

# 4. PyTorch <-> JAX VJP 역전파 브릿지 점검 (첫 번째 교체 레이어: Layer 1)
print("\n[4/5] Verifying End-to-End PyTorch <-> JAX VJP Gradient Flow (Layer 1)...")
for p in model.parameters():
    p.requires_grad = False
for l_idx in global_layer_indices:
    for p in model.model.layers[l_idx].self_attn.parameters():
        p.requires_grad = True


model.train()
model.zero_grad(set_to_none=True)
dummy_ids = torch.randint(10, 1000, (1, 70), device="cuda")  # T=70 (64 청크 경계 돌파)
loss = model(input_ids=dummy_ids, labels=dummy_ids).loss
loss.backward()


l1_grad = model.model.layers[1].self_attn.q_proj.weight.grad
assert l1_grad is not None and not torch.isnan(l1_grad).any(), "VJP Gradient Failed!"
print(f"[PASS] Layer 1 q_proj VJP Gradient Verified -> Exists: True | Max Grad: {l1_grad.abs().max().item():.5f}")
model.zero_grad(set_to_none=True)
model.eval()

# 5. 하이브리드(13 Local Softmax + 13 Global Wave-Bypass) 문장 생성 및 O(1) 캐시 확인
print("\n[5/5] Hybrid Hijacked Inference (Wave-Bypass + Egregore v5.4)...")
t0 = time.perf_counter()
with torch.no_grad():
    hijacked_out = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=False,
        use_cache=True,
    )
elapsed = time.perf_counter() - t0

vessel = model.model.layers[1].self_attn._internal_wave_cache.vessel_tensor
print(f"[PASS] Layer 1 O(1) KV-Vessel Shape: {tuple(vessel.shape)}")
print(f">> Hijacked ({elapsed:.2f}s):", tokenizer.decode(hijacked_out[0], skip_special_tokens=True))
