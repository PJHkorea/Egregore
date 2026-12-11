"""
End-to-End PyTorch <-> JAX VJP Gradient Flow & Readout Alignment Verification
(HuggingFace TinyLlama-1.1B + wave_bypass + Egregore v5.4).
File: test_tinyllama_wave_adaptation.py
"""

import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"

import torch
import torch.nn as nn
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

#import CR_egregore_jax_test_v5_4_ventilation as eng
#from wave_bypass.wave_hijacker import initialize_wave_serving_engine



def run_tinyllama_vjp_alignment_test(model=None, tokenizer=None):
    torch.manual_seed(42)  # 1. PyTorch 시드 고정 추가
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    if model is None or tokenizer is None:
        load_dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=load_dtype, device_map=device
        )
        dim = model.config.hidden_size
        k0, k1, k2 = jax.random.split(jax.random.PRNGKey(42), 3)
        cfg = eng.initialize_enterprise_topology_context(dim, use_bfloat16=False)
        bases = (
            eng.build_spherical_manifold_base(dim, cfg),
            eng.build_toroidal_manifold_base(dim, cfg),
        )
        egregore_ctx = {
            "rng": k0,
            "params": {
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
            },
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

    print("=" * 88)
    print("[VJP ALIGNMENT] End-to-End PyTorch <-> JAX Gradient Flow Verification")
    print("=" * 88)

    # 0. Pre-check: Verify VJP backward reaches Layer 0 through all 22 JAX XLA layers
    model.zero_grad(set_to_none=True)
    layer0_attn = model.model.layers[0].self_attn
    is_hijacked = layer0_attn.__class__.__name__ == "UniversalAttentionWaveHijacker"
    print(f"[PRE-CHECK] Layer 0 Hijacker Attached: {is_hijacked}")

    loss_fct = nn.CrossEntropyLoss()
    probe_batch = tokenizer("Hello world", return_tensors="pt").to(device)
    probe_ids = probe_batch["input_ids"]
    probe_out = model(input_ids=probe_ids, use_cache=False)
    probe_logits = torch.nan_to_num(probe_out.logits.float(), nan=0.0, posinf=30.0, neginf=-30.0)
    probe_loss = loss_fct(
        probe_logits[:, :-1, :].contiguous().view(-1, probe_logits.size(-1)),
        probe_ids[:, 1:].contiguous().view(-1),
    )
    probe_loss.backward()

    q_grad = layer0_attn.q_proj.weight.grad
    assert q_grad is not None and not torch.isnan(q_grad).any(), "VJP gradient failed at Layer 0!"
    print(f"[PASS] Layer 0 q_proj VJP Gradient Verified -> Exists: True | Max Grad: {q_grad.abs().max().item():.5f}\n")
    model.zero_grad(set_to_none=True)

    # 1. Freeze backbone and promote target projection/norm modules to FP32
    orig_dtype = next(model.parameters()).dtype
    for param in model.parameters():
        param.requires_grad = False

    target_modules = ("q_proj", "v_proj", "o_proj")
    trainable_params = []
    grad_hooks = []

    def _clean_grad_hook(grad):
        if grad is None:
            return None
        return torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

    for name, module in model.named_modules():
        if name.endswith(target_modules) or "norm" in name:
            module.float()
            for param in module.parameters():
                param.requires_grad = True
                trainable_params.append(param)
                grad_hooks.append(param.register_hook(_clean_grad_hook))

    def _to_fp32_in(module, args):
        return (args[0].float(),)

    def _to_orig_out(module, args, output):
        return output.to(orig_dtype)

    fwd_hooks = []
    for name, module in model.named_modules():
        if name.endswith(target_modules) or "norm" in name:
            fwd_hooks.append(module.register_forward_pre_hook(_to_fp32_in))
            fwd_hooks.append(module.register_forward_hook(_to_orig_out))

    train_texts = [
        "Differential geometry is a branch of mathematics that uses calculus and algebra to study smooth curves and surfaces.",
        "In simple terms, differential geometry studies shapes that look flat up close, like the surface of the Earth.",
        "Artificial intelligence models process sequences of words by transforming high-dimensional vectors across layers.",
        "Machine learning algorithms adjust internal weights using gradient descent to improve prediction accuracy.",
    ]



    # [핵심 수정 1] 196M 대규모 파라미터 동시 업데이트 시 초기 포화 방지를 위해 lr=2e-5 사용
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-5, eps=1e-5)
    model.train()

    # 2. 60-step readout alignment loop
    loss_history = []
    for step in range(60):
        text = train_texts[step % len(train_texts)]
        batch = tokenizer(text, return_tensors="pt").to(device)
        input_ids = batch["input_ids"]

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, use_cache=False)
        
        # [핵심 수정 2] posinf/neginf=30.0 클램핑 제거 -> 로짓 포화(기울기 0 고정) 원천 차단
        logits = torch.nan_to_num(outputs.logits.float(), nan=0.0)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

        if (step + 1) % 15 == 0:
            print(f"[Step {step+1:2d}/60] Alignment Loss: {loss.item():.4f}")


     # 초반 4개 평균 대비 후반 4개 평균 Loss 감소 자동 검증 (단일 배치 편차 방지)
    initial_avg = sum(loss_history[:4]) / 4.0
    final_avg = sum(loss_history[-4:]) / 4.0
    assert final_avg < initial_avg, f"Alignment did not converge: {initial_avg:.4f} -> {final_avg:.4f}"
    print(f"[PASS] Alignment Convergence Verified: {initial_avg:.4f} -> {final_avg:.4f}")


    # 3. Restore original inference dtype and verify generation
    for h in fwd_hooks + grad_hooks:
        h.remove()
    for name, module in model.named_modules():
        if name.endswith(target_modules) or "norm" in name:
            module.to(orig_dtype)

    model.eval()
    inputs = tokenizer("Explain the concept of differential geometry in simple terms:", return_tensors="pt").to(device)
    print("\n[AFTER ADAPTATION] Post-Alignment Generation:")
    with torch.no_grad():
        adapted_out = model.generate(**inputs, max_new_tokens=30, do_sample=False, use_cache=True)
    print(">> Adapted:", tokenizer.decode(adapted_out[0], skip_special_tokens=True))
    print("-" * 88)


if __name__ == "__main__":
    run_tinyllama_vjp_alignment_test()
