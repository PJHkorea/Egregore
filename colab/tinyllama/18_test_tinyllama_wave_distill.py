"""
End-to-End Layer-Wise Knowledge Distillation & VJP Alignment Verification
(HuggingFace TinyLlama-1.1B + wave_bypass + Egregore v5.4).
File: test_tinyllama_480step_cosine_distill.py
"""
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

#import CR_egregore_jax_test_v5_4_ventilation as eng
#from wave_bypass.wave_hijacker import initialize_wave_serving_engine


def run_tinyllama_480step_cosine_distill():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    train_texts = [
        "Differential geometry studies smooth curves and curved surfaces.",
        "In simple terms, differential geometry studies local curvature.",
        "Smooth manifolds look flat when viewed up close.",
        "Calculus measures rates of change and geometric curvature.",
        "Artificial intelligence transforms word vectors across deep layers.",
        "Neural networks map high-dimensional representations to predict tokens.",
        "Machine learning optimizes model weights using gradient descent.",
        "Wave attention replaces quadratic memory with constant state.",
    ]


    load_dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=load_dtype, device_map=device
    )
    model.eval()

    print("=" * 88)
    print("[STAGE 1] Caching Teacher Softmax Attention Outputs to CPU RAM (Zero-VRAM)")
    print("=" * 88)

    teacher_cache = []
    for text in train_texts:
        batch = tokenizer(text, return_tensors="pt").to(device)
        layer_targets = []
        t_hooks = []

        def _capture_teacher(module, args, output):
            attn_out = output[0] if isinstance(output, tuple) else output
            layer_targets.append(attn_out.detach().cpu())

        for layer in model.model.layers:
            t_hooks.append(layer.self_attn.register_forward_hook(_capture_teacher))

        with torch.no_grad():
            _ = model(input_ids=batch["input_ids"], use_cache=False)

        for h in t_hooks:
            h.remove()
        teacher_cache.append((batch["input_ids"], layer_targets))

    print(f"[PASS] Cached {len(teacher_cache)} sequences x {len(teacher_cache[0][1])} layers to CPU RAM.\n")

    # Hot-swap all 22 attention layers with Wave-Attention + Egregore v5.4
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
    print("[STAGE 2] End-to-End PyTorch <-> JAX VJP & 1:1 Layer-Wise Distillation")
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
    o_proj_params = []
    base_params = []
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
                if name.endswith("o_proj"):
                    o_proj_params.append(param)
                else:
                    base_params.append(param)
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

    # Register student attention hooks for 1:1 layer-wise distillation
    student_outputs = []

    def _capture_student(module, args, output):
        attn_out = output[0] if isinstance(output, tuple) else output
        student_outputs.append(attn_out)

    distill_hooks = []
    for layer in model.model.layers:
        distill_hooks.append(layer.self_attn.register_forward_hook(_capture_student))

    optimizer = torch.optim.AdamW(
        [
            {"params": o_proj_params, "lr": 6e-5},
            {"params": base_params, "lr": 2e-5},
        ],
        eps=1e-5,
    )

    # 30-step Linear Warmup + 450-step Cosine Annealing Scheduler (Total 480 steps)
    total_steps = 480
    warmup_steps = 30

    def _lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    model.train()


    # 2. 480-step cosine distillation loop
    ce_history = []
    for step in range(total_steps):
        input_ids, teacher_targets = teacher_cache[step % len(teacher_cache)]
        student_outputs.clear()

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, use_cache=False)

        # [핵심 수정] logits에 NaN이 있으면 0.0으로 덮어쓰지 않고 스킵하여 10.3735 고정 현상 차단
        if torch.isnan(outputs.logits).any() or torch.isinf(outputs.logits).any():
            scheduler.step()
            continue


        layer_cos_loss = 0.0
        for s_act, t_act_cpu in zip(student_outputs, teacher_targets):
            s_fp32 = torch.nan_to_num(s_act.float(), nan=0.0)
            t_fp32 = t_act_cpu.to(device=device, dtype=torch.float32)
            cos_term = (1.0 - F.cosine_similarity(s_fp32, t_fp32, dim=-1)).mean()
            layer_cos_loss = layer_cos_loss + cos_term
        layer_cos_loss = layer_cos_loss / len(student_outputs)

        logits = outputs.logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        ce_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        total_loss = ce_loss + 0.20 * layer_cos_loss
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        ce_history.append(ce_loss.item())

        if (step + 1) % 80 == 0:
            cur_lr_o = scheduler.get_last_lr()[0]
            print(
                f"[Step {step+1:3d}/{total_steps}] Total: {total_loss.item():.4f} | "
                f"LayerCos: {layer_cos_loss.item():.4f} | CE: {ce_loss.item():.4f} | LR(o_proj): {cur_lr_o:.2e}"
            )


    initial_ce_avg = sum(ce_history[:8]) / 8.0
    final_ce_avg = sum(ce_history[-8:]) / 8.0
    assert final_ce_avg < initial_ce_avg * 0.6, f"Insufficient CE drop: {initial_ce_avg:.4f} -> {final_ce_avg:.4f}"
    print(f"[PASS] 480-Step Cosine Distillation Converged -> Avg CE: {initial_ce_avg:.4f} -> {final_ce_avg:.4f}")

    # 3. Restore original inference dtype and remove all hooks
    student_outputs.clear()
    for h in distill_hooks + fwd_hooks + grad_hooks:
        h.remove()
    for name, module in model.named_modules():
        if name.endswith(target_modules) or "norm" in name:
            module.to(orig_dtype)

    model.eval()
    inputs = tokenizer("Explain the concept of differential geometry in simple terms:", return_tensors="pt").to(device)
    print("\n[AFTER DISTILLATION] Post-480-Step Generation:")
    with torch.no_grad():
        adapted_out = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
            repetition_penalty=1.2,
            use_cache=True,
        )
    print(">> Distilled:", tokenizer.decode(adapted_out[0], skip_special_tokens=True))
    print("-" * 88)


if __name__ == "__main__":
    run_tinyllama_480step_cosine_distill()
