"""
End-to-End Hybrid Layer-Wise Knowledge Distillation & VJP Alignment Verification
(HuggingFace Gemma-3-1B 5:1 Global-Layer Wave-Bypass + Egregore v5.4).
File: test_gemma3_1b_hybrid_distill.py
"""
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.15"

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from transformers import AutoTokenizer, AutoModelForCausalLM

import CR_egregore_jax_test_v5_4_ventilation as eng
from wave_bypass.wave_hijacker import initialize_wave_serving_engine


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolves decoder layers across Gemma-3-1B (text-only) and Gemma-3-4B/12B (multimodal)."""
    base_model = getattr(model, "language_model", model)
    inner_model = getattr(base_model, "model", base_model)
    if hasattr(inner_model, "language_model"):
        inner_model = inner_model.language_model
        inner_model = getattr(inner_model, "model", inner_model)
    return inner_model.layers


def run_gemma3_1b_hybrid_distill(total_steps: int = 480):
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "unsloth/gemma-3-1b-pt"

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

    load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=load_dtype, device_map=device
    )
    model.eval()

    text_cfg = getattr(model.config, "text_config", model.config)
    num_layers = text_cfg.num_hidden_layers
    global_layer_indices = list(range(5, num_layers, 6))  # 5:1 global layers [5, 11, 17, 23]
    decoder_layers = _get_decoder_layers(model)

    print("=" * 88)
    print("[STAGE 1] Caching Teacher Softmax Attention Outputs (5:1 Global Layers) to CPU RAM")
    print("=" * 88)

    teacher_cache = []
    for text in train_texts:
        batch = tokenizer(text, return_tensors="pt").to(device)
        layer_targets = []
        t_hooks = []

        def _capture_teacher(module, args, output):
            attn_out = output[0] if isinstance(output, tuple) else output
            layer_targets.append(attn_out.detach().cpu())

        for l_idx in global_layer_indices:
            t_hooks.append(
                decoder_layers[l_idx].self_attn.register_forward_hook(_capture_teacher)
            )

        with torch.no_grad():
            _ = model(input_ids=batch["input_ids"], use_cache=False)

        for h in t_hooks:
            h.remove()
        teacher_cache.append((batch["input_ids"], layer_targets))

    print(
        f"[PASS] Cached {len(teacher_cache)} sequences x {len(global_layer_indices)} global layers to CPU RAM.\n"
    )

    # Hot-swap 5:1 global attention layers with Wave-Attention + Egregore v5.4
    dim = text_cfg.num_attention_heads * getattr(
        text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads
    )
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(2026), 3)

    cfg = eng.initialize_enterprise_topology_context(dim, use_bfloat16=(device == "cuda"))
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
        target_layer_indices=global_layer_indices,
    )

    print("=" * 88)
    print("[STAGE 2] End-to-End PyTorch <-> JAX VJP & 1:1 Hybrid Layer Distillation")
    print("=" * 88)

    # Freeze backbone & enable gradient checkpointing BEFORE Pre-Check VJP probe
    orig_dtype = next(model.parameters()).dtype
    for param in model.parameters():
        param.requires_grad = False
    for l_idx in global_layer_indices:
        for param in decoder_layers[l_idx].self_attn.parameters():
            param.requires_grad = True

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    # 0. Pre-check: Verify VJP backward reaches first hijacked global layer (e.g., Layer 5)
    first_hijacked_idx = global_layer_indices[0]
    model.zero_grad(set_to_none=True)
    first_hijacked_attn = decoder_layers[first_hijacked_idx].self_attn
    is_hijacked = first_hijacked_attn.__class__.__name__ == "UniversalAttentionWaveHijacker"
    print(f"[PRE-CHECK] Layer {first_hijacked_idx} Hijacker Attached: {is_hijacked}")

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

    q_grad = first_hijacked_attn.q_proj.weight.grad
    assert q_grad is not None and not torch.isnan(q_grad).any(), f"VJP gradient failed at Layer {first_hijacked_idx}!"
    print(
        f"[PASS] Layer {first_hijacked_idx} q_proj VJP Gradient Verified -> "
        f"Exists: True | Max Grad: {q_grad.abs().max().item():.5f}\n"
    )
    model.zero_grad(set_to_none=True)

    # 1. Promote ONLY hijacked global layers & their norms (including Gemma-3 q_norm/k_norm) to FP32
    for param in model.parameters():
        param.requires_grad = False

    target_modules = ("q_proj", "v_proj", "o_proj", "q_norm", "k_norm")
    # Support both Gemma-3-1B ("model.layers.X.") and Gemma-3-4B/12B ("language_model.model.layers.X.")
    global_layer_tokens = tuple(f"layers.{idx}." for idx in global_layer_indices)
    o_proj_params = []
    base_params = []
    grad_hooks = []

    def _clean_grad_hook(grad):
        if grad is None:
            return None
        return torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

    def _is_target_submodule(mod_name: str) -> bool:
        return any(tok in mod_name for tok in global_layer_tokens) and (
            mod_name.endswith(target_modules) or "norm" in mod_name
        )

    for name, module in model.named_modules():
        if _is_target_submodule(name):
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
        if _is_target_submodule(name):
            fwd_hooks.append(module.register_forward_pre_hook(_to_fp32_in))
            fwd_hooks.append(module.register_forward_hook(_to_orig_out))

    # Register student attention hooks ONLY on hijacked global layers
    student_outputs = []

    def _capture_student(module, args, output):
        attn_out = output[0] if isinstance(output, tuple) else output
        student_outputs.append(attn_out)

    distill_hooks = []
    for l_idx in global_layer_indices:
        distill_hooks.append(decoder_layers[l_idx].self_attn.register_forward_hook(_capture_student))

    optimizer = torch.optim.AdamW(
        [
            {"params": o_proj_params, "lr": 6e-5},
            {"params": base_params, "lr": 2e-5},
        ],
        eps=1e-5,
        foreach=False,  # <--- 일괄 임시 버퍼 할당 방지 (테스트중 18 MB 부족)
    )

    warmup_steps = 30

    def _lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # 2. 480-step hybrid cosine distillation loop
    ce_history = []
    for step in range(total_steps):
        input_ids, teacher_targets = teacher_cache[step % len(teacher_cache)]
        student_outputs.clear()

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, use_cache=False)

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

    initial_ce_avg = sum(ce_history[:8]) / min(8, len(ce_history))
    final_ce_avg = sum(ce_history[-8:]) / min(8, len(ce_history))
    assert final_ce_avg < initial_ce_avg * 0.6, f"Insufficient CE drop: {initial_ce_avg:.4f} -> {final_ce_avg:.4f}"
    print(f"[PASS] {total_steps}-Step Hybrid Cosine Distillation Converged -> Avg CE: {initial_ce_avg:.4f} -> {final_ce_avg:.4f}")

    # 3. Restore original inference dtype and remove all hooks
    student_outputs.clear()
    for h in distill_hooks + fwd_hooks + grad_hooks:
        h.remove()
    for name, module in model.named_modules():
        if _is_target_submodule(name):
            module.to(orig_dtype)

    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    inputs = tokenizer("Explain the concept of differential geometry in simple terms:", return_tensors="pt").to(device)
    print(f"\n[AFTER DISTILLATION] Post-{total_steps}-Step Hybrid Generation:")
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
    run_gemma3_1b_hybrid_distill()

    
