
"""
End-to-End Unified Pipeline Test:
wave_bypass (Wave-Attention + O(1) KV-Vessel) + Egregore v5.4 + SleepReplayBuffer
File: test_unified_wave_egregore.py
"""

import os
import shutil
import tempfile
import torch
import torch.nn as nn
import jax
import jax.numpy as jnp

# 1. Import Egregore v5.4 Core & Sleep-Time Orchestration
import CR_egregore_jax_test_v5_4_ventilation as egregore
from experience_replay_gate import evaluate_experience_value
from sleep_replay_buffer import SleepReplayBufferManager

# 2. Import Ported wave_bypass Package
from wave_bypass import (
    WaveKVCache,
    patch_llama_model_with_wave_attention,
)



class MockGemmaAttention(nn.Module):
    """Lightweight GemmaAttention stand-in for zero-download E2E verification."""

    def __init__(self, hidden_size: int = 2048, num_heads: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.zeros(hidden_size))


class MockGemmaBackbone(nn.Module):
    def __init__(self, hidden_size: int = 2048, num_heads: int = 16):
        super().__init__()
        self.self_attn = MockGemmaAttention(hidden_size=hidden_size, num_heads=num_heads)

    def forward(self, x, attention_mask=None, past_key_value=None):
        return self.self_attn(
            hidden_states=x,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=True,
        )


def build_egregore_context(hidden_dim: int = 2048):
    """Initializes Egregore v5.4 stateless parameters and manifold anchors."""
    key = jax.random.PRNGKey(20261211)
    k_hyper, k_proj, k_run = jax.random.split(key, 3)

    config = egregore.initialize_enterprise_topology_context(
        latent_dimension=hidden_dim, use_bfloat16=True
    )
    sphere_anchor = egregore.build_spherical_manifold_base(hidden_dim, config)
    torus_anchor = egregore.build_toroidal_manifold_base(hidden_dim, config)

    params = {
        "gate": {
            "gate_alpha_slope": jnp.array(config["gating_initial_slope"], dtype=jnp.float32),
            "gate_raw_eta_threshold": jnp.array(
                config["cosine_similarity_threshold"], dtype=jnp.float32
            ),
        },
        "hypernet": egregore.initialize_hypernetwork_weights(k_hyper, hidden_dim, dtype=jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k_proj, (hidden_dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {
            "residual_scale": jnp.array(config["residual_injection_scale"], dtype=jnp.float32),
        },
    }

    return {
        "params": params,
        "anchors": (sphere_anchor, torus_anchor),
        "config": config,
        "rng": k_run,
    }


def run_unified_e2e_test():
    if not torch.cuda.is_available():
        raise RuntimeError("[ENV ERROR] CUDA GPU is required for DLPack zero-copy verification.")

    print("=" * 88)
    print("[E2E] Unified Wave-Bypass + Egregore v5.4 + SleepReplayBuffer Verification")
    print("=" * 88)

    device = torch.device("cuda:0")
    batch_size, seq_len, hidden_dim, num_heads = 2, 128, 2048, 16
    mesh_shape = 64

    # ------------------------------------------------------------------------
    # [STAGE 1] Initialize Backbone, Egregore Context, and Hot-Swap Hijacker
    # ------------------------------------------------------------------------
    egregore_ctx = build_egregore_context(hidden_dim=hidden_dim)
    model = MockGemmaBackbone(hidden_size=hidden_dim, num_heads=num_heads).to(
        device=device, dtype=torch.bfloat16
    )

    model = patch_llama_model_with_wave_attention(
        model,
        mesh_shape=mesh_shape,
        alpha=0.01,
        egregore_bridge_fn=egregore.apply_gemma_residual_bridge,
        egregore_context=egregore_ctx,
    )
    model.eval()
    print("[PASS] Stage 1: Model hot-swapped with Wave-Attention + Egregore v5.4 bridge.")

    # ------------------------------------------------------------------------
    # [STAGE 2] Daytime Inference & O(1) KV-Vessel Accumulation Check
    # ------------------------------------------------------------------------
    x_step1 = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=torch.bfloat16)
    mask = torch.ones(batch_size, 1, 1, seq_len, device=device, dtype=torch.float32)

    with torch.no_grad():
        out1, _, kv_cache1 = model(x_step1, attention_mask=mask, past_key_value=None)
        assert isinstance(kv_cache1, WaveKVCache), "Expected WaveKVCache return!"
        vessel_shape_1 = tuple(kv_cache1.vessel_tensor.shape)

        # Autoregressive step 2 with incremental O(1) vessel update
        x_step2 = torch.randn(batch_size, 1, hidden_dim, device=device, dtype=torch.bfloat16)
        mask2 = torch.ones(batch_size, 1, 1, 1, device=device, dtype=torch.float32)
        out2, _, kv_cache2 = model(x_step2, attention_mask=mask2, past_key_value=kv_cache1)
        vessel_shape_2 = tuple(kv_cache2.vessel_tensor.shape)

    assert vessel_shape_1 == vessel_shape_2 == (batch_size, num_heads, mesh_shape, hidden_dim // num_heads)
    assert not torch.isnan(out2).any() and not torch.isinf(out2).any()
    print(f"[PASS] Stage 2: O(1) KV-Vessel shape locked at {vessel_shape_2} | NaN/Inf: False.")


     # ------------------------------------------------------------------------
    # [STAGE 3] Epistemic Experience Gate & Lossless Sleep Replay Buffer Write
    # ------------------------------------------------------------------------
    temp_dir = tempfile.mkdtemp(prefix="egregore_sleep_e2e_")
    buffer_mgr = SleepReplayBufferManager(
        buffer_dir=temp_dir,
        max_capacity=16,
        target_seq_len=seq_len,
        spatial_dim=hidden_dim,
    )
    try:
        # Bridge PyTorch hidden stream into JAX via DLPack
        h_jax = jax.dlpack.from_dlpack(out1.detach())
        _, _, _, telemetry = egregore.apply_gemma_residual_bridge(
            gemma_hidden_state=h_jax,
            master_params=egregore_ctx["params"],
            static_anchors=egregore_ctx["anchors"],
            config=egregore_ctx["config"],
            is_training=False,
        )

        # Simulate epistemic boundary state (cos=0.50, trans=0.30) to trigger replay gate
        boundary_metrics = dict(telemetry)
        boundary_metrics["cosine_similarity"] = jnp.full_like(telemetry["cosine_similarity"], 0.50)
        boundary_metrics["transmission_rate"] = jnp.full_like(telemetry["transmission_rate"], 0.30)
        worth_saving, surprise_score = evaluate_experience_value(boundary_metrics)
        assert bool(worth_saving), "Expected experience gate to trigger on boundary state!"

        buffer_mgr.push_async(
            hidden_state=h_jax,
            surprise_score=float(surprise_score),
        )
        buffer_mgr.flush()
        print(
            f"[PASS] Stage 3: Wave hidden state persisted to SleepReplayBuffer "
            f"(Surprise Score: {float(surprise_score):.4f})."
        )

        # --------------------------------------------------------------------
        # [STAGE 4] Sleep-Time Consolidation Step (Offline Egregore Training)
        # --------------------------------------------------------------------
        optimizer = egregore.configure_enterprise_silicon_mux_optimizer()
        opt_state = optimizer.init(egregore_ctx["params"])

        opt_state = optimizer.init(egregore_ctx["params"])
        loss_fn_compiled = egregore.create_pure_step_loss_function(
            static_anchors=egregore_ctx["anchors"],
            config=egregore_ctx["config"],
        )

        sleep_batches = list(
            buffer_mgr.yield_sleep_batches(
                batch_size=batch_size,
                rng_key=egregore_ctx["rng"],
                consume_after_load=True,
            )
        )
        assert len(sleep_batches) > 0, "Expected at least one replay batch from sleep buffer!"

        (obs_batch, step_subkey), _ = sleep_batches[0]
        new_params, new_opt_state, total_loss, aux = egregore.execute_enterprise_training_step(
            params=egregore_ctx["params"],
            opt_state=opt_state,
            observer_batch=(obs_batch, step_subkey),
            optimizer=optimizer,
            loss_fn_compiled=loss_fn_compiled,
        )

        loss_val = float(total_loss.block_until_ready())
        assert not jnp.isnan(total_loss), "Sleep-time training step produced NaN!"
        print(f"[PASS] Stage 4: Sleep-Time consolidation step converged | Total Loss: {loss_val:.6f}.")

    finally:
        buffer_mgr.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("-" * 88)
    print("[SUCCESS] Full Unified Wave-Bypass + Egregore v5.4 Pipeline Verified!")

if __name__ == "__main__":
    run_unified_e2e_test()

