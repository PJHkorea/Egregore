"""
====================================================================
[Architecture Integration Blueprint: Gemma + v5.4 + Replay Gate]
Decoupled meta-controller invoked externally by the upper inference/training
orchestration loop to determine sleep-time replay buffer retention without
contaminating the core v5.4 XLA computational graph.

[Usage Example]
    from CR_egregore_jax_test_v5_4_ventilation import apply_gemma_residual_bridge
    from experience_replay_gate import evaluate_experience_value

    def run_gemma_step(gemma_hidden, params, anchors, config, replay_buffer):
        # 1. Core Kernel Pass: Inject v5.1 topo-geometric residual in inference mode
        adapted_hidden, _, _, metrics = apply_gemma_residual_bridge(
            gemma_hidden, params, anchors, config, is_training=False
        )
        
        # 2. External Meta-Control: Evaluate replay retention priority from inference metrics
        should_save, surprise_score = evaluate_experience_value(metrics)
        
        if bool(should_save):
            # Enqueue high-value trajectory for offline sleep-time consolidation
            replay_buffer.push_async(gemma_hidden, float(surprise_score))
            
        return adapted_hidden
====================================================================
"""

# ========================================================================================
# [ARCHITECTURAL NOTES & SCALING TRADE-OFFS]
# ========================================================================================
# 1. Exact Percentile vs. Approximate Top-K (`jnp.percentile` vs. `jax.lax.approx_max_k`):
#    Currently uses standard `jnp.percentile(..., 90.0)` to guarantee 100% deterministic
#    thresholding and cross-backend parity across legacy NVIDIA GPUs (T4), TPU pods, and CPU.
#    For typical telemetry tensors (e.g., [B=4, T=1024, 1] -> 4,096 scalars), exact sorting
#    incurs negligible microsecond overhead.
# 2. Extreme Long-Context / Massive Batch Scaling (B >= 32, T >= 8192):
#    When scaling to massive batch-sequence products on TPU/Ampere+ clusters, `jnp.percentile`
#    can be swapped with `jax.lax.approx_max_k` (taking the minimum of top k = int(0.1 * T))
#    to eliminate full-array sorting latency and reduce XLA HLO graph size.
# ========================================================================================




import jax
import jax.numpy as jnp
from typing import Dict, Tuple


@jax.jit
def evaluate_experience_value(
    metrics: Dict[str, jax.Array],
    default_cos_center: float = 0.50,
    cos_bandwidth: float = 0.25,
    max_useful_transmission: float = 0.55,
    min_noise_transmission: float = 0.001,
    lock_in_threshold: float = 0.90,
    save_threshold: float = 0.25
) -> Tuple[jax.Array, jax.Array]:
    """
    Evaluates replay buffer retention priority from inference-time topo-geometric metrics.
    Computes token-level epistemic uncertainty and lock-in scores in FP32, then aggregates
    via the 90th percentile to prevent mean dilution across long sequences.
    """
    cos_fp32 = jnp.astype(metrics["cosine_similarity"], jnp.float32)
    trans_fp32 = jnp.astype(metrics["transmission_rate"], jnp.float32)

    # Align uncertainty center with dynamically learned gate threshold if available
    cos_center = jnp.mean(jnp.astype(metrics.get("learned_eta", default_cos_center), jnp.float32))

    # 1. Epistemic Boundary Proximity (Gaussian kernel centered at decision boundary)
    boundary_proximity = jnp.exp(-0.5 * jnp.square((cos_fp32 - cos_center) / cos_bandwidth))

    # 2. Effective Barrier Resistance (excludes OOD noise floor and trivial pass-through)
    is_above_noise_floor = (trans_fp32 > min_noise_transmission).astype(jnp.float32)
    is_below_trivial_ceiling = (trans_fp32 < max_useful_transmission).astype(jnp.float32)
    barrier_resistance = (1.0 - trans_fp32) * is_above_noise_floor * is_below_trivial_ceiling

    # 3. Directional Lock-In Alert (captures echo-chamber saturation for orthogonal ventilation)
    is_locked_in = (cos_fp32 > lock_in_threshold).astype(jnp.float32)

    # 4. Token-level surprise score & 90th-percentile sequence aggregation
    token_epistemic_value = boundary_proximity * barrier_resistance
    token_surprise_score = jnp.maximum(token_epistemic_value, is_locked_in * 0.85)

    aggregated_surprise_score = jnp.percentile(token_surprise_score, 90.0)
    should_save = aggregated_surprise_score > save_threshold

    return should_save, aggregated_surprise_score


def run_experience_replay_gate_unit_test() -> None:
    """
    Verifies branchless replay gate filtering across 6 diagnostic scenarios:
    epistemic boundary, global lock-in, OOD noise floor, trivial pass-through,
    routine baseline, and localized spike preservation under T=1024 sequence length.
    """
    print("=" * 88)
    print("[TEST] Egregore Experience Replay Gate Verification (6-Scenario Suite)")
    print("=" * 88)

    def _make_metrics(cos_val: float, trans_val: float, seq_len: int = 16) -> Dict[str, jax.Array]:
        return {
            "cosine_similarity": jnp.full((2, seq_len, 1), cos_val, dtype=jnp.bfloat16),
            "transmission_rate": jnp.full((2, seq_len, 1), trans_val, dtype=jnp.bfloat16),
        }

    # Scenarios 1–5: Uniform sequence baselines
    m_boundary = _make_metrics(cos_val=0.50, trans_val=0.30)
    m_lock_in = _make_metrics(cos_val=0.95, trans_val=0.80)
    m_noise = _make_metrics(cos_val=0.50, trans_val=0.0005)
    m_trivial = _make_metrics(cos_val=0.85, trans_val=0.90)
    m_routine = _make_metrics(cos_val=0.10, trans_val=0.40)

    # Scenario 6: Localized lock-in spike (12.5% tokens saturated at cos=0.96 inside T=1024 sequence)
    cos_sparse = jnp.full((2, 1024, 1), 0.10, dtype=jnp.bfloat16).at[:, :128, :].set(0.96)
    trans_sparse = jnp.full((2, 1024, 1), 0.40, dtype=jnp.bfloat16)
    m_localized_spike = {"cosine_similarity": cos_sparse, "transmission_rate": trans_sparse}

    scenarios = [
        ("1. Epistemic Boundary (cos=0.50, trans=0.3000)", *evaluate_experience_value(m_boundary), True),
        ("2. Global Lock-In     (cos=0.95, trans=0.8000)", *evaluate_experience_value(m_lock_in), True),
        ("3. OOD Noise Floor    (cos=0.50, trans=0.0005)", *evaluate_experience_value(m_noise), False),
        ("4. Trivial Trajectory (cos=0.85, trans=0.9000)", *evaluate_experience_value(m_trivial), False),
        ("5. Routine Baseline   (cos=0.10, trans=0.4000)", *evaluate_experience_value(m_routine), False),
        ("6. Sparse Spike T=1024(12.5% tokens cos=0.96) ", *evaluate_experience_value(m_localized_spike), True),
    ]

    for label, save_flag, score_val, expected in scenarios:
        clean_save = bool(save_flag.block_until_ready())
        clean_score = float(score_val.block_until_ready())
        decision = "SAVE" if clean_save else "DROP"
        print(f"{label} -> Score: {clean_score:.4f} | Decision: {decision} (Expected: {'SAVE' if expected else 'DROP'})")
        assert clean_save == expected, f"Assertion failed for scenario: {label}"

    print("-" * 88)
    print("[PASS] All 6 replay gate filtering and dilution-resistance assertions succeeded.")


if __name__ == "__main__":
    run_experience_replay_gate_unit_test()
