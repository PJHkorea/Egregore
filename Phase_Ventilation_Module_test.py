"""
====================================================================
[Standalone Unit Verification & Reference Module]
Branchless Gram-Schmidt orthogonal phase ventilation and lock-in detector.

NOTE: This module has been integrated into the core v5.1 engine
(`CR_egregore_jax_test_v5_1_ventilation.py`, Stage 6.5).
This standalone file is preserved for isolated unit verification
and architecture reference.
====================================================================
"""

import jax
import jax.numpy as jnp
from typing import Dict, Any, Tuple, Optional

@jax.jit(static_argnames=("config", "is_training"))
def execute_orthogonal_phase_ventilation(
    current_latent: jax.Array,
    dominant_anchor: jax.Array,
    cos_sim: jax.Array,
    rng_key: Optional[jax.Array],
    config: Dict[str, Any],
    is_training: bool = True
) -> Tuple[jax.Array, jax.Array]:
    """
    Detects directional phase lock-in (cosine saturation) without runtime branching
    and injects Gram-Schmidt orthogonal exploration perturbations.
    Promotes internal projections to FP32 for precision safety under bfloat16
    and strips noise generation via compile-time dead-code elimination during inference.
    """
    # 0. Unpack static configuration constants and target precision
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    lock_in_threshold = config.get("echo_chamber_cos_threshold", 0.92)
    ventilation_slope = config.get("ventilation_gating_slope", 15.0)
    max_ventilation_bound = config.get("orthogonal_perturbation_bound", 0.08)

    target_axis = -1
    input_dtype = current_latent.dtype

    # 1. Branchless lock-in detector (computed in both training and inference for telemetry)
    cos_fp32 = jnp.astype(cos_sim, jnp.float32)
    lock_in_deviation = cos_fp32 - lock_in_threshold
    lock_in_gate = jax.nn.sigmoid(ventilation_slope * lock_in_deviation)

    # Compile-time inference bypass: zero overhead when is_training=False or rng_key is None
    if (not is_training) or (rng_key is None):
        return current_latent, jnp.astype(lock_in_gate, input_dtype)

    # 2. Gram-Schmidt orthogonal vector derivation (executed in FP32 to guarantee orthogonality)
    raw_noise = jax.random.normal(rng_key, shape=current_latent.shape, dtype=jnp.float32)
    dominant_fp32 = jnp.astype(dominant_anchor, jnp.float32)

    # Normalize dominant manifold direction to unit length
    anchor_norm = jnp.linalg.norm(dominant_fp32, axis=target_axis, keepdims=True)
    unit_dominant = dominant_fp32 / (anchor_norm + safety_eps)

    # Subtract parallel projection component to isolate pure 90-degree orthogonal residual
    projection_coeff = jnp.sum(raw_noise * unit_dominant, axis=target_axis, keepdims=True)
    orthogonal_vector = raw_noise - (projection_coeff * unit_dominant)

    # L2-normalize the orthogonal exploration vector
    ortho_norm = jnp.linalg.norm(orthogonal_vector, axis=target_axis, keepdims=True)
    unit_orthogonal = orthogonal_vector / (ortho_norm + safety_eps)

    # 3. Inject gated orthogonal perturbation (final L2 normalization deferred to master Stage 7)
    ventilation_injection = lock_in_gate * max_ventilation_bound * unit_orthogonal
    ventilated_latent_fp32 = jnp.astype(current_latent, jnp.float32) + ventilation_injection

    return jnp.astype(ventilated_latent_fp32, input_dtype), jnp.astype(lock_in_gate, input_dtype)

# ====================================================================
# [Standalone Unit Test: Gram-Schmidt Orthogonality & Lock-In Gating]
# ====================================================================
def run_orthogonal_phase_ventilation_unit_test() -> None:
    """
    Verifies lock-in gate selectivity, Gram-Schmidt 90-degree orthogonality,
    bfloat16 precision tolerances, and zero-overhead compile-time inference bypass.
    """
    print("=" * 88)
    print("[TEST] Egregore Orthogonal Phase Ventilation Verification (v5.1 Compatible)")
    print("=" * 88)

    # 1. Lightweight hashable configuration context for static JIT tracing
    class _TestConfig(dict):
        def __hash__(self):
            return hash(tuple(sorted(self.items())))

    config = _TestConfig({
        "backpropagation_safety_epsilon": 1e-7,
        "echo_chamber_cos_threshold": 0.92,
        "ventilation_gating_slope": 15.0,
        "orthogonal_perturbation_bound": 0.08
    })

    rng_key = jax.random.PRNGKey(42)
    batch_size, seq_len, dim = 2, 16, 2048
    target_dtype = jnp.bfloat16

    # 2. Generate 3D sequence test tensors matching Gemma hidden-state specs (bfloat16)
    k1, k2 = jax.random.split(rng_key)
    dominant_anchor = jax.random.normal(k1, (batch_size, seq_len, dim), dtype=target_dtype)
    current_latent = dominant_anchor + (
        jax.random.normal(k2, (batch_size, seq_len, dim), dtype=target_dtype) * 0.01
    )

    # Case A: Dispersed baseline (cos=0.50) vs. Case B: Echo-chamber lock-in (cos=0.99)
    cos_normal = jnp.full((batch_size, seq_len, 1), 0.50, dtype=target_dtype)
    cos_lock_in = jnp.full((batch_size, seq_len, 1), 0.99, dtype=target_dtype)

    # 3. Execute training-mode passes across both regimes
    out_normal, gate_normal = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_normal, rng_key, config, is_training=True
    )
    out_lock_in, gate_lock_in = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_lock_in, rng_key, config, is_training=True
    )

    # 4. Verify mathematical orthogonality (abs cosine similarity -> 0.0) in FP32
    injected_delta = jnp.astype(out_lock_in, jnp.float32) - jnp.astype(current_latent, jnp.float32)
    anchor_fp32 = jnp.astype(dominant_anchor, jnp.float32)

    dot_prod = jnp.sum(injected_delta * anchor_fp32, axis=-1)
    norms = (jnp.linalg.norm(injected_delta, axis=-1) * jnp.linalg.norm(anchor_fp32, axis=-1)) + 1e-7
    orthogonality_cos_sim = float(jnp.mean(jnp.abs(dot_prod / norms)))

    # 5. Verify zero-mutation inference bypass (is_training=False)
    out_inference, _ = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_lock_in, rng_key, config, is_training=False
    )
    inference_diff = float(
        jnp.max(
            jnp.abs(jnp.astype(out_inference, jnp.float32) - jnp.astype(current_latent, jnp.float32))
        )
    )

    # 6. Host synchronization and diagnostic assertions
    mean_gate_normal = float(jnp.mean(gate_normal).block_until_ready())
    mean_gate_lock_in = float(jnp.mean(gate_lock_in).block_until_ready())

    print(f"1. [Gate Selectivity]  Dispersed (cos=0.50): {mean_gate_normal:.5f} | Lock-In (cos=0.99): {mean_gate_lock_in:.5f}")
    print(f"2. [Orthogonality]     Residual-to-Anchor abs(cos_sim) (0.0 = 90 deg): {orthogonality_cos_sim:.6f}")
    print(f"3. [Inference Bypass]  Max tensor delta under is_training=False: {inference_diff:.6f}")
    print("-" * 88)

    assert mean_gate_normal < 0.01, f"Gate opened prematurely under dispersed state: {mean_gate_normal}"
    assert mean_gate_lock_in > 0.70, f"Gate failed to open sufficiently under lock-in: {mean_gate_lock_in}"
    # Tolerance set to 2e-2 to account for bfloat16 7-bit mantissa quantization rounding (~0.01)
    assert orthogonality_cos_sim < 2e-2, f"Orthogonality error exceeded tolerance: {orthogonality_cos_sim}"
    assert inference_diff == 0.0, f"Inference bypass mutated input tensor: {inference_diff}"

    print("[PASS] Orthogonal phase ventilation unit verification succeeded.")


if __name__ == "__main__":
    run_orthogonal_phase_ventilation_unit_test()



# ====================================================================
# [Integration Status: Merged into CR_egregore_jax_test_v5_1_ventilation.py]
# - Context keys added to `initialize_enterprise_topology_context()`:
#     "echo_chamber_cos_threshold": 0.92
#     "ventilation_gating_slope": 15.0
#     "orthogonal_perturbation_bound": 0.08
# - Invoked at Stage 6.5 inside `execute_production_energy_parity_layer()`
#   prior to final L2 energy-conservation normalization.
# - Telemetry exposed via `metrics["lock_in_gate"]`.
# ====================================================================


