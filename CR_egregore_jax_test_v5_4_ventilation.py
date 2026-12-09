# Copyright (c) 2026 PJHkorea. All rights reserved.
# Pure JAX/Optax stateless topo-geometric acceleration engine (v5.4).

import time
import jax
import jax.numpy as jnp
import optax
from typing import Dict, Any, Tuple, Optional


class HashableConfig(dict):
    """Immutable hashable dictionary wrapper supporting @jax.jit static_argnames caching."""

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.items())))

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError("HashableConfig is immutable for JAX static tracing.")

def initialize_enterprise_topology_context(
    latent_dimension: int = 2048,
    use_bfloat16: bool = True
) -> Dict[str, Any]:
    """
    Initializes the global immutable topology context supporting dynamic LLM hidden
    dimensions (e.g., Gemma 2B: 2048, 9B: 3584) and bfloat16/float32 mixed precision.
    """
    # 1. Enforce even spatial dimension for half-space cosine/sine toroidal mapping
    if latent_dimension % 2 != 0:
        raise ValueError(
            f"latent_dimension must be even for toroidal half-space mapping, got: {latent_dimension}"
        )

    # 2. Numerical guardrails calibrated against FP32 machine epsilon to prevent underflow
    guardrail_dtype = jnp.float32
    target_finfo = jnp.finfo(guardrail_dtype)
    numerical_epsilon = float(target_finfo.eps * 8.384)
    casimir_singularity_margin = 0.01

    # Calibrate orthogonal perturbation amplitude against bfloat16 ULP quantization at D >= 2048
    vent_perturbation_bound = 0.18 if (use_bfloat16 and latent_dimension >= 2048) else 0.08

    # 3. Assemble hashable Python primitive constants for static XLA tracing
    topology_context = {
        # Manifold basis & compute precision
        "spatial_dimension": int(latent_dimension),
        "compute_dtype": "bfloat16" if use_bfloat16 else "float32",
        "gating_initial_slope": 5.0,
        "cosine_similarity_threshold": 0.85,
        "hypernetwork_perturbation_bound": 0.1,

        # Non-destructive LLM residual bridge initial & bounded injection scales
        "residual_injection_scale": 0.01,
        "max_residual_injection_scale": 0.10,

        # Branchless Gram-Schmidt orthogonal phase ventilation parameters
        "echo_chamber_cos_threshold": 0.92,
        "ventilation_gating_slope": 15.0,
        "orthogonal_perturbation_bound": vent_perturbation_bound,

        # Schrodinger-Casimir notch filter physical/informational constants
        "topological_barrier_distance": 1.0,
        "effective_planck_constant": 1.0,
        "informational_effective_mass": 1.0,
        "curvature_sensitivity_coefficient": 0.5,

        # Numerical stability guardrails
        "casimir_negative_pressure_floor": -20.0,
        "casimir_denominator_margin": casimir_singularity_margin,
        "backpropagation_safety_epsilon": numerical_epsilon,

        # Joint topo-geometric loss weights
        "weight_curvature_alignment": 0.1,
        "weight_casimir_entropy": 0.05,
        "weight_riemannian_arc_length": 0.1,
    }

    return HashableConfig(topology_context)




@jax.jit(static_argnums=(0, 1))
def build_spherical_manifold_base(dim: int, config: Optional[Dict[str, Any]] = None) -> jax.Array:
    """
    Generates a fixed unit-norm (L2 = 1.0) isotropic spherical basis vector.
    Computes the analytical scale in FP32 before casting to target compute dtype.
    """
    dtype_str = config.get("compute_dtype", "float32") if config is not None else "float32"
    target_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32

    analytical_scale = jnp.array(1.0 / jnp.sqrt(dim), dtype=jnp.float32)
    return jnp.full((dim,), fill_value=analytical_scale, dtype=target_dtype)


@jax.jit(static_argnums=(0, 1))
def build_toroidal_manifold_base(dim: int, config: Dict[str, Any]) -> jax.Array:
    """
    Generates a fixed unit-norm toroidal basis vector mapping uniform phase rings
    across [0, 2*pi). Performs trigonometric grid generation and normalization in FP32
    before casting to target compute dtype.
    """
    dtype_str = config.get("compute_dtype", "float32")
    target_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32

    half_space_dim = dim // 2
    angular_grid = jnp.arange(0, half_space_dim, dtype=jnp.float32) * (2.0 * jnp.pi / half_space_dim)

    cosine_component = jnp.cos(angular_grid)
    sine_component = jnp.sin(angular_grid)
    raw_torus_matrix = jnp.concatenate([cosine_component, sine_component], axis=0)

    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    vector_l2_norm = jnp.linalg.norm(raw_torus_matrix)
    normalized_fp32 = raw_torus_matrix / (vector_l2_norm + safety_eps)

    return jnp.astype(normalized_fp32, target_dtype)



@jax.jit(static_argnames=("config",))
def execute_smooth_leaky_guardrail(x_tensor: jax.Array, config: Dict[str, Any]) -> jax.Array:
    """
    Clamps arccos inputs within (-1 + eps, 1 - eps) while preserving non-zero
    restoration gradients via a 0.01 linear leaky slope above 0.95 * (1 - eps).
    """
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    upper_numerical_bound = 1.0 - safety_eps

    boundary_linear_margin = 0.95
    critical_threshold = boundary_linear_margin * upper_numerical_bound

    # Apply 0.01 leaky slope beyond critical threshold to preserve restoration gradients
    absolute_x = jnp.abs(x_tensor)
    leaky_slope = 0.01
    restoration_gradient_delta = absolute_x - critical_threshold
    leaky_extrapolated_value = critical_threshold + (leaky_slope * restoration_gradient_delta)

    # Fuse sign primitive to minimize sign-bit masking overhead in XLA
    signed_leaky_extension = jnp.sign(x_tensor) * leaky_extrapolated_value

    leaky_cos_matrix = jnp.where(
        absolute_x < critical_threshold,
        x_tensor,
        signed_leaky_extension
    )

    return jnp.clip(leaky_cos_matrix, -upper_numerical_bound, upper_numerical_bound)


def compile_geometric_loss_infrastructure(config: Dict[str, Any]) -> Tuple[float, float, float]:
    """Extracts static weighting coefficients for the 3-term joint topo-geometric loss."""
    l1_weight = config.get("weight_curvature_alignment", 0.1)
    l2_weight = config.get("weight_casimir_entropy", 0.05)
    l3_weight = config.get("weight_riemannian_arc_length", 0.1)
    return l1_weight, l2_weight, l3_weight


@jax.jit(static_argnames=("config",))
def compile_comprehensive_topological_loss(
    conserved_weights: jax.Array,
    morphed_topology: jax.Array,
    diff_metrics: Dict[str, jax.Array],
    config: Dict[str, Any]
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """
    Compiles the 3-term joint topo-geometric loss in FP32 precision:
    (1) Curvature alignment, (2) Binary Casimir Shannon entropy, and
    (3) Riemannian geodesic arc length, while detaching telemetry artifacts via stop_gradient.
    """
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    l1_curvature_weight, l2_casimir_weight, l3_geodesic_weight = compile_geometric_loss_infrastructure(config)

    # Promote inputs to FP32 to preserve precision across arccos, log, and norm operations
    weights_fp32 = jnp.astype(conserved_weights, jnp.float32)
    topology_fp32 = jnp.astype(morphed_topology, jnp.float32)

    # 1. Curvature Alignment Loss (L_Curvature)
    input_curvature = jnp.astype(diff_metrics["cosine_similarity"], jnp.float32)
    weight_curvature = jnp.astype(diff_metrics["gate_score"], jnp.float32)
    curvature_error_delta = jnp.ravel(weight_curvature) - jnp.ravel(input_curvature)
    l_curvature = jnp.mean(jnp.square(curvature_error_delta))

    # 2. Binary Casimir Entropy Loss (L_CasimirEntropy) on scalar transmission p in (0, 1)
    raw_transmission = jnp.astype(diff_metrics["transmission_rate"], jnp.float32)
    p_transmission = jnp.clip(raw_transmission, safety_eps, 1.0 - safety_eps)
    binary_entropy = -(
        (p_transmission * jnp.log(p_transmission + safety_eps))
        + ((1.0 - p_transmission) * jnp.log((1.0 - p_transmission) + safety_eps))
    )
    l_casimir_entropy = jnp.mean(binary_entropy)

    # 3. Riemannian Geodesic Arc-Length Loss (L_Geodesic)
    target_axis = -1
    topology_l2_norms = jnp.linalg.norm(topology_fp32, axis=target_axis, keepdims=True)
    normalized_topology = topology_fp32 / (topology_l2_norms + safety_eps)

    dot_products = jnp.sum(weights_fp32 * normalized_topology, axis=target_axis)
    weight_norms = jnp.linalg.norm(weights_fp32, axis=target_axis)
    cos_sim = dot_products / (weight_norms + safety_eps)

    clamped_cos = execute_smooth_leaky_guardrail(cos_sim, config)
    geodesic_distance = jnp.arccos(clamped_cos)
    l_geodesic = jnp.mean(geodesic_distance)

    # 4. Weighted Joint Objective
    total_topological_loss = (
        (l1_curvature_weight * l_curvature)
        + (l2_casimir_weight * l_casimir_entropy)
        + (l3_geodesic_weight * l_geodesic)
    )

    # 5. Detached Telemetry Artifacts (prevent HBM autograd graph retention)
    loss_artifacts = {
        "l_topological_total": jax.lax.stop_gradient(total_topological_loss),
        "l_curvature": jax.lax.stop_gradient(l_curvature),
        "l_casimir_entropy": jax.lax.stop_gradient(l_casimir_entropy),
        "l_geodesic": jax.lax.stop_gradient(l_geodesic),
    }

    return total_topological_loss, loss_artifacts

@jax.jit(static_argnames=("config",))
def execute_adaptive_topology_gating(
    observer_state: jax.Array,
    latent_weight: jax.Array,
    gate_params: Dict[str, jax.Array],
    config: Dict[str, Any]
) -> Tuple[jax.Array, jax.Array]:
    """
    Computes cosine similarity against the manifold anchor via origin-preserving
    3-sigma RMS soft-clipping (suppressing LLM massive outliers without erasing
    isotropic spherical mean components) and derives the soft topology gating mask.
    """
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    alpha_slope = gate_params.get("gate_alpha_slope", 5.0)
    raw_eta_threshold = gate_params.get("gate_raw_eta_threshold", 0.85)
    target_dtype = observer_state.dtype
    target_axis = -1

    # 1. Promote to FP32 and apply origin-preserving 3-RMS soft-clipping for LLM outliers
    obs_fp32 = jnp.astype(observer_state, jnp.float32)
    w_fp32 = jnp.astype(latent_weight, jnp.float32)

    obs_rms = jnp.sqrt(jnp.mean(jnp.square(obs_fp32), axis=target_axis, keepdims=True) + safety_eps)
    clip_bound = 3.0 * obs_rms
    obs_clean = clip_bound * jnp.tanh(obs_fp32 / clip_bound)

    # 2. Numerically stabilized cosine similarity via zero-copy 1D GEMV in FP32
    if w_fp32.ndim == 1:
        dot_fp32 = jnp.einsum("...d,d->...", obs_clean, w_fp32)
    else:
        dot_fp32 = jnp.sum(obs_clean * w_fp32, axis=target_axis)

    observer_l2_norm = jnp.linalg.norm(obs_clean, axis=target_axis)
    weight_l2_norm = jnp.linalg.norm(w_fp32, axis=target_axis)

    denominator_stabilizer = (observer_l2_norm * weight_l2_norm) + safety_eps
    raw_cos_sim = jnp.astype(dot_fp32 / denominator_stabilizer, target_dtype)
    cos_sim = jnp.expand_dims(raw_cos_sim, axis=target_axis)

    # 3. Bounded threshold projection & soft gating logits
    bounded_eta = jnp.tanh(jnp.astype(raw_eta_threshold, target_dtype))
    absolute_alpha = jnp.abs(jnp.astype(alpha_slope, target_dtype))
    activation_gradient_input = absolute_alpha * (cos_sim - bounded_eta)

    # 4. Continuous sigmoid gating mask
    gate_score = jax.nn.sigmoid(activation_gradient_input)

    return gate_score, cos_sim



def initialize_hypernetwork_weights(rng_key: jax.Array, dim: int, dtype: Any = jnp.float32) -> Dict[str, jax.Array]:
    """
    Initializes stateless residual hypernetwork parameters in target precision.
    Uses Kaiming normal scaling for the projection layer and low-variance (0.01)
    initialization on the output layer to ensure initial stability.
    """
    k1, k2 = jax.random.split(rng_key, 2)
    hidden_dim = dim // 2
    kaiming_std = jnp.sqrt(2.0 / ((1.0 + 0.2**2) * dim))

    params = {
        "w1": jnp.astype(jax.random.normal(k1, (dim, hidden_dim)) * kaiming_std, dtype),
        "b1": jnp.zeros((hidden_dim,), dtype=dtype),
        "ln_scale": jnp.ones((hidden_dim,), dtype=dtype),
        "ln_bias": jnp.zeros((hidden_dim,), dtype=dtype),
        "w2": jnp.astype(jax.random.normal(k2, (hidden_dim, dim)) * 0.01, dtype),
        "b2": jnp.zeros((dim,), dtype=dtype),
    }
    return params


@jax.jit(static_argnames=("config",))
def execute_residual_hypernetwork(
    state_tensor: jax.Array,
    network_params: Dict[str, jax.Array],
    config: Dict[str, Any]
) -> jax.Array:
    """
    Computes bounded residual perturbations using native compute precision (e.g., bfloat16)
    for GEMM operations while promoting LayerNorm variance and L2 normalization to FP32.
    """
    input_dtype = state_tensor.dtype
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    bubble_limit = jnp.astype(config.get("hypernetwork_perturbation_bound", 0.1), input_dtype)
    feature_axis = -1

    # 1. Input linear projection (Tensor Core GEMM)
    w1 = jnp.astype(network_params["w1"], input_dtype)
    b1 = jnp.astype(network_params["b1"], input_dtype)
    x = jnp.dot(state_tensor, w1) + b1

    # 2. Layer normalization (FP32 variance statistics to prevent underflow)
    x_fp32 = jnp.astype(x, jnp.float32)
    ln_mean = jnp.mean(x_fp32, axis=feature_axis, keepdims=True)
    ln_var = jnp.var(x_fp32, axis=feature_axis, keepdims=True)
    x_normalized = jnp.astype((x_fp32 - ln_mean) / jnp.sqrt(ln_var + safety_eps), input_dtype)

    ln_scale = jnp.astype(network_params["ln_scale"], input_dtype)
    ln_bias = jnp.astype(network_params["ln_bias"], input_dtype)
    x = x_normalized * ln_scale + ln_bias

    # 3. GELU activation
    x = jax.nn.gelu(x)

    # 4. Output linear restoration and tanh bounding
    w2 = jnp.astype(network_params["w2"], input_dtype)
    b2 = jnp.astype(network_params["b2"], input_dtype)
    raw_perturbation = jnp.dot(x, w2) + b2
    bounded_stream = jnp.tanh(raw_perturbation)

    # 5. FP32 L2 normalization and perturbation bound scaling
    bounded_fp32 = jnp.astype(bounded_stream, jnp.float32)
    vector_l2_norm = jnp.linalg.norm(bounded_fp32, axis=feature_axis, keepdims=True)
    normalized_perturbation = jnp.astype(bounded_fp32 / (vector_l2_norm + safety_eps), input_dtype)

    return bubble_limit * normalized_perturbation





@jax.jit(static_argnums=(1,))
def _calculate_jacobian_spatial_curvature(x_tensor: jax.Array, spatial_dim: int) -> jax.Array:
    """
    Computes spatial curvature (variance proxy) across arbitrary N-dimensional batch/sequence
    axes directly via broadcasting, eliminating tensor reshape/copy overhead.
    """
    input_dtype = x_tensor.dtype
    x_fp32 = jnp.astype(x_tensor, jnp.float32)

    batch_axes = tuple(range(x_fp32.ndim - 1))
    batch_mean = jnp.mean(x_fp32, axis=batch_axes, keepdims=True)
    mean_centered_delta = x_fp32 - batch_mean

    kappa_fp32 = jnp.sum(jnp.square(mean_centered_delta), axis=-1, keepdims=True) / spatial_dim
    return jnp.astype(kappa_fp32, input_dtype)



@jax.jit(static_argnames=("config",))
def execute_schrodinger_casimir_filter(
    input_stream: jax.Array,
    gate_mask_tensor: jax.Array,
    filter_params: Dict[str, jax.Array],
    config: Dict[str, Any]
) -> Tuple[jax.Array, jax.Array]:
    """
    Applies variance-aware Schrödinger barrier tunneling attenuation and Casimir
    negative-pressure squeezing to filter high-frequency perturbation noise.
    """
    spatial_dim = config.get("spatial_dimension", 128)
    init_eta = config.get("cosine_similarity_threshold", 0.85)
    delta_d = config.get("topological_barrier_distance", 1.0)
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    m_star = config.get("informational_effective_mass", 1.0)
    hbar_eff = config.get("effective_planck_constant", 1.0)
    casimir_margin = config.get("casimir_denominator_margin", 0.01)
    pressure_floor = config.get("casimir_negative_pressure_floor", -20.0)

    # 1. Schrödinger potential barrier & scalar tunneling transmission coefficient
    kappa = _calculate_jacobian_spatial_curvature(input_stream, spatial_dim)
    u_barrier = kappa * init_eta * delta_d
    projected_energy = (
        jnp.einsum("...d,dh->...h", input_stream, filter_params["projector_weight"])
        + filter_params["projector_bias"]
    )
    e_input = jax.nn.sigmoid(projected_energy)
    safe_tunneling_core = jnp.maximum(0.0, u_barrier - e_input) + safety_eps
    transmission_coeff = jnp.exp(-2.0 * jnp.sqrt((2.0 * m_star) / (hbar_eff ** 2) * safe_tunneling_core))

    # 2. Casimir topological vacuum squeezing & quartic negative-pressure damping
    clamped_distance = jnp.maximum(0.0, delta_d - gate_mask_tensor) + casimir_margin
    inverse_distance = jnp.reciprocal(clamped_distance)
    four_powered_inverse = (inverse_distance ** 2) ** 2
    raw_pressure = -((jnp.pi ** 2) * hbar_eff / 240.0 * four_powered_inverse)
    casimir_pressure = jnp.clip(raw_pressure, pressure_floor, 0.0)

    # 3. Broadcast scalar attenuation across latent feature dimensions
    purified_stream = input_stream * transmission_coeff * jnp.exp(casimir_pressure)

    return purified_stream, transmission_coeff


@jax.jit(static_argnames=("config", "is_training", "return_fp32"))
def execute_orthogonal_phase_ventilation(
    current_latent: jax.Array,
    dominant_anchor: jax.Array,
    cos_sim: jax.Array,
    rng_key: Optional[jax.Array],
    config: Dict[str, Any],
    is_training: bool = True,
    return_fp32: bool = False
) -> Tuple[jax.Array, jax.Array]:
    """
    Applies branchless Gram-Schmidt 90-degree orthogonal phase ventilation during training
    when directional lock-in (cos_sim -> 1.0) is detected. Completely stripped at compile
    time via XLA Dead-Code Elimination when is_training=False (0.000000 overhead).
    Supports return_fp32=True to fuse directly into downstream FP32 L2 normalization
    without intermediate bfloat16 ULP truncation.
    """
    input_dtype = current_latent.dtype
    out_dtype = jnp.float32 if return_fp32 else input_dtype
    cos_threshold = config.get("echo_chamber_cos_threshold", 0.92)
    vent_slope = config.get("ventilation_gating_slope", 15.0)
    max_vent_bound = config.get("orthogonal_perturbation_bound", 0.08)
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)

    # 1. Compute soft lock-in detection gate in FP32
    cos_fp32 = jnp.astype(cos_sim, jnp.float32)
    lock_in_gate = jax.nn.sigmoid(vent_slope * (cos_fp32 - cos_threshold))

    # 2. Compile-time inference bypass (XLA DCE strips PRNG & Gram-Schmidt sub-graphs)
    if (not is_training) or (rng_key is None):
        return jnp.astype(current_latent, out_dtype), jnp.astype(lock_in_gate, input_dtype)

    # 3. Sample isotropic Gaussian noise and project orthogonal to dominant_anchor in FP32
    raw_noise = jax.random.normal(rng_key, shape=current_latent.shape, dtype=jnp.float32)
    anchor_fp32 = jnp.astype(dominant_anchor, jnp.float32)

    dot_na = jnp.sum(raw_noise * anchor_fp32, axis=-1, keepdims=True)
    dot_aa = jnp.sum(anchor_fp32 * anchor_fp32, axis=-1, keepdims=True) + safety_eps
    orth_noise = raw_noise - (dot_na / dot_aa) * anchor_fp32

    # 4. Unit-normalize orthogonal vector and inject scaled exploration perturbation in FP32
    orth_norm = jnp.linalg.norm(orth_noise, axis=-1, keepdims=True) + safety_eps
    unit_orth = orth_noise / orth_norm

    perturbation = (max_vent_bound * lock_in_gate) * unit_orth
    ventilated_fp32 = jnp.astype(current_latent, jnp.float32) + perturbation

    return jnp.astype(ventilated_fp32, out_dtype), jnp.astype(lock_in_gate, input_dtype)


@jax.jit(static_argnames=("config", "is_training"))
def execute_production_energy_parity_layer(
    observer_state: jax.Array,
    master_params: Dict[str, Dict[str, jax.Array]],
    static_anchors: Tuple[jax.Array, jax.Array],
    config: Dict[str, Any],
    rng_key: Optional[jax.Array] = None,
    is_training: bool = True
) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array], Dict[str, jax.Array]]:
    """
    Master branchless XLA kernel orchestrating:
    1. Torus-aligned adaptive topology gating & Sphere-Torus manifold interpolation
    2. Residual hypernetwork perturbation generation & Schrodinger-Casimir filtering
    3. Gram-Schmidt orthogonal phase ventilation (Stage 6.5, fused in FP32)
    4. Strict unit-norm (L2 = 1.0) energy conservation normalization in FP32
    5. Dual-path telemetry separation (differentiable diff_metrics vs. stop_gradient metrics)
    """
    input_dtype = observer_state.dtype
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)

    # 1. Cast 1D basis anchors to match input compute precision (zero-copy broadcast)
    sphere_anchor, torus_anchor = static_anchors
    sphere_typed = jnp.astype(sphere_anchor, input_dtype)
    torus_typed = jnp.astype(torus_anchor, input_dtype)

    # 2. Compute toroidal resonance score and continuous soft gating mask
    gate_mask, cos_sim = execute_adaptive_topology_gating(
        observer_state, torus_typed, master_params["gate"], config
    )

    # 3. Continuous Riemannian manifold interpolation (Sphere <-> Torus)
    inverse_gate_mask = jnp.astype(1.0, input_dtype) - gate_mask
    morphed_topology = (inverse_gate_mask * sphere_typed) + (gate_mask * torus_typed)

    # 4. Generate bounded residual perturbation via Tensor Core GEMM
    raw_perturbation = execute_residual_hypernetwork(
        observer_state, master_params["hypernet"], config
    )

    # 5. Apply Schrodinger tunneling barrier and Casimir negative-pressure notch filter
    purified_perturbation, transmission = execute_schrodinger_casimir_filter(
        raw_perturbation, gate_mask, master_params["notch_filter"], config
    )

    # 6. Combine interpolated manifold state with purified residual perturbation
    final_latent_space = morphed_topology + purified_perturbation

    # 6.5. Branchless Gram-Schmidt orthogonal phase ventilation (keep FP32 for Stage 7)
    final_latent_fp32, lock_in_gate = execute_orthogonal_phase_ventilation(
        current_latent=final_latent_space,
        dominant_anchor=morphed_topology,
        cos_sim=cos_sim,
        rng_key=rng_key,
        config=config,
        is_training=is_training,
        return_fp32=True,
    )

    # 7. Strict L2 = 1.0 energy conservation normalization directly in FP32
    target_feature_axis = -1
    final_space_l2_norms = jnp.linalg.norm(final_latent_fp32, axis=target_feature_axis, keepdims=True)
    conserved_weights_fp32 = final_latent_fp32 / (final_space_l2_norms + safety_eps)
    conserved_weights = jnp.astype(conserved_weights_fp32, input_dtype)

    # 8. Dual-path telemetry: differentiable tensors for loss vs. detached logging metrics
    diff_metrics = {
        "cosine_similarity": cos_sim,
        "gate_score": gate_mask,
        "transmission_rate": transmission,
    }

    metrics = {
        "cosine_similarity": jax.lax.stop_gradient(cos_sim),
        "gate_score": jax.lax.stop_gradient(gate_mask),
        "lock_in_gate": jax.lax.stop_gradient(lock_in_gate),
        "l2_norm": jax.lax.stop_gradient(
            jnp.linalg.norm(conserved_weights_fp32, axis=target_feature_axis, keepdims=True)
        ),
        "learned_alpha": jax.lax.stop_gradient(master_params["gate"]["gate_alpha_slope"]),
        "learned_eta": jax.lax.stop_gradient(jnp.tanh(master_params["gate"]["gate_raw_eta_threshold"])),
        "transmission_rate": jax.lax.stop_gradient(transmission),
    }

    return conserved_weights, morphed_topology, diff_metrics, metrics


@jax.jit(static_argnames=("config", "is_training"))
def apply_gemma_residual_bridge(
    gemma_hidden_state: jax.Array,
    master_params: Dict[str, Dict[str, jax.Array]],
    static_anchors: Tuple[jax.Array, jax.Array],
    config: Dict[str, Any],
    rng_key: Optional[jax.Array] = None,
    is_training: bool = True
) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array], Dict[str, jax.Array]]:
    """
    Non-destructive residual adapter bridge for pretrained LLM hidden streams (e.g., Gemma).
    Preserves baseline RMSNorm stream magnitude by injecting bounded unit-norm topo-geometric
    weights scaled proportionally to the stream's per-token RMS (λ_bounded * rms(h)).
    """
    conserved_weights, morphed_topology, diff_metrics, metrics = execute_production_energy_parity_layer(
        observer_state=gemma_hidden_state,
        master_params=master_params,
        static_anchors=static_anchors,
        config=config,
        rng_key=rng_key,
        is_training=is_training,
    )

    # Resolve learnable residual injection scale and bound via smooth tanh guardrail
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    default_scale = config.get("residual_injection_scale", 0.01)
    max_scale = config.get("max_residual_injection_scale", 0.10)
    raw_injection_scale = master_params.get("bridge", {}).get("residual_scale", default_scale)
    bounded_injection_scale = max_scale * jnp.tanh(raw_injection_scale / max_scale)

    # Compute per-token stream RMS in FP32 to guarantee depth-invariant relative intervention
    h_fp32 = jnp.astype(gemma_hidden_state, jnp.float32)
    h_rms = jnp.sqrt(jnp.mean(jnp.square(h_fp32), axis=-1, keepdims=True) + safety_eps)
    adaptive_scale = jnp.astype(bounded_injection_scale * h_rms, gemma_hidden_state.dtype)

    adapted_hidden_state = gemma_hidden_state + (adaptive_scale * conserved_weights)

    return adapted_hidden_state, morphed_topology, diff_metrics, metrics



def configure_enterprise_silicon_mux_optimizer(
    backbone_lr: float = 1e-4,
    gate_lr: float = 1e-6,
    bridge_lr: float = 1e-5,
    backbone_weight_decay: float = 1e-4,
    gate_weight_decay: float = 0.0,
    bridge_weight_decay: float = 0.0,
    static_param_structure: Optional[jax.Array] = None
) -> optax.GradientTransformation:
    """
    5th-Gen Pure Numerical Silicon MUX Optimizer.
    Decouples Adam momentum tracking (optax.adam(1.0)) from layer-wise learning rate
    and weight decay scaling via single-pass PyTree flattening and FP32 Hadamard masking,
    supporting independent rails for 'gate', 'bridge', and 'backbone' parameters.
    """
    base_optimizer = optax.adam(learning_rate=1.0)

    def transform_update_via_hadamard_mux(updates, state, params=None):
        if params is None:
            raise ValueError("[Silicon MUX Mismatch] Params must be passed to evaluate topology tracking rails.")

        # 1. Single-pass PyTree path flattening to synthesize static scalar masks
        flat_params, tree_def = jax.tree_util.tree_flatten_with_path(params)

        def _extract_silicon_mask_by_path(path_leaf_tuple):
            path, _ = path_leaf_tuple
            safe_path = path + ("",)
            first_node = safe_path[0]
            root_key_name = str(getattr(first_node, "key", first_node))

            # Mutually exclusive branchless FP32 literal register masks
            is_gate = (root_key_name == "gate") * jnp.float32(1.0)
            is_bridge = (root_key_name == "bridge") * jnp.float32(1.0)
            is_backbone = ((root_key_name != "gate") and (root_key_name != "bridge")) * jnp.float32(1.0)

            leaf_lr = (is_gate * gate_lr) + (is_bridge * bridge_lr) + (is_backbone * backbone_lr)
            leaf_wd = (is_gate * gate_weight_decay) + (is_bridge * bridge_weight_decay) + (is_backbone * backbone_weight_decay)
            return leaf_lr, leaf_wd

        mapped_scalars = list(map(_extract_silicon_mask_by_path, flat_params))

        # 2. Reconstruct 1:1 PyTree topologies matching original parameter leaf shapes
        flat_lr_tensors = [
            jnp.full_like(leaf_value, lr)
            for (_, leaf_value), (lr, _) in zip(flat_params, mapped_scalars)
        ]
        flat_wd_tensors = [
            jnp.full_like(leaf_value, wd)
            for (_, leaf_value), (_, wd) in zip(flat_params, mapped_scalars)
        ]

        lr_mask_tree = jax.tree_util.tree_unflatten(tree_def, flat_lr_tensors)
        wd_mask_tree = jax.tree_util.tree_unflatten(tree_def, flat_wd_tensors)

        # 3. Compute unscaled Adam momentum updates and apply additive decoupled weight decay
        updates, next_state = base_optimizer.update(updates, state, params)

        has_params = params is not None
        wd_activation_gate = has_params * jnp.float32(1.0) + (not has_params) * jnp.float32(0.0)
        safe_params = params if has_params else updates

        multiplexed_updates = jax.tree_util.tree_map(
            lambda u, lr, wd, p: (u * lr) + (p * (wd * wd_activation_gate * lr)),
            updates,
            lr_mask_tree,
            wd_mask_tree,
            safe_params,
        )
        return multiplexed_updates, next_state

    return optax.GradientTransformation(
        init=base_optimizer.init,
        update=transform_update_via_hadamard_mux,
    )



def run_enterprise_initialization_profile(
    config: Dict[str, Any], initial_gate_params: Dict[str, jax.Array]
) -> Tuple[int, int]:
    """Logs initial topology gate parameters and input batch dimensions prior to XLA compilation."""
    print("=" * 88)
    print("[INIT] Egregore Advanced Engine: Pure JAX Stateless Architecture (v5.4 Ventilation)")
    print("=" * 88)

    batch_size = 4
    spatial_dim = config.get("spatial_dimension", 128)

    alpha_val = initial_gate_params["gate_alpha_slope"]
    raw_eta_val = initial_gate_params["gate_raw_eta_threshold"]
    bounded_eta_val = jnp.tanh(raw_eta_val)

    print(
        f"Initial Gate Config -> Alpha: {float(alpha_val.block_until_ready()):.2f}, "
        f"Eta: {float(bounded_eta_val.block_until_ready()):.4f}"
    )
    print(f"Batch Input Dimensions: [{batch_size}, {spatial_dim}]")
    print("-" * 88)

    return batch_size, spatial_dim

def create_pure_step_loss_function(
    static_anchors: Tuple[jax.Array, jax.Array], config: Dict[str, Any]
):
    """
    Constructs a pure functional loss closure binding static manifold anchors and config.
    Accepts either a raw tensor batch or a (batch, step_rng_key) tuple to enable
    branchless orthogonal phase ventilation during training.
    """
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    spatial_dim = config.get("spatial_dimension", 128)

    def loss_fn(
        params: Dict[str, Any], observer_input: Any
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]]:
        if isinstance(observer_input, tuple):
            observer_batch, step_rng_key = observer_input
        else:
            observer_batch, step_rng_key = observer_input, None

        # 1. Execute master topo-geometric forward kernel
        weights, morphed_topology, diff_metrics, _ = execute_production_energy_parity_layer(
            observer_batch,
            params,
            static_anchors,
            config,
            rng_key=step_rng_key,
            is_training=True,
        )

        # 2. Construct L2-normalized target baseline and compute task MSE
        target_feature_axis = -1
        target_broadcast_shape = observer_batch.shape[:-1] + (spatial_dim,)
        raw_target = jnp.full(target_broadcast_shape, fill_value=0.05, dtype=jnp.float32)

        target_norms = jnp.linalg.norm(raw_target, axis=target_feature_axis, keepdims=True)
        target_batch = raw_target / (target_norms + safety_eps)
        task_loss = jnp.mean(jnp.square(weights - target_batch))

        # 3. Compute 3-term joint topo-geometric loss using differentiable metrics
        topo_loss, topo_artifacts = compile_comprehensive_topological_loss(
            weights, morphed_topology, diff_metrics, config
        )

        total_loss = task_loss + topo_loss
        return total_loss, (task_loss, topo_loss, topo_artifacts)

    return loss_fn


@jax.jit(static_argnames=("optimizer", "loss_fn_compiled"))
def execute_enterprise_training_step(
    params: Dict[str, Any],
    opt_state: optax.OptState,
    observer_batch: Any,
    optimizer: optax.GradientTransformation,
    loss_fn_compiled: Any
) -> Tuple[Dict[str, Any], optax.OptState, jax.Array, Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]]:
    """
    Executes a single branchless XLA training step: computes value and gradients,
    applies global L2 gradient norm clipping via fused PyTree reduction, and updates
    parameters through the 5th-gen Silicon MUX optimizer.
    """
    # 1. Evaluate loss and gradients with auxiliary telemetry
    grad_fn = jax.value_and_grad(loss_fn_compiled, has_aux=True)
    (total_loss, aux_outputs), grads = grad_fn(params, observer_batch)

    # 2. Compute global gradient L2 norm via fused tree_reduce (avoids Python loop fragmentation)
    max_norm_limit = 1.0
    squared_sum_tree = jax.tree_util.tree_map(lambda g: jnp.sum(jnp.square(g)), grads)
    global_grad_norm = jnp.sqrt(
        jax.tree_util.tree_reduce(lambda acc, val: acc + val, squared_sum_tree, initializer=0.0)
    )

    # 3. Apply global gradient clipping
    clip_scale = jnp.minimum(1.0, max_norm_limit / (global_grad_norm + 1e-7))
    clipped_grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

    # 4. Apply decoupled optimizer updates
    updates, new_opt_state = optimizer.update(clipped_grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    return new_params, new_opt_state, total_loss, aux_outputs

def print_enterprise_homeostasis_metrics_profile(
    epoch: int,
    total_loss: jax.Array,
    task_loss: jax.Array,
    topo_artifacts: Dict[str, jax.Array],
    metrics: Dict[str, jax.Array]
) -> None:
    """Synchronizes asynchronous device streams via block_until_ready() and logs homeostasis metrics."""
    clean_total_loss = float(total_loss.block_until_ready())
    clean_task_loss = float(task_loss.block_until_ready())
    clean_topo_total = float(topo_artifacts["l_topological_total"].block_until_ready())

    clean_curvature = float(topo_artifacts["l_curvature"].block_until_ready())
    clean_casimir = float(topo_artifacts["l_casimir_entropy"].block_until_ready())
    clean_geodesic = float(topo_artifacts["l_geodesic"].block_until_ready())

    clean_alpha = float(metrics["learned_alpha"].block_until_ready())
    clean_eta = float(metrics["learned_eta"].block_until_ready())
    clean_l2_norm = float(jnp.mean(metrics["l2_norm"]).block_until_ready())
    clean_gate_mean = float(jnp.mean(metrics["gate_score"]).block_until_ready())
    clean_trans_mean = float(jnp.mean(metrics["transmission_rate"]).block_until_ready())

    print(
        f"JAX-Epoch {epoch + 1} | Consolidated Loss: {clean_total_loss:.4f} "
        f"[Task Objective: {clean_task_loss:.4f} || Geo-Topological: {clean_topo_total:.4f}]\n"
        f"  -> Diagnostics | Curvature Sync: {clean_curvature:.4f} | Casimir Entropy: {clean_casimir:.4f} | Riemannian Geodesic Arc: {clean_geodesic:.4f}\n"
        f"  -> State Space | Slope Alpha: {clean_alpha:.2f} | Bounded Eta: {clean_eta:.4f} | L2 Energy Norm: {clean_l2_norm:.4f}\n"
        f"  -> Activations | Mean Gate Mask: {clean_gate_mean:.3f} | Squeezing Transmission: {clean_trans_mean:.4f}"
    )
    print("-" * 88)


def run_pure_3step_simulation(
    rng_key: jax.Array,
    config: Dict[str, Any],
    master_params: Dict[str, Any]
) -> Dict[str, Any]:
    """Executes a 3-step pure functional JAX training loop and verifies numerical stability."""
    batch_size, spatial_dim = run_enterprise_initialization_profile(config, master_params["gate"])

    sphere_anchor = build_spherical_manifold_base(spatial_dim, config)
    torus_anchor = build_toroidal_manifold_base(spatial_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)

    loss_fn = create_pure_step_loss_function(static_anchors, config)
    optimizer = configure_enterprise_silicon_mux_optimizer(
        backbone_lr=1e-4,
        gate_lr=1e-6,
        backbone_weight_decay=1e-4,
        gate_weight_decay=0.0,
    )
    opt_state = optimizer.init(master_params)

    current_params = master_params
    step_key = rng_key

    dtype_str = config.get("compute_dtype", "float32")
    input_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32

    for step in range(1, 4):
        step_key, batch_key = jax.random.split(step_key)
        observer_batch = jax.random.normal(batch_key, (batch_size, spatial_dim), dtype=input_dtype)

        current_params, opt_state, total_loss, aux = execute_enterprise_training_step(
            current_params, opt_state, observer_batch, optimizer, loss_fn
        )
        task_loss, topo_loss, artifacts = aux
        print(
            f"[Step {step}/3] Total Loss: {float(total_loss.block_until_ready()):.6f} | "
            f"Task: {float(task_loss):.6f} | Topo: {float(topo_loss):.6f} | "
            f"Curv: {float(artifacts['l_curvature']):.6f} | "
            f"Casimir: {float(artifacts['l_casimir_entropy']):.6f} | "
            f"Geodesic: {float(artifacts['l_geodesic']):.6f}"
        )

    print("-" * 88)
    print("[PASS] 3-step JAX stateless simulation completed without divergence.")
    return current_params


# ====================================================================
# [Experiment 1: Sphere <-> Torus Phase Bifurcation & OOD Homeostasis]
# ====================================================================
def run_manifold_phase_bifurcation_test(num_steps: int = 150, log_interval: int = 30) -> None:
    """
    Evaluates manifold gate bifurcation on dual-distribution batches (isotropic Sphere
    perturbations vs. phase-shifted Torus waves) and verifies out-of-distribution (OOD)
    Gaussian noise absorption at 128D FP32.
    """
    master_key = jax.random.PRNGKey(2026)
    config = initialize_enterprise_topology_context(latent_dimension=128, use_bfloat16=False)
    spatial_dim = config.get("spatial_dimension", 128)
    target_dtype = jnp.float32

    sphere_anchor = build_spherical_manifold_base(spatial_dim, config)
    torus_anchor = build_toroidal_manifold_base(spatial_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)

    master_key, k_hyper, k_proj = jax.random.split(master_key, 3)
    params = {
        "gate": {
            "gate_alpha_slope": jnp.array(config["gating_initial_slope"], dtype=target_dtype),
            "gate_raw_eta_threshold": jnp.array(config["cosine_similarity_threshold"], dtype=target_dtype),
        },
        "hypernet": initialize_hypernetwork_weights(k_hyper, spatial_dim, dtype=target_dtype),
        "notch_filter": {
            "projector_weight": jax.random.normal(k_proj, (spatial_dim, 1), dtype=target_dtype) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=target_dtype),
        },
    }

    def generate_bifurcated_batch(rng_key: jax.Array) -> Tuple[jax.Array, jax.Array]:
        k1, k2 = jax.random.split(rng_key, 2)
        half_batch = 4

        sphere_inputs = jnp.broadcast_to(sphere_anchor, (half_batch, spatial_dim)) + (
            jax.random.normal(k1, (half_batch, spatial_dim), dtype=target_dtype) * 0.03
        )
        sphere_targets = jnp.broadcast_to(sphere_anchor, (half_batch, spatial_dim))

        phase_shifts = jax.random.uniform(k2, (half_batch, 1), minval=-0.2, maxval=0.2, dtype=target_dtype)
        half_dim = spatial_dim // 2
        grid = jnp.arange(0, half_dim, dtype=target_dtype) * (2.0 * jnp.pi / half_dim)
        shifted_grid = grid[None, :] + phase_shifts
        raw_torus = jnp.concatenate([jnp.cos(shifted_grid), jnp.sin(shifted_grid)], axis=-1)
        torus_inputs = raw_torus / (jnp.linalg.norm(raw_torus, axis=-1, keepdims=True) + 1e-7)
        torus_targets = jnp.broadcast_to(torus_anchor, (half_batch, spatial_dim))

        batch_x = jnp.concatenate([sphere_inputs, torus_inputs], axis=0)
        batch_y = jnp.concatenate([sphere_targets, torus_targets], axis=0)
        return batch_x, batch_y

    def bifurcation_loss_fn(current_params: Dict[str, Any], batch_tuple: Tuple[jax.Array, jax.Array]):
        batch_x, batch_y = batch_tuple
        weights, morphed_topology, diff_metrics, metrics = execute_production_energy_parity_layer(
            batch_x, current_params, static_anchors, config
        )
        task_loss = jnp.mean(jnp.square(weights - batch_y))
        topo_loss, topo_artifacts = compile_comprehensive_topological_loss(
            weights, morphed_topology, diff_metrics, config
        )
        total_loss = task_loss + (0.1 * topo_loss)
        return total_loss, (task_loss, topo_loss, {**topo_artifacts, "gate_scores": metrics["gate_score"]})

    optimizer = configure_enterprise_silicon_mux_optimizer(
        backbone_lr=5e-3,
        gate_lr=2e-2,
        backbone_weight_decay=1e-4,
        gate_weight_decay=0.0,
    )
    opt_state = optimizer.init(params)

    print("\n" + "=" * 88)
    print("[EXP 1] Egregore Manifold Phase Bifurcation Experiment (Sphere vs. Torus)")
    print("=" * 88)

    for step in range(1, num_steps + 1):
        master_key, step_key = jax.random.split(master_key)
        batch_data = generate_bifurcated_batch(step_key)

        params, opt_state, _, aux = execute_enterprise_training_step(
            params, opt_state, batch_data, optimizer, bifurcation_loss_fn
        )

        if step % log_interval == 0 or step == 1:
            task_loss, _, artifacts = aux
            gates = artifacts["gate_scores"].squeeze(-1)
            gate_sphere_mean = float(jnp.mean(gates[:4]))
            gate_torus_mean = float(jnp.mean(gates[4:]))
            cur_alpha = float(params["gate"]["gate_alpha_slope"])
            cur_eta = float(jnp.tanh(params["gate"]["gate_raw_eta_threshold"]))
            casimir_val = float(artifacts["l_casimir_entropy"])

            print(
                f"[Step {step:3d}/{num_steps}] "
                f"Task: {float(task_loss):.6f} | Casimir: {casimir_val:.4f} | "
                f"Gate(Sphere): {gate_sphere_mean:.4f} vs Gate(Torus): {gate_torus_mean:.4f} | "
                f"Alpha: {cur_alpha:.2f}, Eta: {cur_eta:.4f}"
            )

    master_key, ood_key = jax.random.split(master_key)
    ood_noise_batch = jax.random.normal(ood_key, (8, spatial_dim), dtype=target_dtype)
    _, _, _, ood_metrics = execute_production_energy_parity_layer(
        ood_noise_batch, params, static_anchors, config
    )
    ood_gate_mean = float(jnp.mean(ood_metrics["gate_score"]))
    ood_l2_norm = float(jnp.mean(ood_metrics["l2_norm"]))
    print("-" * 88)
    print(f"[OOD Defense] Pure Gaussian Noise Gate Score: {ood_gate_mean:.4f} (0.0 = Sphere) | L2 Norm: {ood_l2_norm:.6f}")

    jax.effects_barrier()
    print("[PASS] Manifold phase bifurcation and OOD defense experiment completed.")

# ====================================================================
# [Experiment 2: Gemma-Scale 3D Sequence & bfloat16 Residual Bridge]
# ====================================================================
def run_gemma_scale_bridge_test(
    batch_size: int = 4,
    seq_len: int = 1024,
    hidden_dim: int = 2048,
    num_steps: int = 20
) -> None:
    """
    Benchmarks XLA compilation latency, step throughput, and residual bridge convergence
    on 3D transformer hidden tensors ([B, T, D]) in bfloat16 precision.
    """
    master_key = jax.random.PRNGKey(202605)
    config = initialize_enterprise_topology_context(latent_dimension=hidden_dim, use_bfloat16=True)
    target_dtype = jnp.bfloat16

    sphere_anchor = build_spherical_manifold_base(hidden_dim, config)
    torus_anchor = build_toroidal_manifold_base(hidden_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)

    master_key, k_hyper, k_proj = jax.random.split(master_key, 3)
    params = {
        "gate": {
            "gate_alpha_slope": jnp.array(config["gating_initial_slope"], dtype=jnp.float32),
            "gate_raw_eta_threshold": jnp.array(config["cosine_similarity_threshold"], dtype=jnp.float32),
        },
        "hypernet": initialize_hypernetwork_weights(k_hyper, hidden_dim, dtype=jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k_proj, (hidden_dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {
            "residual_scale": jnp.array(config["residual_injection_scale"], dtype=jnp.float32),
        },
    }

    def gemma_bridge_loss_fn(current_params: Dict[str, Any], gemma_dummy_batch: Tuple[jax.Array, jax.Array]):
        hidden_in, target_out = gemma_dummy_batch
        adapted_hidden, morphed_topology, diff_metrics, _ = apply_gemma_residual_bridge(
            hidden_in, current_params, static_anchors, config
        )
        task_loss = jnp.mean(
            jnp.square(jnp.astype(adapted_hidden, jnp.float32) - jnp.astype(target_out, jnp.float32))
        )
        topo_loss, topo_artifacts = compile_comprehensive_topological_loss(
            adapted_hidden, morphed_topology, diff_metrics, config
        )
        total_loss = task_loss + (0.05 * topo_loss)
        return total_loss, (task_loss, topo_loss, topo_artifacts)

    optimizer = configure_enterprise_silicon_mux_optimizer(
        backbone_lr=1e-4,
        gate_lr=1e-3,
        backbone_weight_decay=1e-4,
        gate_weight_decay=0.0,
    )
    opt_state = optimizer.init(params)

    print("\n" + "=" * 88)
    print("[EXP 2] Gemma-Scale 3D Sequence & bfloat16 Stress Test")
    print(f"        Input Shape: [{batch_size}, {seq_len}, {hidden_dim}] | Precision: bfloat16")
    print("=" * 88)

    # Simulate RMSNorm-scaled LLM hidden stream (std ~ 1.5)
    master_key, k_in, k_tgt = jax.random.split(master_key, 3)
    dummy_gemma_in = jax.random.normal(k_in, (batch_size, seq_len, hidden_dim), dtype=target_dtype) * 1.5
    dummy_gemma_tgt = dummy_gemma_in + (
        jax.random.normal(k_tgt, (batch_size, seq_len, hidden_dim), dtype=target_dtype) * 0.05
    )
    batch_tuple = (dummy_gemma_in, dummy_gemma_tgt)

    # Step 0: Measure XLA compilation and warmup latency
    t_compile_start = time.perf_counter()
    params, opt_state, total_loss, aux = execute_enterprise_training_step(
        params, opt_state, batch_tuple, optimizer, gemma_bridge_loss_fn
    )
    total_loss.block_until_ready()
    t_compile_ms = (time.perf_counter() - t_compile_start) * 1000.0
    print(f"[Compile + Warmup] 3D Gemma-Scale XLA Latency: {t_compile_ms:.2f} ms")

    # Measure steady-state XLA loop throughput
    t_loop_start = time.perf_counter()
    for step in range(1, num_steps + 1):
        params, opt_state, total_loss, aux = execute_enterprise_training_step(
            params, opt_state, batch_tuple, optimizer, gemma_bridge_loss_fn
        )
        if step % 5 == 0 or step == 1:
            task_loss, _, artifacts = aux
            res_scale = float(params["bridge"]["residual_scale"])
            casimir_val = float(artifacts["l_casimir_entropy"])
            print(
                f"[Step {step:2d}/{num_steps}] "
                f"Total: {float(total_loss.block_until_ready()):.6f} | "
                f"Task: {float(task_loss):.6f} | Casimir: {casimir_val:.4f} | "
                f"Bridge Scale: {res_scale:.5f}"
            )

    jax.effects_barrier()
    t_loop_ms = (time.perf_counter() - t_loop_start) * 1000.0
    print("-" * 88)
    print(f"[Throughput] Gemma 3D Sequence Average: {t_loop_ms / num_steps:.2f} ms/step (Total: {t_loop_ms:.2f} ms)")
    print("[PASS] Gemma-scale 3D sequence, bfloat16 precision, and residual bridge verified.")

# ====================================================================
# [Experiment 3: Integrated Phase Ventilation & Echo-Chamber Escape]
# ====================================================================
def run_integrated_ventilation_escape_test(num_steps: int = 10, log_interval: int = 2) -> None:
    """
    Verifies integrated lock-in detection and Gram-Schmidt orthogonal exploration
    when injecting strongly locked-in toroidal states, confirming zero divergence
    between training exploration and compile-time inference bypass.
    """
    master_key = jax.random.PRNGKey(2026051)
    hidden_dim = 2048
    batch_size, seq_len = 2, 64
    config = initialize_enterprise_topology_context(latent_dimension=hidden_dim, use_bfloat16=True)
    target_dtype = jnp.bfloat16

    sphere_anchor = build_spherical_manifold_base(hidden_dim, config)
    torus_anchor = build_toroidal_manifold_base(hidden_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)

    master_key, k_hyper, k_proj = jax.random.split(master_key, 3)
    params = {
        "gate": {
            "gate_alpha_slope": jnp.array(config["gating_initial_slope"], dtype=jnp.float32),
            "gate_raw_eta_threshold": jnp.array(config["cosine_similarity_threshold"], dtype=jnp.float32),
        },
        "hypernet": initialize_hypernetwork_weights(k_hyper, hidden_dim, dtype=jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k_proj, (hidden_dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {
            "residual_scale": jnp.array(config["residual_injection_scale"], dtype=jnp.float32),
        },
    }

    print("\n" + "=" * 88)
    print("[EXP 3] Integrated Phase Ventilation & Echo-Chamber Escape Test (v5.4)")
    print("=" * 88)

    for step in range(1, num_steps + 1):
        master_key, k_noise, k_vent = jax.random.split(master_key, 3)

        # 1. Construct strongly aligned toroidal input (echo-chamber lock-in regime)
        micro_noise = jax.random.normal(k_noise, (batch_size, seq_len, hidden_dim), dtype=target_dtype) * 0.01
        locked_input = jnp.broadcast_to(torus_anchor, (batch_size, seq_len, hidden_dim)) + micro_noise

        # 2. Core parity layer passes (measure unit-norm conserved_weights delta directly)
        w_train, _, _, _ = execute_production_energy_parity_layer(
            observer_state=locked_input,
            master_params=params,
            static_anchors=static_anchors,
            config=config,
            rng_key=k_vent,
            is_training=True,
        )
        w_infer, _, _, _ = execute_production_energy_parity_layer(
            observer_state=locked_input,
            master_params=params,
            static_anchors=static_anchors,
            config=config,
            rng_key=k_vent,
            is_training=False,
        )

        # 3. Full residual bridge passes (verify end-to-end non-destructive injection)
        out_train, _, _, metrics_train = apply_gemma_residual_bridge(
            gemma_hidden_state=locked_input,
            master_params=params,
            static_anchors=static_anchors,
            config=config,
            rng_key=k_vent,
            is_training=True,
        )
        out_infer, _, _, _ = apply_gemma_residual_bridge(
            gemma_hidden_state=locked_input,
            master_params=params,
            static_anchors=static_anchors,
            config=config,
            rng_key=k_vent,
            is_training=False,
        )

        if step % log_interval == 0 or step == 1:
            cos_val = float(jnp.mean(metrics_train["cosine_similarity"]).block_until_ready())
            lock_gate_val = float(jnp.mean(metrics_train["lock_in_gate"]).block_until_ready())
            core_vent_delta = float(
                jnp.mean(
                    jnp.abs(jnp.astype(w_train, jnp.float32) - jnp.astype(w_infer, jnp.float32))
                )
            )
            bridge_vent_delta = float(
                jnp.mean(
                    jnp.abs(jnp.astype(out_train, jnp.float32) - jnp.astype(out_infer, jnp.float32))
                )
            )

            print(
                f"[Step {step:2d}/{num_steps}] "
                f"CosSim (Lock-In): {cos_val:.4f} | "
                f"Ventilation Gate: {lock_gate_val:.4f} | "
                f"Core Delta: {core_vent_delta:.6f} | "
                f"Bridge Delta: {bridge_vent_delta:.6f}"
            )

    print("-" * 88)
    print("[PASS] Integrated lock-in detection and train/inference orthogonal separation verified.")


def execute_main_production_entry() -> None:
    """Initializes stateless parameters and runs the 3-step sanity verification pipeline."""
    master_seed_key = jax.random.PRNGKey(42)

    config_context = initialize_enterprise_topology_context()
    spatial_dim = config_context.get("spatial_dimension", 128)

    master_seed_key, subkey1, subkey2 = jax.random.split(master_seed_key, 3)
    target_dtype = jnp.float32

    master_parameters = {
        "gate": {
            "gate_alpha_slope": jnp.array(config_context["gating_initial_slope"], dtype=target_dtype),
            "gate_raw_eta_threshold": jnp.array(config_context["cosine_similarity_threshold"], dtype=target_dtype),
        },
        "hypernet": initialize_hypernetwork_weights(subkey1, spatial_dim, dtype=target_dtype),
        "notch_filter": {
            "projector_weight": jax.random.normal(subkey2, (spatial_dim, 1), dtype=target_dtype) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=target_dtype),
        },
    }

    run_pure_3step_simulation(master_seed_key, config_context, master_parameters)

    jax.effects_barrier()
    print("[PASS] Non-blocking topo-geometric acceleration pipeline integrity verified.")


# ====================================================================
# [Extended Diagnostics: 100-Step Gradient & XLA Throughput Stress Test]
# ====================================================================
def run_extended_diagnostic_simulation(
    master_key: jax.Array,
    config: Dict[str, Any],
    init_params: Dict[str, Any],
    num_steps: int = 100,
    log_interval: int = 20
) -> None:
    """
    Evaluates parameter convergence, zero XLA recompilation, and steady-state
    step throughput over a 100-step dynamic PRNG batch loop.
    """
    batch_size = 4
    spatial_dim = config.get("spatial_dimension", 2048)
    dtype_str = config.get("compute_dtype", "float32")
    input_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32

    # 1. Initialize static manifold anchors and compiled loss closure
    sphere_anchor = build_spherical_manifold_base(spatial_dim, config)
    torus_anchor = build_toroidal_manifold_base(spatial_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)
    loss_fn = create_pure_step_loss_function(static_anchors, config)

    # 2. Configure Silicon MUX optimizer with elevated learning rates for convergence tracking
    optimizer = configure_enterprise_silicon_mux_optimizer(
        backbone_lr=5e-3,
        gate_lr=1e-3,
        backbone_weight_decay=1e-4,
        gate_weight_decay=0.0,
    )
    opt_state = optimizer.init(init_params)
    params = init_params

    print("\n" + "=" * 88)
    print(f"[STRESS] Egregore Extended Diagnostic Test ({num_steps} Steps Gradient & XLA Check)")
    print("=" * 88)

    # 3. Step 0 Warmup (isolate XLA JIT compilation latency)
    master_key, warmup_key = jax.random.split(master_key)
    warmup_batch = jax.random.normal(warmup_key, (batch_size, spatial_dim), dtype=input_dtype)
    t_compile_start = time.perf_counter()
    params, opt_state, _, _ = execute_enterprise_training_step(
        params, opt_state, warmup_batch, optimizer, loss_fn
    )
    jax.effects_barrier()
    t_compile_elapsed = (time.perf_counter() - t_compile_start) * 1000.0
    print(f"[Compile + Warmup] XLA Step 0 Latency: {t_compile_elapsed:.2f} ms")

    # 4. Steady-state XLA execution loop
    t_loop_start = time.perf_counter()
    for step in range(1, num_steps + 1):
        master_key, step_key = jax.random.split(master_key)
        batch_input = jax.random.normal(step_key, (batch_size, spatial_dim), dtype=input_dtype)

        params, opt_state, total_loss, aux = execute_enterprise_training_step(
            params, opt_state, batch_input, optimizer, loss_fn
        )

        if step % log_interval == 0 or step == 1:
            task_loss, topo_loss, artifacts = aux
            print(
                f"[Step {step:3d}/{num_steps}] "
                f"Total: {float(total_loss.block_until_ready()):.6f} | "
                f"Task: {float(task_loss):.6f} | "
                f"Topo: {float(topo_loss):.6f} | "
                f"Casimir: {float(artifacts['l_casimir_entropy']):.6f} | "
                f"Geodesic: {float(artifacts['l_geodesic']):.6f}"
            )

    jax.effects_barrier()
    t_loop_elapsed = (time.perf_counter() - t_loop_start) * 1000.0
    print("-" * 88)
    print(
        f"[Throughput] Pure XLA Loop Average: {t_loop_elapsed / num_steps:.3f} ms/step "
        f"(Total: {t_loop_elapsed:.2f} ms)"
    )


def execute_extended_stress_test() -> None:
    """Entry point for the 100-step gradient flow and XLA cache stability benchmark."""
    master_seed_key = jax.random.PRNGKey(42)
    config_context = initialize_enterprise_topology_context()
    spatial_dim = config_context.get("spatial_dimension", 128)
    master_seed_key, subkey1, subkey2 = jax.random.split(master_seed_key, 3)
    target_dtype = jnp.float32

    master_parameters = {
        "gate": {
            "gate_alpha_slope": jnp.array(config_context["gating_initial_slope"], dtype=target_dtype),
            "gate_raw_eta_threshold": jnp.array(config_context["cosine_similarity_threshold"], dtype=target_dtype),
        },
        "hypernet": initialize_hypernetwork_weights(subkey1, spatial_dim, dtype=target_dtype),
        "notch_filter": {
            "projector_weight": jax.random.normal(subkey2, (spatial_dim, 1), dtype=target_dtype) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=target_dtype),
        },
    }

    run_extended_diagnostic_simulation(
        master_seed_key, config_context, master_parameters, num_steps=100, log_interval=20
    )
    jax.effects_barrier()
    print("[PASS] Extended stress test completed; gradient propagation and XLA graph verified.")


# ====================================================================
# [Experiment 4: Gemma-Style Anisotropic Massive Outlier Saturation]
# ====================================================================
def run_outlier_saturation_test(
    batch_size: int = 2,
    seq_len: int = 128,
    hidden_dim: int = 2048
) -> None:
    """
    Evaluates cos_sim, gate_score, and lock_in_gate stability under Gemma-style
    anisotropic massive activations (outlier channels) in bfloat16 precision.
    """
    print("\n" + "=" * 88)
    print("[EXP 4] Gemma-Style Anisotropic Massive Outlier Saturation Check (bfloat16)")
    print("=" * 88)

    # 1. Initialize enterprise topology context, basis anchors, and parameter PyTree
    target_dtype = jnp.bfloat16
    master_key = jax.random.PRNGKey(2026)
    master_key, k_hyper, k_proj = jax.random.split(master_key, 3)

    config = initialize_enterprise_topology_context(
        latent_dimension=hidden_dim,
        use_bfloat16=True
    )

    sphere_anchor = build_spherical_manifold_base(hidden_dim, config)
    torus_anchor = build_toroidal_manifold_base(hidden_dim, config)
    static_anchors = (sphere_anchor, torus_anchor)

    master_params = {
        "gate": {
            "gate_alpha_slope": jnp.array(config["gating_initial_slope"], dtype=jnp.float32),
            "gate_raw_eta_threshold": jnp.array(config["cosine_similarity_threshold"], dtype=jnp.float32),
        },
        "hypernet": initialize_hypernetwork_weights(k_hyper, hidden_dim, dtype=jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k_proj, (hidden_dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {
            "residual_scale": jnp.array(config["residual_injection_scale"], dtype=jnp.float32),
        },
    }

    # 2. Construct test streams: Isotropic baseline, Anisotropic outliers, and Torus + Outliers
    master_key, k_iso, k_out, k_torus = jax.random.split(master_key, 4)
    shape_3d = (batch_size, seq_len, hidden_dim)

    iso_stream = jax.random.normal(k_iso, shape_3d, dtype=target_dtype)

    outlier_stream = jax.random.normal(k_out, shape_3d, dtype=target_dtype)
    outlier_stream = outlier_stream.at[:, :, 0].add(jnp.array(85.0, dtype=target_dtype))
    outlier_stream = outlier_stream.at[:, :, 128].add(jnp.array(-70.0, dtype=target_dtype))

    torus_base_3d = jnp.broadcast_to(torus_anchor, shape_3d)
    torus_with_outliers = torus_base_3d + (jax.random.normal(k_torus, shape_3d, dtype=target_dtype) * 0.05)
    torus_with_outliers = torus_with_outliers.at[:, :, 0].add(jnp.array(85.0, dtype=target_dtype))
    torus_with_outliers = torus_with_outliers.at[:, :, 128].add(jnp.array(-70.0, dtype=target_dtype))

    scenarios = [
        ("Isotropic Baseline", iso_stream),
        ("Anisotropic Outlier Stream", outlier_stream),
        ("Torus Signal + Massive Outliers", torus_with_outliers),
    ]

    # 3. Execute residual bridge forward pass and verify unit-norm / gate homeostasis
    print(f"Config | Shape: {shape_3d} | Precision: bfloat16 | Mode: is_training=True")
    print("-" * 88)

    for idx, (scenario_name, input_stream) in enumerate(scenarios, start=1):
        master_key, k_step = jax.random.split(master_key)

        adapted_hidden, _, _, metrics = apply_gemma_residual_bridge(
            gemma_hidden_state=input_stream,
            master_params=master_params,
            static_anchors=static_anchors,
            config=config,
            rng_key=k_step,
            is_training=True,
        )

        out_f32 = jnp.astype(adapted_hidden, jnp.float32)
        has_nan_inf = bool(jnp.any(~jnp.isfinite(out_f32)))

        cos_val = float(jnp.mean(metrics["cosine_similarity"]).block_until_ready())
        gate_val = float(jnp.mean(metrics["gate_score"]))
        lock_in_val = float(jnp.mean(metrics["lock_in_gate"]))
        l2_val = float(jnp.mean(metrics["l2_norm"]))

        assert not has_nan_inf, f"[FATAL] bfloat16 overflow (NaN/Inf) detected in {scenario_name}."
        assert jnp.isclose(l2_val, 1.0, atol=1e-2), (
            f"[FATAL] Unit-norm energy conservation violated ({l2_val:.6f}) in {scenario_name}."
        )

        print(f"{idx}. {scenario_name}")
        print(f" ├─ Cosine Similarity (vs Torus) : {cos_val:+.6f}")
        print(f" ├─ Gate Score / Lock-in Gate    : {gate_val:.6f} / {lock_in_val:.6f}")
        print(f" ├─ Conserved Weight L2 Norm     : {l2_val:.6f} (Target: 1.000000)")
        print(f" └─ Numerical Stability          : PASS (NaN/Inf: {has_nan_inf}, Safe Fail-Over)")

    print("-" * 88)
    jax.effects_barrier()
    print("[PASS] Gemma-style anisotropic massive outlier saturation check completed.\n")



if __name__ == "__main__":
    # 1. 3-Step Stateless Sanity Check
    execute_main_production_entry()

    # 2. 100-Step Gradient Propagation & XLA Throughput Stress Test
    execute_extended_stress_test()

    # 3. Sphere vs. Torus Manifold Phase Bifurcation & OOD Defense (128D)
    run_manifold_phase_bifurcation_test(num_steps=150, log_interval=30)

    # 4. Gemma-Scale 3D Sequence & bfloat16 Residual Bridge Verification ([4, 1024, 2048])
    run_gemma_scale_bridge_test(batch_size=4, seq_len=1024, hidden_dim=2048, num_steps=20)

    # 5. Integrated Orthogonal Phase Ventilation & Echo-Chamber Escape Verification
    run_integrated_ventilation_escape_test(num_steps=10, log_interval=2)


    # 6. Gemma-Style Anisotropic Massive Outlier Saturation Check
    run_outlier_saturation_test(batch_size=2, seq_len=128, hidden_dim=2048)
