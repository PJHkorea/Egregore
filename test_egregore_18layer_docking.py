import sys
import time
import jax
import jax.numpy as jnp

import CR_egregore_jax_test_v5_4_ventilation as eng


def run_cascading_smoke_test(bridge_fn, layer_params, anchors, cfg, layers=18):
    """[P1] Validates unit-norm energy conservation (L2 Norm) across 18 cascaded layers (Gemma-2B depth)."""
    stream = jax.random.normal(
        jax.random.PRNGKey(7), (2, 256, 2048), dtype=jnp.bfloat16
    )

    def step_fn(carry, p_layer):
        out, _, _, m = bridge_fn(carry, p_layer, anchors, cfg, None, False)
        return out, m["l2_norm"]

    final_stream, norms = jax.lax.scan(step_fn, stream, layer_params)
    has_nan = bool(jnp.any(jnp.isnan(final_stream)) or jnp.any(jnp.isinf(final_stream)))
    return has_nan, float(jnp.min(norms)), float(jnp.max(norms))


def run_cascading_backward_benchmark(bridge_fn, layer_params, anchors, cfg, rng_key, layers=18):
    """[P2] Benchmarks multi-layer backpropagation gradient L2 norm and XLA compile/execution latency."""
    x = jax.random.normal(rng_key, (2, 256, 2048), dtype=jnp.bfloat16)
    target = jnp.ones_like(x, dtype=jnp.float32) * 0.05

    def loss_fn(params_stack, batch_x, step_key):
        keys = jax.random.split(step_key, layers)

        def scan_body(carry, xs):
            p_layer, k_layer = xs
            out, _, _, _ = bridge_fn(carry, p_layer, anchors, cfg, k_layer, True)
            return out, None

        final_out, _ = jax.lax.scan(scan_body, batch_x, (params_stack, keys))
        return jnp.mean(jnp.square(final_out.astype(jnp.float32) - target))

    grad_step = jax.jit(jax.value_and_grad(loss_fn))

    # 1. Measure XLA compilation and warmup latency
    t0 = time.perf_counter()
    loss_val, grads = grad_step(layer_params, x, rng_key)
    loss_val.block_until_ready()
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Measure steady-state step throughput and global gradient L2 norm
    t1 = time.perf_counter()
    for _ in range(5):
        loss_val, grads = grad_step(layer_params, x, rng_key)
    loss_val.block_until_ready()
    step_ms = ((time.perf_counter() - t1) / 5.0) * 1000.0

    leaves = jax.tree_util.tree_leaves(grads)
    grad_norm = jnp.sqrt(
        sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves)
    )
    return float(loss_val), float(grad_norm), compile_ms, step_ms


def run_bypass_docking_smoke_test(bridge_fn, params, anchors, cfg, rng_key):
    """[P3] Verifies RMS-proportional intervention invariance under extreme 240x Taylor wave amplitude swings."""
    k1, k2 = jax.random.split(rng_key, 2)
    base_wave = jax.random.normal(k1, (2, 256, 2048), dtype=jnp.float32)

    # Simulate 2nd-order Taylor polynomial wave amplitude surges from jax-softmax-bypass (0.05x to 12.0x)
    token_amplitudes = jnp.linspace(0.05, 12.0, 256, dtype=jnp.float32)[None, :, None]
    taylor_wave_stream = (base_wave * token_amplitudes).astype(jnp.bfloat16)

    # Execute Egregore residual bridge docking (is_training=True)
    adapted_stream, _, _, metrics = bridge_fn(
        taylor_wave_stream, params, anchors, cfg, k2, True
    )

    # Verify stability of the Relative Intervention Ratio (delta_rms / in_rms)
    in_rms = jnp.sqrt(
        jnp.mean(jnp.square(taylor_wave_stream.astype(jnp.float32)), axis=-1)
    )
    delta_rms = jnp.sqrt(
        jnp.mean(
            jnp.square(
                adapted_stream.astype(jnp.float32) - taylor_wave_stream.astype(jnp.float32)
            ),
            axis=-1,
        )
    )
    rel_ratio = delta_rms / (in_rms + 1e-7)

    has_nan = bool(jnp.any(jnp.isnan(adapted_stream)) or jnp.any(jnp.isinf(adapted_stream)))
    l2_mean = float(jnp.mean(metrics["l2_norm"]))
    return has_nan, l2_mean, float(jnp.min(rel_ratio)), float(jnp.max(rel_ratio))


def run_full_suite(engine_module, dim=2048, layers=18):
    print("=" * 84)
    print(f"[SUITE] Egregore x Gemma-2B ({layers} Layers, D={dim}) Cascading & Docking Test")
    print("=" * 84)

    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(42), 3)
    cfg = engine_module.initialize_enterprise_topology_context(dim, True)
    bases = (
        engine_module.build_spherical_manifold_base(dim, cfg),
        engine_module.build_toroidal_manifold_base(dim, cfg),
    )

    p1 = {
        "gate": {
            "gate_alpha_slope": jnp.float32(5.0),
            "gate_raw_eta_threshold": jnp.float32(0.85),
        },
        "hypernet": engine_module.initialize_hypernetwork_weights(k1, dim, jnp.float32),
        "notch_filter": {
            "projector_weight": jax.random.normal(k2, (dim, 1), dtype=jnp.float32) * 0.02,
            "projector_bias": jnp.zeros((1,), dtype=jnp.float32),
        },
        "bridge": {"residual_scale": jnp.float32(0.01)},
    }

    # Stack single-layer parameter PyTree across the target layer depth
    p_stack = jax.tree_util.tree_map(
        lambda x: jnp.repeat(jnp.asarray(x)[None], layers, axis=0), p1
    )

    # Execute P1: Multi-layer forward cascading energy check
    p1_nan, p1_min, p1_max = run_cascading_smoke_test(
        engine_module.apply_gemma_residual_bridge, p_stack, bases, cfg, layers
    )
    print(f"[P1: {layers}-Layer Forward] NaN/Inf: {p1_nan} | L2 Norm Range: {p1_min:.6f} ~ {p1_max:.6f}")

    # Execute P2: Multi-layer backpropagation and XLA throughput benchmark
    loss_val, grad_norm, compile_ms, step_ms = run_cascading_backward_benchmark(
        engine_module.apply_gemma_residual_bridge, p_stack, bases, cfg, k0, layers
    )
    print(
        f"[P2: {layers}-Layer Backprop] Loss: {loss_val:.6f} | Grad L2 Norm: {grad_norm:.6f} | "
        f"Compile: {compile_ms:.1f} ms | Step: {step_ms:.2f} ms"
    )

    # Execute P3: High-variance Taylor wave docking invariance check
    p3_nan, p3_l2, rel_min, rel_max = run_bypass_docking_smoke_test(
        engine_module.apply_gemma_residual_bridge, p1, bases, cfg, k0
    )
    print(
        f"[P3: Bypass Wave Docking] NaN/Inf: {p3_nan} | Core L2: {p3_l2:.6f} | "
        f"Rel. Intervention Ratio: {rel_min:.5f} ~ {rel_max:.5f}"
    )
    print("=" * 84)


if __name__ == "__main__":
    run_full_suite(eng, dim=2048, layers=18)


#import sys

#if __name__ == "__main__":
#    current_notebook_env = sys.modules[__name__]
#    run_full_suite(current_notebook_env, dim=2048, layers=18)
