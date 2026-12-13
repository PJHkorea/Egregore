"""
Unit Verification Suite for Hardened wave_bypass Subpackage
File: wave_bypass/test_wave_bypass_modules.py
"""

import jax
import jax.numpy as jnp

#from wave_bypass import (
#    LocalHomeostaticRectifier,
#    TorusTopologyRotaryEmbedding,
#    HomeostaticTaylorGluCore,
#    UpgradedSoftmaxBypassingDecoder,
#    MultiHeadWaveAttention,
#    auto_bootstrap_hardware_mesh,
#)


def run_wave_bypass_unit_tests():
    print("=" * 84)
    print("[UNIT TEST] wave_bypass Hardened Modules Verification (bfloat16 & JIT)")
    print("=" * 84)

    key = jax.random.PRNGKey(20261211)
    dtype = jnp.bfloat16
    batch_size, num_heads, seq_len, head_dim = 2, 16, 1024, 128
    embed_dim = num_heads * head_dim  # 2048

    # 1. LocalHomeostaticRectifier (Gemma 1.0 + gamma offset & outlier test)
    rectifier = LocalHomeostaticRectifier(head_dim=head_dim)
    x_outlier = jax.random.normal(key, (batch_size, num_heads, seq_len, head_dim), dtype=dtype) * 80.0
    gamma_small = jnp.full((1, num_heads, 1, head_dim), -0.002, dtype=dtype)

    jit_rect = jax.jit(lambda x, g: rectifier(x, gamma=g, use_gemma_offset=True))
    out_rect = jit_rect(x_outlier, gamma_small)
    assert not jnp.isnan(out_rect).any() and not jnp.isinf(out_rect).any()
    print(f"[PASS] 1. LocalHomeostaticRectifier | Shape: {out_rect.shape} | Max Abs: {float(jnp.max(jnp.abs(out_rect))):.4f}")

    # 2. TorusTopologyRotaryEmbedding (Long-context seq_len=1024 bfloat16 phase check)
    rope = TorusTopologyRotaryEmbedding(head_dim=head_dim)
    x_rope = jax.random.normal(key, (batch_size, num_heads, seq_len, head_dim), dtype=dtype)
    seq_idx = jnp.arange(seq_len, dtype=jnp.float32)

    jit_rope = jax.jit(lambda x, idx: rope(x, idx))
    out_rope = jit_rope(x_rope, seq_idx)
    # Check that position 512 and 513 do not collapse due to bfloat16 index tearing
    pos_diff = float(jnp.mean(jnp.abs(out_rope[:, :, 512, :].astype(jnp.float32) - out_rope[:, :, 513, :].astype(jnp.float32))))
    assert pos_diff > 1e-3 and not jnp.isnan(out_rope).any()
    print(f"[PASS] 2. TorusTopologyRotaryEmbedding | Pos(512 vs 513) Diff: {pos_diff:.6f}")

    # 3. HomeostaticTaylorGluCore (Massive +15.0 spike clamping check)
    glu = HomeostaticTaylorGluCore(hidden_dim=embed_dim)
    gate_spike = jnp.full((batch_size, seq_len, embed_dim), 15.0, dtype=dtype)
    up_stream = jnp.ones((batch_size, seq_len, embed_dim), dtype=dtype)

    jit_glu = jax.jit(lambda g, u: glu(g, u))
    out_glu = jit_glu(gate_spike, up_stream)
    max_glu = float(jnp.max(jnp.abs(out_glu)))
    assert max_glu <= 10.0 and not jnp.isnan(out_glu).any()
    print(f"[PASS] 3. HomeostaticTaylorGluCore | Spike Clamped Max: {max_glu:.4f} (Limit: 10.0)")

    # 4. UpgradedSoftmaxBypassingDecoder (Single-rail contraction check)
    decoder = UpgradedSoftmaxBypassingDecoder(mesh_shape=64, feature_dim=embed_dim)
    x_dec = jax.random.normal(key, (batch_size, 128, embed_dim), dtype=dtype)
    out_dec = decoder(x_dec)
    assert out_dec.shape == x_dec.shape and not jnp.isnan(out_dec).any()
    print(f"[PASS] 4. UpgradedSoftmaxBypassingDecoder | Output Shape: {out_dec.shape}")

    # 5. MultiHeadWaveAttention (O(1) KV-Vessel accumulation & gamma docking check)
    mhwa = MultiHeadWaveAttention(embed_dim=embed_dim, num_heads=num_heads, mesh_shape=64)
    q = jax.random.normal(key, (batch_size, 128, embed_dim), dtype=dtype)
    k = jax.random.normal(key, (batch_size, 128, embed_dim), dtype=dtype)
    v = jax.random.normal(key, (batch_size, 128, embed_dim), dtype=dtype)
    gamma_1d = jnp.zeros((embed_dim,), dtype=dtype)

    out_1, vessel_1 = mhwa(q, k, v, gamma=gamma_1d, use_gemma_offset=True)
    # Incremental single-token step
    q_step = jax.random.normal(key, (batch_size, 1, embed_dim), dtype=dtype)
    out_2, vessel_2 = mhwa(q_step, q_step, q_step, gamma=gamma_1d, use_gemma_offset=True, history_vessel=vessel_1)
    assert vessel_1.shape == vessel_2.shape == (batch_size, num_heads, 64, head_dim)
    assert not jnp.isnan(out_2).any()
    print(f"[PASS] 5. MultiHeadWaveAttention | O(1) Vessel Shape: {vessel_2.shape}")

    print("-" * 84)
    print("[SUCCESS] All wave_bypass unit modules verified cleanly!")


if __name__ == "__main__":
    run_wave_bypass_unit_tests()
