"""
Unit & Hijacker Verification for GQA (Grouped-Query Attention)
and Autoregressive RoPE position_offset Tracking.
File: test_gqa_autoregressive_rope.py
"""

import torch
import torch.nn as nn
import jax
import jax.numpy as jnp

#from wave_bypass import (
#    MultiHeadWaveAttention,
#    WaveKVCache,
#    patch_llama_model_with_wave_attention,
#)


class MockGemma2Attention(nn.Module):
    """Simulates Gemma-2 / LLaMA-3 GQA attention block (16 Q-heads, 4 KV-heads)."""

    def __init__(self, hidden_size: int = 2048, num_heads: int = 16, num_key_value_heads: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_heads
        self.rope_theta = 500000.0  # LLaMA-3 / Long-context RoPE base

        kv_dim = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.zeros(hidden_size))

class MockGemma2Model(nn.Module):
    def __init__(self, hidden_size: int = 2048, num_heads: int = 16, num_kv_heads: int = 4):
        super().__init__()
        self.self_attn = MockGemma2Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
        )

    def forward(self, x, past_key_value=None):
        return self.self_attn(hidden_states=x, past_key_value=past_key_value, use_cache=True)

def run_gqa_and_offset_tests():
    print("=" * 86)
    print("[VERIFY] GQA (16Q : 4KV) & Autoregressive RoPE position_offset Check")
    print("=" * 86)

    # 1. Pure JAX GQA & position_offset Phase Separation Test
    key = jax.random.PRNGKey(20261211)
    dtype = jnp.bfloat16
    batch_size, seq_len = 2, 10
    embed_dim, num_heads, num_kv_heads = 2048, 16, 4
    head_dim = embed_dim // num_heads
    kv_dim = num_kv_heads * head_dim

    mhwa = MultiHeadWaveAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        mesh_shape=64,
        rope_base=500000.0,
        half_split=True,
    )

    q_prefill = jax.random.normal(key, (batch_size, seq_len, embed_dim), dtype=dtype)
    k_prefill = jax.random.normal(key, (batch_size, seq_len, kv_dim), dtype=dtype)
    v_prefill = jax.random.normal(key, (batch_size, seq_len, kv_dim), dtype=dtype)

    _, vessel_prefill = mhwa(q_prefill, k_prefill, v_prefill, position_offset=0)
    assert vessel_prefill.shape == (batch_size, num_heads, 64, head_dim)

    # Generate 11th token (index 10) vs buggy offset=0
    q_next = jax.random.normal(key, (batch_size, 1, embed_dim), dtype=dtype)
    k_next = jax.random.normal(key, (batch_size, 1, kv_dim), dtype=dtype)
    v_next = jax.random.normal(key, (batch_size, 1, kv_dim), dtype=dtype)

    out_with_offset, vessel_next = mhwa(
        q_next, k_next, v_next, history_vessel=vessel_prefill, position_offset=10
    )
    out_zero_offset, _ = mhwa(
        q_next, k_next, v_next, history_vessel=vessel_prefill, position_offset=0
    )

    offset_diff = float(
        jnp.mean(jnp.abs(out_with_offset.astype(jnp.float32) - out_zero_offset.astype(jnp.float32)))
    )
    assert offset_diff > 1e-3, "position_offset did not shift RoPE phase!"
    assert not jnp.isnan(out_with_offset).any()
    print(f"[PASS] 1. JAX GQA (16Q:4KV) & Offset Phase Shift | Diff(pos=10 vs pos=0): {offset_diff:.6f}")

    # 2. PyTorch Hijacker GQA & seen_tokens Tracking Test
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MockGemma2Model(
        hidden_size=embed_dim, num_heads=num_heads, num_kv_heads=num_kv_heads
    ).to(device=device, dtype=torch.bfloat16)

    model = patch_llama_model_with_wave_attention(model, mesh_shape=64, alpha=0.01)
    model.eval()

    x_prompt = torch.randn(batch_size, 12, embed_dim, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        _, _, cache_1 = model(x_prompt, past_key_value=None)
        assert isinstance(cache_1, WaveKVCache) and cache_1.seen_tokens == 12

        # Step 2: 3 new tokens -> seen_tokens must accumulate to 15
        x_gen = torch.randn(batch_size, 3, embed_dim, device=device, dtype=torch.bfloat16)
        out_gen, _, cache_2 = model(x_gen, past_key_value=cache_1)
        assert cache_2.seen_tokens == 15
        assert tuple(cache_2.vessel_tensor.shape) == (batch_size, num_heads, 64, head_dim)
        assert not torch.isnan(out_gen).any()

    print(
        f"[PASS] 2. Hijacker GQA & seen_tokens Tracking | "
        f"Tokens: 12 -> {cache_2.seen_tokens} | Vessel: {tuple(cache_2.vessel_tensor.shape)}"
    )

    # 3. Chunked Causal Ordering & Cross-Chunk Future Leakage Check (T=70 > chunk_size=64)
    q_c, k_c, v_c = [
        jax.random.normal(key, (1, 70, d), dtype=dtype) for d in (embed_dim, kv_dim, kv_dim)
    ]
    out_orig, _ = mhwa(q_c, k_c, v_c)
    out_mod, _ = mhwa(q_c, k_c.at[:, -1, :].set(50.0), v_c.at[:, -1, :].set(50.0))
    leak_diff = float(jnp.max(jnp.abs(out_orig[:, :-1, :] - out_mod[:, :-1, :])))
    assert leak_diff == 0.0, f"Future token leaked into past: {leak_diff}"
    print(f"[PASS] 3. Chunked Causal Ordering (T=70) | Max Future Leakage: {leak_diff:.6f}")

    print("-" * 86)
    print("[SUCCESS] GQA, Autoregressive RoPE Offset & Causal Scan Verified Cleanly!")


if __name__ == "__main__":
    run_gqa_and_offset_tests()
