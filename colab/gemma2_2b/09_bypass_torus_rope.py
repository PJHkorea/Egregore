# torus_rope.py  1단계: 닫힌 토러스 위치 인코딩

import jax
import jax.numpy as jnp
from typing import Tuple, Optional
from jax.sharding import PartitionSpec as P, NamedSharding


class TorusTopologyRotaryEmbedding:
    """
    Closed torus manifold Rotary Position Embedding (RoPE) kernel with
    FP32 phase angle confinement, supporting both HuggingFace half-split
    (Gemma/LLaMA) and adjacent interleaved pairing.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 131072,
        base: float = 10000.0,
        torus_radius: float = 1.0,
        half_split: bool = True,
    ):
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.torus_radius = torus_radius
        self.half_split = half_split

        # Static factorization of inverse base frequencies in FP32
        freqs = jnp.arange(0, self.head_dim, 2, dtype=jnp.float32)[: (self.head_dim // 2)]
        self.inv_freq = 1.0 / (self.base ** (freqs / float(self.head_dim)))

    def _apply_torus_manifold(self, seq_idx: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        # Force FP32 computation to prevent phase tearing on long contexts (seq_len >= 256)
        seq_idx_fp32 = seq_idx.astype(jnp.float32)
        raw_theta = jnp.outer(seq_idx_fp32, self.inv_freq)
        torus_theta = jax.lax.rem(raw_theta, 2.0 * jnp.pi)

        cos_backbone = jnp.cos(torus_theta) * self.torus_radius
        sin_backbone = jnp.sin(torus_theta) * self.torus_radius

        if self.half_split:
            # HuggingFace Gemma / LLaMA standard: [cos_0..d/2, cos_0..d/2]
            cos_cached = jnp.concatenate([cos_backbone, cos_backbone], axis=-1)
            sin_cached = jnp.concatenate([sin_backbone, sin_backbone], axis=-1)
        else:
            # Adjacent interleaved pairing: [cos_0, cos_0, cos_1, cos_1, ...]
            cos_cached = jnp.repeat(cos_backbone, 2, axis=-1)
            sin_cached = jnp.repeat(sin_backbone, 2, axis=-1)

        return cos_cached, sin_cached

    def __call__(
        self,
        stream: jnp.ndarray,
        seq_idx: jnp.ndarray,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> jnp.ndarray:
        orig_dtype = stream.dtype

        if mesh is not None:
            stream_rank = stream.ndim
            if stream_rank == 4:
                sharding_spec = P(None, "model", None, None)
            else:
                sharding_spec = P(*(None,) * (stream_rank - 3), "model", None, None)

            named_sharding = NamedSharding(mesh, sharding_spec)
            stream = jax.lax.with_sharding_constraint(stream, named_sharding)

        # Compute FP32 torus manifolds and cast to match stream precision
        cos_vessel, sin_vessel = self._apply_torus_manifold(seq_idx)
        cos_vessel = jnp.expand_dims(jnp.expand_dims(cos_vessel, 0), 0).astype(orig_dtype)
        sin_vessel = jnp.expand_dims(jnp.expand_dims(sin_vessel, 0), 0).astype(orig_dtype)

        if self.half_split:
            # HuggingFace Gemma / LLaMA standard half-split rotation: [-x_back, x_front]
            half_dim = self.head_dim // 2
            x_front = stream[..., :half_dim]
            x_back = stream[..., half_dim:]
            rotated_stream = jnp.concatenate([-x_back, x_front], axis=-1)
        else:
            # Register-free inline adjacent complex phase rolling: [-x1, x0]
            orig_shape = stream.shape
            reshaped_stream = stream.reshape(orig_shape[:-1] + (self.head_dim // 2, 2))
            x0 = reshaped_stream[..., 0]
            x1 = reshaped_stream[..., 1]
            rotated_stream = jnp.stack([-x1, x0], axis=-1).reshape(orig_shape)

        embedded_stream = (stream * cos_vessel) + (rotated_stream * sin_vessel)

        if mesh is not None:
            embedded_stream = jax.lax.with_sharding_constraint(embedded_stream, named_sharding)

        return embedded_stream


# ========================================================================
# XLA COMPILER STATIC TRACING REGISTRATION (JAX PyTree Protocol)
# ========================================================================
def _torus_rope_flatten(obj):
    return (), (obj.head_dim, obj.max_seq_len, obj.base, obj.torus_radius, obj.half_split)


def _torus_rope_unflatten(aux_data, children):
    return TorusTopologyRotaryEmbedding(*aux_data)


jax.tree_util.register_pytree_node(
    TorusTopologyRotaryEmbedding, _torus_rope_flatten, _torus_rope_unflatten
)
