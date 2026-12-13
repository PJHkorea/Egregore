# local_rectifier.py    1단계: 온칩 로컬 정규화기

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, NamedSharding
from typing import Optional


class LocalHomeostaticRectifier:
    """
    On-chip register normalization kernel with FP32 precision guardrails
    and branchless LLaMA/Gemma weight hijacking support.
    """

    def __init__(self, head_dim: int, alpha: float = 0.05, casimir_delta: float = 1e-4):
        self.head_dim = head_dim
        self.alpha = alpha
        self.casimir_delta = casimir_delta

    def __call__(
        self,
        x: jnp.ndarray,
        gamma: Optional[jnp.ndarray] = None,
        use_gemma_offset: bool = False,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> jnp.ndarray:
        orig_dtype = x.dtype

        # 1. Bound extreme values and promote to FP32 for safe rsqrt gradients
        x_fp32 = jnp.clip(x.astype(jnp.float32), -50.0, 50.0)
        energy = jnp.maximum(jax.lax.square(x_fp32), self.casimir_delta)
        x_norm = x_fp32 * jax.lax.rsqrt(energy)

        # 2. Apply 3rd-order skewness damping and cast back to native dtype
        skew = jax.lax.integer_pow(x_norm, 3)
        rectified = (x_norm - (self.alpha * skew)).astype(orig_dtype)

        if gamma is None:
            return rectified

        # 3. Preserve small Gemma offsets in FP32 before applying scale
        g_fp32 = gamma.astype(jnp.float32)
        scale = jnp.where(use_gemma_offset, 1.0 + g_fp32, g_fp32).astype(orig_dtype)

        if mesh is not None:
            spec = P("model") if scale.ndim == 1 else P(*(None,) * (scale.ndim - 1), "model")
            scale = jax.lax.with_sharding_constraint(scale, NamedSharding(mesh, spec))

        return rectified * scale


# ========================================================================
# XLA COMPILER STATIC TRACING REGISTRATION (JAX PyTree Protocol)
# ========================================================================
def _rectifier_flatten(obj):
    # Isolates static parameters into auxiliary data to bypass redundant gradient trajectory scans.
    return (), (obj.head_dim, obj.alpha, obj.casimir_delta)


def _rectifier_unflatten(aux_data, children):
    # Atomic reconstruction of the instance metadata structure over the backward tracking graph.
    return LocalHomeostaticRectifier(*aux_data)


jax.tree_util.register_pytree_node(
    LocalHomeostaticRectifier, _rectifier_flatten, _rectifier_unflatten
)
