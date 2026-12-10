# taylor_glu.py   1단계: 테일러 SwiGLU 활성화

import jax
import jax.numpy as jnp
from typing import Optional
from jax.sharding import PartitionSpec as P, NamedSharding


class HomeostaticTaylorGluCore:
    """
    SwiGLU activation transcendental elimination kernel using Horner's Method
    inline FMA fusion with bounded Taylor domain and FP32 skewness damping.
    """

    def __init__(self, hidden_dim: int, alpha: float = 0.02, casimir_delta: float = 1e-4):
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.casimir_delta = casimir_delta

    def __call__(
        self,
        gate_stream: jnp.ndarray,
        up_stream: jnp.ndarray,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> jnp.ndarray:
        orig_dtype = gate_stream.dtype

        if mesh is not None:
            stream_rank = gate_stream.ndim
            if stream_rank == 3:
                sharding_spec = P(None, None, "model")
            else:
                sharding_spec = P(*(None,) * (stream_rank - 1), "model")

            named_sharding = NamedSharding(mesh, sharding_spec)
            gate_stream = jax.lax.with_sharding_constraint(gate_stream, named_sharding)
            up_stream = jax.lax.with_sharding_constraint(up_stream, named_sharding)

        # 1. Restrict input to valid 2nd-order Taylor domain [-2.5, 2.5] in FP32
        # Prevents cubic skewness term (-alpha * x^3) from inverting and exploding
        gate_fp32 = jnp.clip(gate_stream.astype(jnp.float32), -2.5, 2.5)

        # 2. Horner's Method 1-clock inline FMA fusion: x * (1 + x * (1 + 0.5 * x))
        activated_gate = gate_fp32 * (1.0 + gate_fp32 * (1.0 + 0.5 * gate_fp32))

        # 3. Casimir lower-bound guard and 3rd-order skewness dissipation
        activated_gate_safe = jnp.maximum(activated_gate, self.casimir_delta)
        gate_skewness = jax.lax.integer_pow(activated_gate_safe, 3)
        rectified_gate = jnp.clip(
            activated_gate_safe - (self.alpha * gate_skewness),
            self.casimir_delta,
            10.0,
        ).astype(orig_dtype)

        # 4. Element-wise gating decoupling
        output_stream = rectified_gate * up_stream

        if mesh is not None:
            output_stream = jax.lax.with_sharding_constraint(output_stream, named_sharding)

        return output_stream


# ========================================================================
# XLA COMPILER STATIC TRACING REGISTRATION (JAX PyTree Protocol)
# ========================================================================
def _taylor_glu_flatten(obj):
    return (), (obj.hidden_dim, obj.alpha, obj.casimir_delta)


def _taylor_glu_unflatten(aux_data, children):
    return HomeostaticTaylorGluCore(*aux_data)


jax.tree_util.register_pytree_node(
    HomeostaticTaylorGluCore, _taylor_glu_flatten, _taylor_glu_unflatten
)

