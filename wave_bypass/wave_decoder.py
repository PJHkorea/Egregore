# wave_decoder.py   2단계: 단일 파동 디코더
# 멀티헤드 어텐션의 복잡한 인과 스캔이 추가되기 전 순수 파동 디코더의 에너지 보존(L₂ norm)과 
# 푸리에 투영이 정상 작동하는지 독립 검증하기 위한 기준 모델(Reference Oracle)
"""
Advanced Softmax-Bypassing Wave Decoder
File: wave_bypass/wave_decoder.py
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple, Any, Optional
from jax.sharding import PartitionSpec as P, NamedSharding

from .local_rectifier import LocalHomeostaticRectifier


@jax.tree_util.register_pytree_node_class
class UpgradedSoftmaxBypassingDecoder:
    """
    Single-rail wave contraction decoder using 2nd-order Taylor amplification,
    local homeostatic rectification, and Euler orthogonal Fourier bases.

    Note:
        Currently compiled with `static_argnums=(0,)` for standalone execution stability.
        Remove the inner `@partial(jax.jit, ...)` wrapper when fusing into outer `jax.lax.scan` loops.
    """


    def __init__(self, mesh_shape: int = 64, feature_dim: int = 4096, alpha: float = 0.01) -> None:
        if feature_dim % 2 != 0:
            raise ValueError(
                f"[HARDWARE ALIGNMENT ERROR] feature_dim must be an even integer. (Input: {feature_dim})"
            )

        self.mesh_shape = (mesh_shape, mesh_shape) if isinstance(mesh_shape, int) else tuple(mesh_shape)
        self.feature_dim = feature_dim
        self.alpha = alpha
        self.hbar_eff = 1e-6
        self.scale_factor = 1.0 / float(jnp.sqrt(float(self.feature_dim)))
        self.casimir_delta = 1e-4

        self.rectifier = LocalHomeostaticRectifier(
            head_dim=self.feature_dim,
            alpha=self.alpha,
            casimir_delta=self.casimir_delta,
        )

        self.vorticity_omega = jax.lax.stop_gradient(
            jnp.linspace(-jnp.pi, jnp.pi, self.mesh_shape[0], dtype=jnp.float32)
        )

    def tree_flatten(self) -> Tuple[Tuple[jax.Array], Tuple[Any, ...]]:
        children = (self.vorticity_omega,)
        aux_data = (
            self.mesh_shape,
            self.feature_dim,
            self.alpha,
            self.hbar_eff,
            self.scale_factor,
            self.casimir_delta,
            self.rectifier,
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: Tuple[Any, ...], children: Tuple[jax.Array]) -> "UpgradedSoftmaxBypassingDecoder":
        obj = cls.__new__(cls)
        obj.mesh_shape = aux_data[0]
        obj.feature_dim = int(aux_data[1])
        obj.alpha = float(aux_data[2])
        obj.hbar_eff = float(aux_data[3])
        obj.scale_factor = float(aux_data[4])
        obj.casimir_delta = float(aux_data[5])
        obj.rectifier = aux_data[6]
        obj.vorticity_omega = children[0]
        return obj

    @partial(jax.jit, static_argnums=(0,))
    def __call__(
        self,
        clean_manifold_tensor: jax.Array,
        gamma: Optional[jax.Array] = None,
        use_gemma_offset: bool = False,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> jax.Array:
        target_dtype = clean_manifold_tensor.dtype

        # 1. Scale input and clip extreme negative attention masks
        X_scaled = clean_manifold_tensor * jnp.astype(self.scale_factor, target_dtype)
        X_safe = jnp.clip(X_scaled, -50.0, 50.0)

        # 2. Horner's Method 2nd-order polynomial amplification & local rectification
        X_amplified = X_safe * (1.0 + X_safe * (1.0 + 0.5 * X_safe))
        X_rectified = self.rectifier(
            x=X_amplified,
            gamma=gamma,
            use_gemma_offset=use_gemma_offset,
            mesh=mesh,
        )

        # 3. Compute Fourier orthogonal basis in FP32 to preserve phase precision
        half_dim = self.feature_dim // 2
        grid_axis = jnp.arange(half_dim, dtype=jnp.float32) / float(half_dim)
        wave_sin = jnp.sin(self.vorticity_omega[:, None] * grid_axis[None, :])
        wave_cos = jnp.cos(self.vorticity_omega[:, None] * grid_axis[None, :])
        field_wave_T = jnp.concatenate([wave_sin, wave_cos], axis=-1).astype(target_dtype)

        # 4. Barycentric contraction and Euclidean restoration
        purified_guide_stream = jnp.matmul(X_rectified, field_wave_T.T)
        final_attention_rail_input = jnp.matmul(purified_guide_stream, field_wave_T)

        # 5. Branchless non-negative firewall and L2 energy conservation in FP32
        sanitized_fp32 = jnp.maximum(final_attention_rail_input.astype(jnp.float32), 0.0)
        square_sum = jnp.sum(jax.lax.square(sanitized_fp32), axis=-1, keepdims=True)
        safe_square_sum = jnp.maximum(square_sum, self.casimir_delta)
        final_output = (sanitized_fp32 * jax.lax.rsqrt(safe_square_sum + self.hbar_eff)).astype(target_dtype)

        if mesh is not None:
            output_rank = final_output.ndim
            if output_rank == 3:
                out_sharding_spec = P(None, None, "model")
            else:
                out_sharding_spec = P(*(None,) * (output_rank - 1), "model")

            named_out_sharding = NamedSharding(mesh, out_sharding_spec)
            final_output = jax.lax.with_sharding_constraint(final_output, named_out_sharding)

        return final_output


__all__ = ["UpgradedSoftmaxBypassingDecoder"]

