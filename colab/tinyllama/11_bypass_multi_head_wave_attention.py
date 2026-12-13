#multi_head_wave_attention.py     3단계: 멀티헤드 파동 어텐션

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple, Any, Optional
from jax.sharding import PartitionSpec as P, NamedSharding

#from .wave_decoder import UpgradedSoftmaxBypassingDecoder
#from .local_rectifier import LocalHomeostaticRectifier
#from .torus_rope import TorusTopologyRotaryEmbedding
#from .spmd_lanes import verify_context_vessel_sharding_coherence


@jax.tree_util.register_pytree_node_class
class MultiHeadWaveAttention:
    """
    Multi-Head & Grouped-Query (GQA) Wave-Attention Block with O(1) incremental
    KV-vessel accumulation, FP32 torus rotary phase confinement, and weight hijacking.
    """

    def __init__(
        self,
        embed_dim: int = 4096,
        num_heads: int = 32,
        num_kv_heads: Optional[int] = None,
        mesh_shape: int = 64,
        alpha: float = 0.01,
        rope_base: float = 10000.0,
        half_split: bool = True,
        head_dim: Optional[int] = None,
    ) -> None:
        if head_dim is None:
            if embed_dim % num_heads != 0:
                raise ValueError(
                    f"[ALIGNMENT ERROR] embed_dim({embed_dim}) must be a multiple of num_heads({num_heads})."
                )
            self.head_dim = embed_dim // num_heads
        else:
            self.head_dim = int(head_dim)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"[GQA ERROR] num_heads({self.num_heads}) must be divisible by num_kv_heads({self.num_kv_heads})."
            )
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        if self.head_dim % 2 != 0:
            raise ValueError(
                f"[HARDWARE ALIGNMENT ERROR] head_dim({self.head_dim}) must be an even integer."
            )

        self.mesh_shape = (
            (mesh_shape, mesh_shape) if isinstance(mesh_shape, int) else tuple(mesh_shape)
        )
        self.alpha = alpha
        self.hbar_eff = 1e-6
        self.casimir_delta = 1e-4

        self.rectifier = LocalHomeostaticRectifier(
            head_dim=self.head_dim,
            alpha=self.alpha,
            casimir_delta=self.casimir_delta,
        )

        self.torus_rope = TorusTopologyRotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=131072,
            base=rope_base,
            torus_radius=1.0,
            half_split=half_split,
        )

        decoder_mesh_target = (
            self.mesh_shape[0] if isinstance(self.mesh_shape, tuple) else self.mesh_shape
        )
        self.decoders = [
            UpgradedSoftmaxBypassingDecoder(
                mesh_shape=decoder_mesh_target,
                feature_dim=self.head_dim,
                alpha=self.alpha,
            )
            for _ in range(self.num_heads)
        ]

        self.vorticity_omega_mesh = jax.lax.stop_gradient(
            jnp.stack([decoder.vorticity_omega for decoder in self.decoders], axis=0)
        )


    # ========================================================================
    # XLA DISTRIBUTED SPMD DE-SERIALIZATION INTERLOCK (JAX PyTree Node Class)
    # ========================================================================
    def tree_flatten(self) -> Tuple[Tuple[jax.Array], Tuple[Any, ...]]:
        children = (self.vorticity_omega_mesh,)
        aux_data = (
            self.embed_dim,
            self.num_heads,
            self.head_dim,
            self.mesh_shape,
            self.alpha,
            self.hbar_eff,
            self.casimir_delta,
            self.rectifier,
            self.torus_rope,
            self.num_kv_heads,
            self.num_kv_groups,
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(
        cls, aux_data: Tuple[Any, ...], children: Tuple[jax.Array]
    ) -> "MultiHeadWaveAttention":
        mesh_shape_aux = aux_data[3]
        mesh_shape_raw = (
            (int(mesh_shape_aux[0]), int(mesh_shape_aux[1]))
            if isinstance(mesh_shape_aux, (tuple, list))
            else (int(mesh_shape_aux), int(mesh_shape_aux))
        )

        obj = cls.__new__(cls)
        obj.embed_dim = int(aux_data[0])
        obj.num_heads = int(aux_data[1])
        obj.head_dim = int(aux_data[2])
        obj.mesh_shape = mesh_shape_raw
        obj.alpha = float(aux_data[4])
        obj.hbar_eff = float(aux_data[5])
        obj.casimir_delta = float(aux_data[6])
        obj.rectifier = aux_data[7]
        obj.torus_rope = aux_data[8]
        obj.num_kv_heads = int(aux_data[9])
        obj.num_kv_groups = int(aux_data[10])
        obj.vorticity_omega_mesh = children[0]

        decoder_mesh_target = (
            obj.mesh_shape[0] if isinstance(obj.mesh_shape, tuple) else obj.mesh_shape
        )
        obj.decoders = [
            UpgradedSoftmaxBypassingDecoder(
                mesh_shape=decoder_mesh_target,
                feature_dim=obj.head_dim,
                alpha=obj.alpha,
            )
            for _ in range(obj.num_heads)
        ]
        return obj


    @partial(jax.jit, static_argnums=(0,))
    def __call__(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        mask: Optional[jax.Array] = None,
        gamma: Optional[jax.Array] = None,
        use_gemma_offset: bool = False,
        history_vessel: Optional[jax.Array] = None,
        position_offset: int = 0,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        batch_size, seq_len, _ = q.shape

        # 1. Reshape and transpose to 4D (supports both MHA and GQA K/V layouts)
        q_h = q.reshape((batch_size, seq_len, self.num_heads, self.head_dim)).transpose((0, 2, 1, 3))
        k_h = k.reshape((batch_size, seq_len, self.num_kv_heads, self.head_dim)).transpose((0, 2, 1, 3))
        v_h = v.reshape((batch_size, seq_len, self.num_kv_heads, self.head_dim)).transpose((0, 2, 1, 3))

        if self.num_kv_groups > 1:
            k_h = jnp.repeat(k_h, self.num_kv_groups, axis=1)
            v_h = jnp.repeat(v_h, self.num_kv_groups, axis=1)

        # 2. Attention mask zero-out (compile-time None guard)
        if mask is not None:
            k_h = jnp.where(mask, k_h, 0.0)
            v_h = jnp.where(mask, v_h, 0.0)

        # 3. Torus positional phase embedding with autoregressive position_offset
        seq_idx = jnp.arange(seq_len, dtype=jnp.float32) + jnp.astype(position_offset, jnp.float32)
        q_h = self.torus_rope(stream=q_h, seq_idx=seq_idx, mesh=mesh)
        k_h = self.torus_rope(stream=k_h, seq_idx=seq_idx, mesh=mesh)

        return self._execute_wave_integration(
            q_h,
            k_h,
            v_h,
            gamma=gamma,
            use_gemma_offset=use_gemma_offset,
            history_vessel=history_vessel,
            mesh=mesh,
        )


    @staticmethod
    def _chunked_causal_wave_scan(
        q_wave: jax.Array,
        k_wave: jax.Array,
        v_h: jax.Array,
        init_state: Optional[jax.Array] = None,
        chunk_size: int = 64,
    ) -> Tuple[jax.Array, jax.Array]:
        b, h, t, m = q_wave.shape
        d = v_h.shape[-1]
        orig_dtype = q_wave.dtype
        init_fp32 = (
            jnp.zeros((b, h, m, d), dtype=jnp.float32)
            if init_state is None
            else init_state.astype(jnp.float32)
        )

        if t == 1:
            delta_kv = jnp.einsum("bhtm,bhtd->bhmd", k_wave, v_h, preferred_element_type=jnp.float32)
            final_vessel_fp32 = init_fp32 + delta_kv
            out = jnp.einsum(
                "bhtm,bhmd->bhtd",
                q_wave,
                final_vessel_fp32.astype(orig_dtype),
                preferred_element_type=jnp.float32,
            ).astype(orig_dtype)
            return out, final_vessel_fp32.astype(orig_dtype)

        pad_len = (chunk_size - (t % chunk_size)) % chunk_size
        if pad_len > 0:
            q_wave = jnp.pad(q_wave, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
            k_wave = jnp.pad(k_wave, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
            v_h = jnp.pad(v_h, ((0, 0), (0, 0), (0, pad_len), (0, 0)))

        n_chunks = (t + pad_len) // chunk_size
        qc = q_wave.reshape(b, h, n_chunks, chunk_size, m)
        kc = k_wave.reshape(b, h, n_chunks, chunk_size, m)
        vc = v_h.reshape(b, h, n_chunks, chunk_size, d)

        chunk_kv = jnp.einsum("bhncm,bhncd->bhnmd", kc, vc, preferred_element_type=jnp.float32)
        cum_kv = jnp.cumsum(chunk_kv, axis=2)
        final_vessel = (init_fp32 + cum_kv[:, :, -1]).astype(orig_dtype)
        prev_states = jnp.concatenate(
            [init_fp32[:, :, None], cum_kv[:, :, :-1] + init_fp32[:, :, None]],
            axis=2,
        ).astype(orig_dtype)

        causal_mask = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.bool_))
        intra_scores = jnp.where(
            causal_mask,
            jnp.einsum("bhncm,bhnkm->bhnck", qc, kc, preferred_element_type=jnp.float32),
            0.0,
        ).astype(orig_dtype)
        out_chunks = (
            jnp.einsum("bhnck,bhnkd->bhncd", intra_scores, vc, preferred_element_type=jnp.float32)
            + jnp.einsum("bhncm,bhnmd->bhncd", qc, prev_states, preferred_element_type=jnp.float32)
        ).astype(orig_dtype)

        return out_chunks.reshape(b, h, t + pad_len, d)[:, :, :t, :], final_vessel

    def _execute_wave_integration(
        self,
        q_h: jax.Array,
        k_h: jax.Array,
        v_h: jax.Array,
        gamma: Optional[jax.Array] = None,
        use_gemma_offset: bool = False,
        history_vessel: Optional[jax.Array] = None,
        mesh: Optional[jax.sharding.Mesh] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        batch_size, _, seq_len, _ = q_h.shape
        target_dtype = q_h.dtype

        # Reshape 1D gamma to 4D [1, num_heads, 1, head_dim] only when sizes match (e.g., LLaMA/Gemma-1)
        attn_inner_dim = self.num_heads * self.head_dim
        gamma_4d = (
            gamma.reshape((1, self.num_heads, 1, self.head_dim))
            if (gamma is not None and gamma.size == attn_inner_dim)
            else None
        )

        # 1. Reconstruction of Fourier Orthogonal Bases
        omega_grid = self.vorticity_omega_mesh[None, :, :, None]
        half_d = self.head_dim // 2
        phase_steps = (jnp.arange(half_d, dtype=jnp.float32) / float(half_d))[None, None, None, :]
        basis_matrix = jnp.concatenate(
            [jnp.sin(omega_grid * phase_steps), jnp.cos(omega_grid * phase_steps)],
            axis=-1,
        ).astype(target_dtype)
        wave_basis_proj = basis_matrix.transpose((0, 1, 3, 2))

        K_amplified = k_h * (1.0 + k_h * (1.0 + 0.5 * k_h))
        K_rectified = self.rectifier(
            x=K_amplified,
            gamma=gamma_4d,
            use_gemma_offset=use_gemma_offset,
            mesh=mesh,
        )
        k_wave = jnp.matmul(K_rectified, wave_basis_proj)

        Q_amplified = q_h * (1.0 + q_h * (1.0 + 0.5 * q_h))
        Q_rectified = self.rectifier(
            x=Q_amplified,
            gamma=gamma_4d,
            use_gemma_offset=use_gemma_offset,
            mesh=mesh,
        )
        q_wave = jnp.matmul(Q_rectified, wave_basis_proj)

        # 3 & 4. Chunked causal wave scan + O(1) incremental KV-vessel accumulation
        raw_attention_output, context_vessel = self._chunked_causal_wave_scan(
            q_wave=q_wave,
            k_wave=k_wave,
            v_h=v_h,
            init_state=history_vessel,
            chunk_size=getattr(self, "chunk_size", 64),
        )

        if mesh is not None:
            context_vessel = verify_context_vessel_sharding_coherence(mesh, context_vessel)
        else:
            try:
                from jax.experimental.shard_map import get_mesh
                active_grid = get_mesh()
                if active_grid is not None:
                    context_vessel = verify_context_vessel_sharding_coherence(
                        active_grid, context_vessel
                    )
            except (ImportError, ValueError, RuntimeError):
                pass

        # 5. Branchless firewall and FP32 L2 energy conservation
        sanitized_fp32 = jnp.maximum(raw_attention_output.astype(jnp.float32), 0.0)
        square_sum = jnp.sum(jax.lax.square(sanitized_fp32), axis=-1, keepdims=True)
        safe_square_sum = jnp.maximum(square_sum, self.casimir_delta)
        final_rail_output = (
            sanitized_fp32 * jax.lax.rsqrt(safe_square_sum + self.hbar_eff)
        ).astype(target_dtype)

        # 6. Restore 3D [Batch, SeqLen, NumHeads * HeadDim] layout
        final_output = final_rail_output.transpose((0, 2, 1, 3)).reshape(
            (batch_size, seq_len, attn_inner_dim)
        )

        if mesh is not None:
            out_sharding = NamedSharding(mesh, P(None, None, "model"))
            final_output = jax.lax.with_sharding_constraint(final_output, out_sharding)

        return final_output, context_vessel
