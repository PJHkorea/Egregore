# wave_hijacker.py   4단계: DLPack FFI 하이재커 + Egregore 도킹
"""
Universal LLaMA & Gemma Runtime Hijacking Core with DLPack Zero-Copy Bridge
and Egregore v5.4 Residual Docking Support.
File: wave_bypass/wave_hijacker.py
"""

"""
========================================================================================
[ARCHITECTURAL NOTES & FUTURE EXTENSIBILITY ROADMAP]
========================================================================================
1. Current Design Trade-Off (Zero-Copy DLPack FFI Bridge):
   This module acts as a hot-swap adapter enabling existing PyTorch/HuggingFace models
   (LLaMA, Gemma-2, etc.) and PEFT/LoRA pipelines to utilize the pure JAX/XLA wave-attention
   and Egregore v5.4 engines without rewriting model backbones. While DLPack transfers
   tensors with zero memory copy, per-layer Python/FFI dispatch introduces host-device
   synchronization overhead during autoregressive decoding.

2. Elimination of FFI Overhead for Production / Cluster Scaling:
   - Pure JAX/Flax Native Port: Researchers deploying on TPU pods or multi-GPU XLA
     clusters can bypass this PyTorch wrapper entirely and invoke `MultiHeadWaveAttention`
     and `apply_gemma_residual_bridge` directly inside native Flax NNX / MaxText layers
     wrapped in `jax.lax.scan` for zero-FFI end-to-end compilation.
   - Selective Global-Layer Hijacking (Gemma-2/3 Hybrid): For alternating local/global
     attention models, patching only global attention layers cuts FFI round-trips by 50%
     while preserving O(1) KV-vessel memory scaling on long contexts.
   - Custom Triton Kernels: For PyTorch-only serving stacks, the hardened math kernels in
     `wave_bypass/` can be ported directly to OpenAI Triton for `torch.compile` fusion.
========================================================================================
"""


import torch
import torch.nn as nn
import jax
import jax.numpy as jnp
from typing import Tuple, Any, Optional, Dict, Callable, Union
from jax.sharding import NamedSharding, PartitionSpec as P

from .multi_head_wave_attention import MultiHeadWaveAttention
from .spmd_lanes import (
    establish_global_hardware_sharding_lanes,
    apply_wave_attention_sharding_rules,
    auto_bootstrap_hardware_mesh,
)

class WaveKVCache:
    """O(1) constant-space wave context vessel capsule compatible with HF past_key_value."""

    def __init__(self, vessel_tensor: torch.Tensor, seen_tokens: int = 0) -> None:
        self.vessel_tensor = vessel_tensor
        self.seen_tokens = seen_tokens

class _WaveAttentionVJPBridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_t, k_t, v_t, hijacker, mask_jax, hist_jax, pos_offset, step_key):
        q_j = hijacker._torch_to_jax_zero_copy(q_t)
        k_j = hijacker._torch_to_jax_zero_copy(k_t)
        v_j = hijacker._torch_to_jax_zero_copy(v_t)

        def pure_fn(q_in, k_in, v_in):
            if hijacker.global_hardware_mesh is not None:
                q_in, k_in, v_in = apply_wave_attention_sharding_rules(
                    hijacker.global_hardware_mesh, q_in, k_in, v_in
                )
            out_j, _ = hijacker.wave_engine(
                q=q_in,
                k=k_in,
                v=v_in,
                mask=mask_jax,
                gamma=hijacker.gamma_jax,
                use_gemma_offset=hijacker.use_gemma_offset,
                history_vessel=hist_jax,
                position_offset=pos_offset,
                mesh=hijacker.global_hardware_mesh,
            )
            if hijacker.egregore_bridge_fn is not None and hijacker.egregore_context is not None:
                out_j, _, _, _ = hijacker.egregore_bridge_fn(
                    gemma_hidden_state=out_j,
                    master_params=hijacker.egregore_context["params"],
                    static_anchors=hijacker.egregore_context["anchors"],
                    config=hijacker.egregore_context["config"],
                    rng_key=step_key,
                    is_training=True,
                )
            return out_j

        out_j, vjp_fn = jax.vjp(pure_fn, q_j, k_j, v_j)
        ctx.vjp_fn = vjp_fn
        ctx.hijacker = hijacker
        return hijacker._jax_to_torch_zero_copy(out_j)

    @staticmethod
    def backward(ctx, grad_out_t):
        orig_dtype = grad_out_t.dtype
        grad_out_j = ctx.hijacker._torch_to_jax_zero_copy(grad_out_t.contiguous())
        gq, gk, gv = ctx.vjp_fn(grad_out_j)

        def _sanitize_grad(g):
            g_fp32 = jnp.nan_to_num(g.astype(jnp.float32), nan=0.0, posinf=1.0, neginf=-1.0)
            g_clipped = jnp.clip(g_fp32, -10.0, 10.0)
            return ctx.hijacker._jax_to_torch_zero_copy(g_clipped).to(orig_dtype)

        return (
            _sanitize_grad(gq),
            _sanitize_grad(gk),
            _sanitize_grad(gv),
            None, None, None, None, None
        )




class UniversalAttentionWaveHijacker(nn.Module):
    """Drop-in replacement for LlamaAttention / GemmaAttention with Egregore docking."""

    def __init__(
        self,
        legacy_attention_block: nn.Module,
        mesh_shape: int = 64,
        alpha: float = 0.01,
        egregore_bridge_fn: Optional[Callable] = None,
        egregore_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.q_proj = legacy_attention_block.q_proj
        self.k_proj = legacy_attention_block.k_proj
        self.v_proj = legacy_attention_block.v_proj
        self.o_proj = legacy_attention_block.o_proj
        self._internal_wave_cache = None


        # Support both legacy HF attributes and transformers v4.48+/v5.x `.config` layout
        hf_cfg = getattr(legacy_attention_block, "config", None)
        self.head_dim = getattr(
            legacy_attention_block,
            "head_dim",
            getattr(hf_cfg, "head_dim", None),
        )
        self.hidden_size = getattr(
            legacy_attention_block,
            "hidden_size",
            getattr(hf_cfg, "hidden_size", self.q_proj.in_features),
        )
        self.num_heads = getattr(
            legacy_attention_block,
            "num_heads",
            getattr(
                hf_cfg,
                "num_attention_heads",
                self.q_proj.out_features // self.head_dim if self.head_dim else 32,
            ),
        )
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_heads

        self.num_kv_heads = getattr(
            legacy_attention_block,
            "num_key_value_heads",
            getattr(
                hf_cfg,
                "num_key_value_heads",
                self.k_proj.out_features // self.head_dim,
            ),
        )

        legacy_class_name = legacy_attention_block.__class__.__name__
        self.use_gemma_offset = "Gemma" in legacy_class_name

        # Extract native RoPE theta/base from HF Gemma/LLaMA block (10000.0 or 500000.0)
        rope_base = getattr(
            legacy_attention_block,
            "rope_theta",
            getattr(hf_cfg, "rope_theta", None),
        )
        if rope_base is None and hasattr(legacy_attention_block, "rotary_emb"):
            rope_base = getattr(legacy_attention_block.rotary_emb, "base", 10000.0)
        if rope_base is None:
            rope_base = 10000.0

        self.wave_engine = MultiHeadWaveAttention(
            embed_dim=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            mesh_shape=mesh_shape,
            alpha=alpha,
            rope_base=float(rope_base),
            half_split=True,
        )

        # Optional Egregore v5.4 homeostatic bridge coupling
        self.egregore_bridge_fn = egregore_bridge_fn
        self.egregore_context = egregore_context
        self._step_counter = 0

        try:
            from jax.experimental.shard_map import get_mesh
            active_mesh = get_mesh()
            if active_mesh is not None:
                self.global_hardware_mesh = active_mesh
            else:
                total_devices = len(jax.devices())
                if total_devices >= 32:
                    self.global_hardware_mesh = establish_global_hardware_sharding_lanes(4, 8)
                else:
                    self.global_hardware_mesh = establish_global_hardware_sharding_lanes(1, total_devices)
        except Exception:
            self.global_hardware_mesh = None

        self.gamma_jax = None
        if hasattr(legacy_attention_block, "input_layernorm") and hasattr(
            legacy_attention_block.input_layernorm, "weight"
        ):
            self.gamma_jax = self._torch_to_jax_zero_copy(
                legacy_attention_block.input_layernorm.weight
            )


    def _torch_to_jax_zero_copy(self, torch_tensor: torch.Tensor) -> jax.Array:
        """Zero-copy DLPack transfer on CUDA, with safe CPU fallback."""
        detached = torch_tensor.detach()
        if not detached.is_contiguous():
            detached = detached.contiguous()
        if detached.is_cuda:
            return jax.dlpack.from_dlpack(detached)
        # CPU-only PyTorch fallback (avoids torch.cuda._lazy_init error)
        if detached.dtype == torch.bfloat16:
            return jnp.asarray(detached.to(torch.float32).numpy(), dtype=jnp.bfloat16)
        return jnp.asarray(detached.numpy())

    def _jax_to_torch_zero_copy(self, jax_array: jax.Array) -> torch.Tensor:
        """Zero-copy DLPack return on CUDA, with safe CPU fallback."""
        jax_array.block_until_ready()
        if torch.cuda.is_available():
            return torch.from_dlpack(jax_array)
        # CPU-only PyTorch fallback
        if jax_array.dtype == jnp.bfloat16:
            return torch.from_numpy(
                jax.device_get(jax_array.astype(jnp.float32)).copy()
            ).to(torch.bfloat16)
        return torch.from_numpy(jax.device_get(jax_array).copy())


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Any] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]]:
        """
        100% LLaMA & Gemma compatible hijacking gateway with O(1) KV-vessel,
        autoregressive position_offset tracking, inline Egregore v5.4 docking,
        and zero-copy PyTorch <-> JAX VJP gradient bridge for training.
        """
        current_seq_len = hidden_states.shape[1]

        q_states = self.q_proj(hidden_states)
        k_states = self.k_proj(hidden_states)
        v_states = self.v_proj(hidden_states)

        # Support both explicit WaveKVCache (v4) and internal stateful KV-vessel tracking (transformers v5.x)
        active_cache = past_key_value
        if active_cache is None and use_cache:
            if current_seq_len > 1:
                self._internal_wave_cache = None
            active_cache = getattr(self, "_internal_wave_cache", None)

        history_vessel_jax = None
        position_offset = 0
        if active_cache is not None and isinstance(active_cache, WaveKVCache):
            history_vessel_jax = self._torch_to_jax_zero_copy(active_cache.vessel_tensor)
            position_offset = active_cache.seen_tokens

        mask_jax = None
        if attention_mask is not None:
            clean_bool_mask = attention_mask >= 0.0
            if clean_bool_mask.ndim == 4:
                clean_bool_mask = clean_bool_mask[:, :, -1:, -current_seq_len:].transpose(2, 3)
            elif clean_bool_mask.ndim == 2:
                clean_bool_mask = clean_bool_mask[:, -current_seq_len:].unsqueeze(1).unsqueeze(-1)
            mask_jax = self._torch_to_jax_zero_copy(clean_bool_mask)

        step_key = None
        if self.egregore_bridge_fn is not None and self.egregore_context is not None:
            step_key = jax.random.fold_in(self.egregore_context["rng"], self._step_counter)
            self._step_counter += 1

        # Training mode: route through VJP bridge to preserve PyTorch <-> JAX autograd
        if q_states.requires_grad or k_states.requires_grad or v_states.requires_grad:
            wave_output_torch = _WaveAttentionVJPBridge.apply(
                q_states,
                k_states,
                v_states,
                self,
                mask_jax,
                history_vessel_jax,
                position_offset,
                step_key,
            )
            new_kv_cache = None
            self._internal_wave_cache = None

        # Inference mode: preserve lightweight O(1) serving path without VJP overhead
        else:
            q_jax = self._torch_to_jax_zero_copy(q_states)
            k_jax = self._torch_to_jax_zero_copy(k_states)
            v_jax = self._torch_to_jax_zero_copy(v_states)

            if self.global_hardware_mesh is not None:
                q_jax, k_jax, v_jax = apply_wave_attention_sharding_rules(
                    self.global_hardware_mesh, q_jax, k_jax, v_jax
                )

            wave_output_jax, updated_vessel_jax = self.wave_engine(
                q=q_jax,
                k=k_jax,
                v=v_jax,
                mask=mask_jax,
                gamma=self.gamma_jax,
                use_gemma_offset=self.use_gemma_offset,
                history_vessel=history_vessel_jax,
                position_offset=position_offset,
                mesh=self.global_hardware_mesh,
            )

            if self.egregore_bridge_fn is not None and self.egregore_context is not None:
                wave_output_jax, _, _, _ = self.egregore_bridge_fn(
                    gemma_hidden_state=wave_output_jax,
                    master_params=self.egregore_context["params"],
                    static_anchors=self.egregore_context["anchors"],
                    config=self.egregore_context["config"],
                    rng_key=step_key,
                    is_training=self.training,
                )

            wave_output_torch = self._jax_to_torch_zero_copy(wave_output_jax)
            updated_vessel_torch = self._jax_to_torch_zero_copy(updated_vessel_jax)

            new_kv_cache = WaveKVCache(
                vessel_tensor=updated_vessel_torch,
                seen_tokens=position_offset + current_seq_len,
            )
            self._internal_wave_cache = new_kv_cache if use_cache else None

        attn_output = self.o_proj(wave_output_torch)

        # Return 2-tuple when invoked by HuggingFace transformers v5+ decoder layer,
        # while preserving 3-tuple return for standalone unit tests & legacy callers.
        if "position_embeddings" in kwargs or "cache_position" in kwargs:
            return attn_output, None
        return attn_output, None, new_kv_cache



def patch_llama_model_with_wave_attention(
    model: nn.Module,
    mesh_shape: int = 64,
    alpha: float = 0.01,
    egregore_bridge_fn: Optional[Callable] = None,
    egregore_context: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Hot-swaps LlamaAttention / GemmaAttention / Gemma2Attention layers with Wave-Attention."""
    hijacked_count = 0
    mesh_target = int(mesh_shape)

    for name, module in model.named_modules():
        class_name = module.__class__.__name__
        if (
            "LlamaAttention" in class_name
            or "GemmaAttention" in class_name
            or "Gemma2Attention" in class_name
        ):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent_module = model.get_submodule(parent_name) if parent_name else model

            hijacker_layer = UniversalAttentionWaveHijacker(
                module,
                mesh_shape=mesh_target,
                alpha=alpha,
                egregore_bridge_fn=egregore_bridge_fn,
                egregore_context=egregore_context,
            )
            setattr(parent_module, child_name, hijacker_layer)
            hijacked_count += 1

    print(
        f"[HIJACK SUCCESS] Hot-swapped {hijacked_count} legacy attention layers "
        f"with Wave-Attention + Egregore docking rails."
    )
    return model
   

def initialize_wave_serving_engine(
    pytorch_model: nn.Module,
    mesh_shape: int = 64,
    alpha: float = 0.01,
    egregore_bridge_fn: Optional[Callable] = None,
    egregore_context: Optional[Dict[str, Any]] = None,
    target_layer_indices: Optional[Sequence[int]] = None,
) -> nn.Module:
    """
    Recursively traverses a pretrained HuggingFace model and replaces target
    Attention modules in-place with UniversalAttentionWaveHijacker.

    Args:
        target_layer_indices: Optional list/set of decoder layer indices to hijack.
            - None (default): Hijacks all supported attention layers (TinyLlama, Gemma-1).
            - Sequence[int]: Hijacks only specified layer indices (e.g., global attention
              layers in Gemma-2/3 hybrid sliding-window architectures).
    """
    target_set = set(target_layer_indices) if target_layer_indices is not None else None
    hijacked_count = 0
    skipped_local_count = 0

    # 1. Fast-path for standard HuggingFace CausalLM decoder stacks (model.model.layers)
    decoder_layers = getattr(getattr(pytorch_model, "model", None), "layers", None)
    if decoder_layers is not None and isinstance(decoder_layers, nn.ModuleList):
        for layer_idx, layer_module in enumerate(decoder_layers):
            if target_set is not None and layer_idx not in target_set:
                skipped_local_count += 1
                continue

            if hasattr(layer_module, "self_attn"):
                attn_module = layer_module.self_attn
                if _is_supported_attention(attn_module):
                    layer_module.self_attn = UniversalAttentionWaveHijacker(
                        original_attn=attn_module,
                        mesh_shape=mesh_shape,
                        alpha=alpha,
                        egregore_bridge_fn=egregore_bridge_fn,
                        egregore_context=egregore_context,
                    )
                    hijacked_count += 1
    else:
        # 2. Fallback recursive traversal for custom or non-standard model wrappers
        def _recursive_replace(parent: nn.Module) -> None:
            nonlocal hijacked_count
            for name, child in parent.named_children():
                if _is_supported_attention(child):
                    setattr(
                        parent,
                        name,
                        UniversalAttentionWaveHijacker(
                            original_attn=child,
                            mesh_shape=mesh_shape,
                            alpha=alpha,
                            egregore_bridge_fn=egregore_bridge_fn,
                            egregore_context=egregore_context,
                        ),
                    )
                    hijacked_count += 1
                else:
                    _recursive_replace(child)

        _recursive_replace(pytorch_model)

    mode_info = (
        f"selective layers={sorted(target_set)} (preserved {skipped_local_count} local layers)"
        if target_set is not None
        else "all attention layers"
    )
    print(
        f"[HIJACK SUCCESS] Hot-swapped {hijacked_count} legacy attention layers "
        f"({mode_info}) with Wave-Attention + Egregore docking rails."
    )
    return pytorch_model

   

    """
def initialize_wave_serving_engine(
    pytorch_model: nn.Module,
    mesh_shape: int = 64,
    alpha: float = 0.01,
    egregore_bridge_fn: Optional[Callable] = None,
    egregore_context: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Bootstraps global SPMD mesh and patches target PyTorch model in-place."""
    global_mesh = auto_bootstrap_hardware_mesh()
    hijacked_model = patch_llama_model_with_wave_attention(
        pytorch_model,
        mesh_shape=int(mesh_shape),
        alpha=alpha,
        egregore_bridge_fn=egregore_bridge_fn,
        egregore_context=egregore_context,
    )
    hijacked_model.global_hardware_mesh = global_mesh
    return hijacked_model
    """
