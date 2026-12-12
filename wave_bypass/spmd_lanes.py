# spmd_lanes.py  1단계: 분산 샤딩 펜스 및 부트스트랩

# NOTE (Scaling & Hybrid FFI Caveats):
# 1. Default 4-way 'model' partitioning aligns with 8~32 head architectures (TinyLlama, Gemma-2B/9B).
#    For 70B+ models on 8-GPU NVLink nodes, simply adjust `num_model_partitions = 8`.
# 2. When using PyTorch <-> JAX DLPack hijacking (`wave_hijacker.py`), ensure PyTorch layers
#    are not split via pipeline parallelism (`device_map="auto"`) across mismatched device grids;
#    for 70B+ multi-node runs, prefer pure JAX weight execution or aligned Tensor Parallelism.

"""
JAX XLA SPMD Sharding Orchestrator & Hardware Bootstrap
File: wave_bypass/spmd_lanes.py
"""

import os
import jax
import jax.numpy as jnp
from typing import Optional, Tuple
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental import mesh_utils


def establish_global_hardware_sharding_lanes(
    num_data_replicas: Optional[int] = None,
    num_model_partitions: Optional[int] = None,
) -> Mesh:
    """
    Allocates a 2D ('data', 'model') device mesh with automatic fallback
    for single-GPU or small-scale multi-GPU local environments.
    """
    devices = jax.devices()
    total_devices = len(devices)

    if num_data_replicas is None or num_model_partitions is None:
        if total_devices >= 4:
            num_model_partitions = 4
            num_data_replicas = total_devices // 4
        else:
            num_data_replicas = 1
            num_model_partitions = total_devices

    required_devices = num_data_replicas * num_model_partitions
    if total_devices < required_devices:
        raise RuntimeError(
            f"[SHARDING CLUSTER ERROR] Insufficient hardware assets! "
            f"(Required: {required_devices}, Found: {total_devices})"
        )

    hardware_grid = mesh_utils.create_device_mesh((num_data_replicas, num_model_partitions))
    global_mesh = Mesh(hardware_grid, ("data", "model"))
    return global_mesh


def auto_bootstrap_hardware_mesh() -> Mesh:
    """Auto-detects WORLD_SIZE or local JAX devices to construct a global mesh."""
    world_size = int(os.environ.get("WORLD_SIZE", len(jax.devices())))
    if world_size >= 4:
        num_model_parts = 4
        num_data_repl = world_size // num_model_parts
        return establish_global_hardware_sharding_lanes(num_data_repl, num_model_parts)
    return establish_global_hardware_sharding_lanes(1, world_size)


def apply_wave_attention_sharding_rules(
    global_mesh: Mesh, q: jax.Array, k: jax.Array, v: jax.Array
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Enforces rank-aware SPMD sharding constraints on Q, K, V streams."""
    stream_rank = q.ndim
    if stream_rank == 4:
        attention_input_spec = P("data", "model", None, None)
    elif stream_rank == 3:
        attention_input_spec = P("data", None, "model")
    else:
        attention_input_spec = P("data", *(None,) * (stream_rank - 2), "model")

    sharding_rule = NamedSharding(global_mesh, attention_input_spec)
    q_sharded = jax.lax.with_sharding_constraint(q, sharding_rule)
    k_sharded = jax.lax.with_sharding_constraint(k, sharding_rule)
    v_sharded = jax.lax.with_sharding_constraint(v, sharding_rule)
    return q_sharded, k_sharded, v_sharded


def verify_context_vessel_sharding_coherence(
    global_mesh: Mesh, context_vessel: jax.Array
) -> jax.Array:
    """Locks O(1) wave context vessel placement across SPMD mesh boundaries."""
    vessel_rank = context_vessel.ndim
    if vessel_rank == 4:
        vessel_spec = P("data", "model", None, None)
    elif vessel_rank == 3:
        vessel_spec = P("data", None, "model")
    else:
        vessel_spec = P("data", *(None,) * (vessel_rank - 2), "model")

    vessel_sharding = NamedSharding(global_mesh, vessel_spec)
    return jax.lax.with_sharding_constraint(context_vessel, vessel_sharding)
