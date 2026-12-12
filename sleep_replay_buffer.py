"""
====================================================================
[Sleep-Time Continual Learning Pipeline Blueprint]
Decoupled asynchronous replay buffer manager bridging daytime inference
experience filtering (experience_replay_gate.py) with idle-time static
XLA consolidation loops (CR_egregore_jax_test_v5_4_ventilation.py).

[Usage Example]
    from CR_egregore_jax_test_v5_4_ventilation import execute_enterprise_training_step
    from experience_replay_gate import evaluate_experience_value
    from sleep_replay_buffer import SleepReplayBufferManager

    buffer_manager = SleepReplayBufferManager(target_seq_len=1024, spatial_dim=2048)

    # 1. Daytime Inference: Non-blocking serialization upon gate activation ([B, T, D] or [T, D])
    should_save, surprise_score = evaluate_experience_value(log_metrics)
    if bool(should_save):
        buffer_manager.push_async(
            hidden_state=gemma_hidden_state,
            surprise_score=float(surprise_score),
            teacher_target=teacher_distilled_state  # Optional distilled target from offline verification
        )

    # 2. Sleep Phase: Static-shape XLA training loop via Silicon MUX optimizer
    for (observer_batch, step_rng_key), target_batch in buffer_manager.yield_sleep_batches(batch_size=4):
        params, opt_state, total_loss, aux = execute_enterprise_training_step(
            params=params,
            opt_state=opt_state,
            observer_batch=(observer_batch, step_rng_key),
            optimizer=silicon_mux_optimizer,
            loss_fn_compiled=loss_fn_compiled
        )
====================================================================
"""
# ========================================================================================
# [ARCHITECTURAL NOTES & STORAGE SCALING TRADE-OFFS]
# ========================================================================================
# 1. Flat-Directory C-Level Lexicographical Sorting (`files.sort()`):
#    Under the default `max_capacity = 2048` single-directory invariant, every path returned
#    by `glob.glob(os.path.join(self.buffer_dir, "exp_*.npz"))` shares an identical directory
#    prefix. Direct `.sort()` leverages Python's native C-level Timsort without per-item
#    Python callback overhead while ordering strictly by `exp_{score:.4f}_{timestamp_ns}`.
# 2. Hierarchical / Multi-Shard Buffer Scaling:
#    If extending the replay buffer to multi-directory sharding or distributed object stores
#    (e.g., partitioning by date/node to hold 100k+ trajectories), explicitly pass
#    `key=os.path.basename` to `.sort()` so priority ordering remains decoupled from
#    parent directory paths.
# ========================================================================================


import os
import time
import glob
import shutil
import numpy as np
import jax
import jax.numpy as jnp
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, Iterator, Optional


class SleepReplayBufferManager:
    """
    Asynchronous disk-backed experience replay buffer for sleep-time continual learning.
    Serializes high-surprise bfloat16 hidden states via lossless uint16 bitcasting
    and yields static-shape batches padded with the spherical manifold basis to prevent
    XLA recompilation and L2-norm singularities.
    """

    def __init__(
        self,
        buffer_dir: str = "./egregore_sleep_buffer",
        max_capacity: int = 2048,
        target_seq_len: int = 1024,
        spatial_dim: int = 2048,
    ) -> None:
        self.buffer_dir = buffer_dir
        self.max_capacity = max_capacity
        self.target_seq_len = target_seq_len
        self.spatial_dim = spatial_dim
        os.makedirs(self.buffer_dir, exist_ok=True)
        # Single background I/O worker to decouple disk serialization from inference latency
        self._io_executor = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def _jax_bf16_to_uint16(tensor: jax.Array) -> np.ndarray:
        """Bitcasts a JAX bfloat16 array to a NumPy uint16 buffer without precision loss."""
        bf16_tensor = jnp.astype(tensor, jnp.bfloat16)
        return np.asarray(jax.lax.bitcast_convert_type(bf16_tensor, jnp.uint16))

    @staticmethod
    def _uint16_to_jax_bf16(arr: np.ndarray) -> jax.Array:
        """Restores a NumPy uint16 buffer back to a JAX bfloat16 tensor."""
        u16_jax = jnp.asarray(arr, dtype=jnp.uint16)
        return jax.lax.bitcast_convert_type(u16_jax, jnp.bfloat16)

    def push_async(
        self,
        hidden_state: jax.Array,
        surprise_score: float,
        teacher_target: Optional[jax.Array] = None,
    ) -> None:
        """
        Splits [B, T, D] or [T, D] tensors into individual [T, D] sequences
        and enqueues non-blocking background disk writes.
        """
        score_val = float(surprise_score)

        if hidden_state.ndim == 2:
            hidden_state = jnp.expand_dims(hidden_state, axis=0)
            if teacher_target is not None and teacher_target.ndim == 2:
                teacher_target = jnp.expand_dims(teacher_target, axis=0)

        batch_len = hidden_state.shape[0]
        base_ts_ns = time.time_ns()
        for idx in range(batch_len):
            state_u16 = self._jax_bf16_to_uint16(hidden_state[idx])
            target_u16 = (
                self._jax_bf16_to_uint16(teacher_target[idx])
                if teacher_target is not None
                else None
            )
            timestamp_ns = base_ts_ns + idx

            self._io_executor.submit(
                self._write_to_disk, state_u16, target_u16, score_val, timestamp_ns
            )

    def flush(self) -> None:
        """Blocks until all pending asynchronous disk writes complete."""
        future = self._io_executor.submit(lambda: None)
        future.result()

    def _pad_or_truncate_sequence(self, seq_tensor: jax.Array) -> jax.Array:
        """
        Aligns sequence length to target_seq_len for static XLA graph execution.
        Pads short sequences using the unit-norm spherical basis (1/sqrt(D)) instead of zeros.
        """
        curr_len = seq_tensor.shape[0]
        if curr_len == self.target_seq_len:
            return seq_tensor
        if curr_len > self.target_seq_len:
            return seq_tensor[-self.target_seq_len :, :]

        pad_len = self.target_seq_len - curr_len
        sphere_fill = jnp.array(1.0 / jnp.sqrt(self.spatial_dim), dtype=seq_tensor.dtype)
        pad_block = jnp.full(
            (pad_len, self.spatial_dim), fill_value=sphere_fill, dtype=seq_tensor.dtype
        )
        return jnp.concatenate([pad_block, seq_tensor], axis=0)

    def _write_to_disk(
        self,
        state_u16: np.ndarray,
        target_u16: Optional[np.ndarray],
        score: float,
        timestamp_ns: int,
    ) -> None:
        self._enforce_capacity_limit()

        file_prefix = f"exp_{score:.4f}_{timestamp_ns}"
        tmp_path = os.path.join(self.buffer_dir, f".tmp_{file_prefix}.npz")
        final_path = os.path.join(self.buffer_dir, f"{file_prefix}.npz")

        save_dict = {
            "hidden_state": state_u16,
            "score": np.array(score, dtype=np.float32),
        }
        if target_u16 is not None:
            save_dict["teacher_target"] = target_u16

        # Atomic write via temporary file rename to prevent partial-file reads
        with open(tmp_path, "wb") as f:
            np.savez(f, **save_dict)
        os.replace(tmp_path, final_path)

    def _enforce_capacity_limit(self) -> None:
        files = glob.glob(os.path.join(self.buffer_dir, "exp_*.npz"))
        if len(files) >= self.max_capacity:
            files.sort()
            for old_file in files[: len(files) - self.max_capacity + 1]:
                try:
                    os.remove(old_file)
                except OSError:
                    pass

    def close(self) -> None:
        """Flushes pending disk writes and terminates the background I/O worker."""
        self._io_executor.shutdown(wait=True)

    def yield_sleep_batches(
        self,
        batch_size: int = 4,
        rng_key: Optional[jax.Array] = None,
        consume_after_load: bool = True,
    ) -> Iterator[Tuple[Tuple[jax.Array, jax.Array], Optional[jax.Array]]]:
        """
        Generator for offline sleep-time training loops.
        Reads highest-priority experiences first and yields ((observer_batch, step_rng_key), target_batch)
        with strictly static [batch_size, target_seq_len, spatial_dim] shapes.
        """
        # Synchronize pending background writes without tearing down the thread pool
        self.flush()

        files = glob.glob(os.path.join(self.buffer_dir, "exp_*.npz"))
        # Sort descending by surprise score to prioritize high-value trajectories
        files.sort(reverse=True)

        # Drop trailing remainder samples to enforce static batch shapes and avoid XLA recompilation
        num_full_batches = len(files) // batch_size
        if num_full_batches == 0:
            return

        if rng_key is None:
            rng_key = jax.random.PRNGKey(int(time.time()))

        for b_idx in range(num_full_batches):
            batch_files = files[b_idx * batch_size : (b_idx + 1) * batch_size]
            state_list = []
            target_list = []
            has_targets = True

            for f_path in batch_files:
                with np.load(f_path) as data:
                    raw_state = self._uint16_to_jax_bf16(data["hidden_state"])
                    state_list.append(self._pad_or_truncate_sequence(raw_state))

                    if "teacher_target" in data:
                        raw_target = self._uint16_to_jax_bf16(data["teacher_target"])
                        target_list.append(self._pad_or_truncate_sequence(raw_target))
                    else:
                        has_targets = False

                if consume_after_load:
                    try:
                        os.remove(f_path)
                    except OSError:
                        pass

            observer_batch = jnp.stack(state_list, axis=0)
            target_batch = jnp.stack(target_list, axis=0) if has_targets else None

            # Split per-step PRNG key for v5.1 orthogonal phase ventilation
            rng_key, step_subkey = jax.random.split(rng_key)

            yield (observer_batch, step_subkey), target_batch


def run_sleep_replay_buffer_unit_test() -> None:
    """
    Verifies lossless bfloat16-to-uint16 bit serialization, static sequence alignment,
    priority sorting, and ring-buffer capacity enforcement.
    """
    test_dir = "./_tmp_egregore_buffer_test"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)

    print("=" * 88)
    print("[TEST] Egregore Sleep Replay Buffer Manager Verification")
    print("=" * 88)

    buffer = SleepReplayBufferManager(
        buffer_dir=test_dir,
        max_capacity=3,
        target_seq_len=1024,
        spatial_dim=2048,
    )

    try:
        rng = jax.random.PRNGKey(2026)
        k1, k2, k3, k4 = jax.random.split(rng, 4)

        # Enqueue 5 sequences across varying lengths and scores (capacity=3 -> lowest scores evicted)
        s_low = jax.random.normal(k1, (512, 2048), dtype=jnp.bfloat16)       # Score: 0.30 (evicted)
        s_mid = jax.random.normal(k2, (512, 2048), dtype=jnp.bfloat16)       # Score: 0.60 (evicted)
        s_high = jax.random.normal(k3, (1500, 2048), dtype=jnp.bfloat16)     # Score: 0.95 (truncated to 1024)
        s_batch = jax.random.normal(k4, (2, 1024, 2048), dtype=jnp.bfloat16) # Score: 0.80 x2 (retained)

        buffer.push_async(s_low, surprise_score=0.30)
        buffer.push_async(s_mid, surprise_score=0.60)
        buffer.push_async(s_high, surprise_score=0.95)
        buffer.push_async(s_batch, surprise_score=0.80)

        batches = list(buffer.yield_sleep_batches(batch_size=2, consume_after_load=True))
        assert len(batches) == 1, f"Expected 1 full batch, got {len(batches)}"

        (obs_batch, step_key), _ = batches[0]
        assert obs_batch.shape == (2, 1024, 2048), f"Unexpected batch shape: {obs_batch.shape}"
        assert obs_batch.dtype == jnp.bfloat16, f"Unexpected batch dtype: {obs_batch.dtype}"
        assert step_key.shape == (2,), f"Invalid PRNG key shape: {step_key.shape}"

        # Verify zero-bit-loss restoration of highest-priority sequence tail
        max_bit_diff = float(
            jnp.max(
                jnp.abs(
                    jnp.astype(obs_batch[0], jnp.float32)
                    - jnp.astype(s_high[-1024:], jnp.float32)
                )
            )
        )
        assert max_bit_diff == 0.0, f"Bitcast serialization loss detected: {max_bit_diff}"

        print(f"1. [Static Alignment]   Output Shape: {obs_batch.shape} | Dtype: {obs_batch.dtype}")
        print(f"2. [Bitcast Integrity]  Max bfloat16 <-> uint16 roundtrip delta: {max_bit_diff:.6f}")
        print(f"3. [Priority & Eviction] 5 inputs -> capacity(3) enforced -> top-2 batch yielded")
        print("-" * 88)
        print("[PASS] SleepReplayBufferManager unit verification succeeded.")

    finally:
        buffer.close()
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)


if __name__ == "__main__":
    run_sleep_replay_buffer_unit_test()

