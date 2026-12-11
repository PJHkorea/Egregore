import os
import shutil
import jax
import jax.numpy as jnp
import optax
from CR_egregore_jax_test_v5_4_ventilation import (
    initialize_enterprise_topology_context,
    apply_gemma_residual_bridge,
    compile_comprehensive_topological_loss,
    configure_enterprise_silicon_mux_optimizer,
)
from experience_replay_gate import evaluate_experience_value
from sleep_replay_buffer import SleepReplayBufferManager


def _sleep_update(params, opt_state, obs_batch, subkey, anchors, cfg, loss_fn, tx):
    def _loss(p):
        _, state_out, _, _ = apply_gemma_residual_bridge(
            obs_batch, p, anchors, cfg, is_training=True, step_rng=subkey
        )
        total, _ = loss_fn(state_out, anchors, cfg)
        return total

    loss_val, grads = jax.value_and_grad(_loss)(params)
    updates, new_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), new_state, loss_val


class SleepConsolidationOrchestrator:
    def __init__(self, params, anchors, cfg, buffer_mgr, tx):
        self.params, self.anchors, self.cfg = params, anchors, cfg
        self.buffer_mgr, self.tx = buffer_mgr, tx
        self.opt_state = tx.init(params)
        self._train_step = jax.jit(
            lambda p, s, b, k: _sleep_update(
                p, s, b, k, anchors, cfg, compile_comprehensive_topological_loss, tx
            )
        )

    def daytime_step(self, hidden_stream):
        adapted, _, _, metrics = apply_gemma_residual_bridge(
            hidden_stream, self.params, self.anchors, self.cfg, is_training=False
        )
        should_save, score = evaluate_experience_value(metrics)
        if bool(should_save):
            self.buffer_mgr.push_async(hidden_stream, float(score))
        return adapted, bool(should_save), float(score)

    def sleep_cycle(self, batch_size=2, rng_key=None):
        losses = []
        for (obs_batch, subkey), _ in self.buffer_mgr.yield_sleep_batches(
            batch_size=batch_size, rng_key=rng_key
        ):
            self.params, self.opt_state, loss_val = self._train_step(
                self.params, self.opt_state, obs_batch, subkey
            )
            losses.append(float(loss_val))
        return losses


def run_sleep_consolidation_e2e_test():
    tmp_dir = "./_tmp_orchestrator_test"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    print("=" * 84)
    print("[E2E TEST] Daytime Replay Gate -> Sleep-Time Orthogonal Consolidation")
    print("=" * 84)
    rng = jax.random.PRNGKey(20261212)
    params, anchors, cfg = initialize_enterprise_topology_context(rng, spatial_dim=2048)
    tx = configure_enterprise_silicon_mux_optimizer(params, cfg)
    buf = SleepReplayBufferManager(buffer_dir=tmp_dir, target_seq_len=128, spatial_dim=2048)
    orch = SleepConsolidationOrchestrator(params, anchors, cfg, buf, tx)

    try:
        # Phase 1: Daytime inference (4 locked-in anchor trajectories + 2 random noise streams)
        locked_stream = jnp.broadcast_to(anchors["sphere_base"], (1, 128, 2048))
        saved_cnt = 0
        for i in range(6):
            k_step = jax.random.fold_in(rng, i)
            stream = (
                locked_stream + 0.05 * jax.random.normal(k_step, (1, 128, 2048), jnp.bfloat16)
                if i < 4
                else jax.random.normal(k_step, (1, 128, 2048), jnp.bfloat16)
            )
            _, saved, score = orch.daytime_step(stream)
            saved_cnt += int(saved)
        print(f"[PHASE 1] Daytime Steps: 6 | Saved High-Value Trajectories: {saved_cnt}")
        assert saved_cnt == 4

        # Phase 2: Offline sleep consolidation (2 batches of size 2)
        losses = orch.sleep_cycle(batch_size=2, rng_key=rng)
        print(f"[PHASE 2] Sleep Batches Trained: {len(losses)} | Losses: {[round(x, 4) for x in losses]}")
        assert len(losses) == 2 and all(not jnp.isnan(x) for x in losses)
        print("-" * 84)
        print("[PASS] End-to-End Daytime-to-Sleep Consolidation Verified Cleanly!")
    finally:
        buf.close()
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    run_sleep_consolidation_e2e_test()
