#sleep_consolidation_orchestrator.py

# ========================================================================================
# [ARCHITECTURAL NOTES & MULTI-LAYER LLM SERVING ROADMAP]
# ========================================================================================
# 1. Pre-Residual Backbone Capture (Double-Shift Prevention):
#    `daytime_step` intentionally serializes the raw pre-residual `hidden_stream` rather
#    than `adapted`, preventing cumulative distribution drift (double-shift) when the
#    trajectory is replayed through `execute_production_energy_parity_layer` during sleep.
# 2. Multi-Layer Hijacking I/O Filtering (WaveHijacker Integration):
#    When coupling this orchestrator with multi-layer LLM backbones (22~42 layers via
#    `wave_hijacker.py`), avoid triggering `push_async` across every transformer block
#    simultaneously. Instead, attach the replay gate hook only to designated global/bottleneck
#    layers (e.g., the final decoder block or global attention layers in Gemma-2) to keep
#    disk I/O overhead negligible during high-throughput autoregressive serving.
# ========================================================================================


import os, shutil, jax, jax.numpy as jnp, optax
import CR_egregore_jax_test_v5_4_ventilation as core
from experience_replay_gate import evaluate_experience_value
from sleep_replay_buffer import SleepReplayBufferManager

def _sleep_update(params, opt_state, obs_batch, subkey, anchors, cfg, tx):
    def _loss(p):
        w, topo, d_met, _ = core.execute_production_energy_parity_layer(
            obs_batch, p, anchors, cfg, rng_key=subkey, is_training=True
        )
        total, _ = core.compile_comprehensive_topological_loss(w, topo, d_met, cfg)
        return total

    loss_val, grads = jax.value_and_grad(_loss)(params)
    updates, new_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), new_state, loss_val

class SleepConsolidationOrchestrator:
    def __init__(self, params, anchors, cfg, buffer_mgr, tx):
        self.params, self.anchors, self.cfg, self.buffer_mgr = params, anchors, cfg, buffer_mgr
        self.opt_state = tx.init(params)
        self._train_step = jax.jit(lambda p, s, b, k: _sleep_update(p, s, b, k, anchors, cfg, tx))

    def daytime_step(self, hidden_stream):
        adapted, _, _, metrics = core.apply_gemma_residual_bridge(
            hidden_stream, self.params, self.anchors, self.cfg, is_training=False
        )
        should_save, score = evaluate_experience_value(metrics)
        if bool(should_save):
            self.buffer_mgr.push_async(hidden_stream, float(score))
        return adapted, bool(should_save), float(score)

    def sleep_cycle(self, batch_size=2, rng_key=None):
        losses = []
        for (obs_batch, subkey), _ in self.buffer_mgr.yield_sleep_batches(batch_size=batch_size, rng_key=rng_key):
            self.params, self.opt_state, loss_val = self._train_step(self.params, self.opt_state, obs_batch, subkey)
            losses.append(float(loss_val))
        return losses

def run_sleep_consolidation_e2e_test():
    tmp_dir = "./_tmp_orchestrator_test"
    if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)
    rng = jax.random.PRNGKey(20261212)
    dim = 2048
    cfg = core.initialize_enterprise_topology_context(latent_dimension=dim, use_bfloat16=True)
    anchors = (core.build_spherical_manifold_base(dim, cfg), core.build_toroidal_manifold_base(dim, cfg))
    k1, k2 = jax.random.split(rng)
    params = {
        "gate": {"gate_alpha_slope": jnp.array(5.0), "gate_raw_eta_threshold": jnp.array(0.85)},
        "hypernet": core.initialize_hypernetwork_weights(k1, dim, dtype=jnp.float32),
        "notch_filter": {"projector_weight": jax.random.normal(k2, (dim, 1)) * 0.02, "projector_bias": jnp.zeros((1,))},
        "bridge": {"residual_scale": jnp.array(0.01)},
    }
    tx = core.configure_enterprise_silicon_mux_optimizer()
    buf = SleepReplayBufferManager(buffer_dir=tmp_dir, target_seq_len=128, spatial_dim=dim)
    orch = SleepConsolidationOrchestrator(params, anchors, cfg, buf, tx)
    try:
        locked = jnp.broadcast_to(anchors[1], (1, 128, dim))  # anchors[1] is torus_anchor (triggers lock-in > 0.90)
        saved_cnt = 0
        for i in range(6):
            ks = jax.random.fold_in(rng, i)
            stream = locked + 0.005 * jax.random.normal(ks, (1, 128, dim), jnp.bfloat16) if i < 4 else jax.random.normal(ks, (1, 128, dim), jnp.bfloat16)
            _, saved, _ = orch.daytime_step(stream)
            saved_cnt += int(saved)
        losses = orch.sleep_cycle(batch_size=2, rng_key=rng)
        print(f"[PASS] Daytime Saved: {saved_cnt}/6 | Sleep Batches: {len(losses)} | Losses: {[round(x, 4) for x in losses]}")
        assert saved_cnt == 4 and len(losses) == 2 and all(not jnp.isnan(x) for x in losses)
    finally:
        buf.close()
        if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    run_sleep_consolidation_e2e_test()
