"""Probabilistic GRU challenger tests (ADR-0076/0077, design Sec. 8).

Synthetic data only: tests never load evaluation data. Covers the
rollout contract, seed determinism, support/stability, mask handling,
stop-gradient, uncertainty sanity, checkpoint round-trip, the
predicted-state-feeds-next-step / no-true-future proof, and the
risk-from-generated-states / labels-not-inputs / alignment proofs.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.probabilistic_gru import (  # noqa: E402
    FEATURES, GROUP_FEATURES, GROUP_IDX, HORIZON_STEPS, FeatureStats,
    Member, ProbabilisticGRU, ProbabilisticGRUEnsemble, RiskReadout,
    free_running_nll, one_step_nll, readout_features, save_member,
    scheduled_sampling_p, schema_sha256, stage_a_loss)

ARCH = {"input_projection": 128, "gru_hidden": 192,
        "head_hidden": [256, 256], "readout_hidden": [128, 64],
        "horizon_embedding": 8, "dropout": 0.1}


def make_member(seed=42, with_readout=True):
    torch.manual_seed(seed)
    stats = FeatureStats.identity()
    dynamics = ProbabilisticGRU(stats)
    readout = RiskReadout() if with_readout else None
    dynamics.eval()
    if readout is not None:
        readout.eval()
    return Member(dynamics, readout, seed=seed), stats


def synthetic_history(rng, batch=1):
    hist = rng.random((batch, 10, 48), dtype=np.float32)
    hist[..., GROUP_IDX["A"]] *= 1000.0
    hist[..., GROUP_IDX["C"]] *= 5.0
    hist[..., GROUP_IDX["D"]] *= 2.0
    return hist


class TestSchemaAndConfig(unittest.TestCase):
    def test_groups_partition_48(self):
        self.assertEqual(len(FEATURES), 48)
        self.assertEqual({g: len(v) for g, v in GROUP_FEATURES.items()},
                         {"A": 16, "B": 18, "C": 13, "D": 1})
        all_names = [n for v in GROUP_FEATURES.values() for n in v]
        self.assertEqual(sorted(all_names), sorted(FEATURES))
        self.assertEqual(len(schema_sha256()), 64)

    def test_feature_order_matches_champion_manifest(self):
        manifest = json.loads(
            (Path(__file__).resolve().parents[1]
             / "models/champion/manifest.json").read_text())
        contract = manifest["feature_contract"]
        self.assertEqual(FEATURES,
                         contract["aggregate"] + contract["host"])

    def test_scheduled_sampling_schedule(self):
        self.assertEqual(scheduled_sampling_p(0), 0.0)
        self.assertAlmostEqual(scheduled_sampling_p(15), 0.25)
        self.assertEqual(scheduled_sampling_p(30), 0.5)
        self.assertEqual(scheduled_sampling_p(60), 0.5)
        # Configurable endpoints (validation-side experiments).
        self.assertAlmostEqual(
            scheduled_sampling_p(10, p_start=0.1, p_end=0.3,
                                 anneal_epochs=20), 0.2)


class TestRolloutContract(unittest.TestCase):
    def setUp(self):
        self.member, self.stats = make_member()
        self.ens = ProbabilisticGRUEnsemble([self.member], version="test")
        self.rng = np.random.default_rng(0)

    def test_shape_contract_all_horizons(self):
        hist = synthetic_history(self.rng)[0]
        for horizon in (1, 2, 4, 10):
            r = self.ens.rollout(hist, horizon=horizon, trajectories=8,
                                 seed=3)
            self.assertEqual(r.states.shape, (1, 8, horizon, 48))
            self.assertEqual(r.sustained_risk.shape, (1, 8, 4))
            valid = [i for i, k in enumerate(HORIZON_STEPS)
                     if k <= horizon]
            self.assertTrue(np.isfinite(r.risk_mean[valid]).all())
            self.assertTrue(((r.risk_mean[valid] >= 0)
                             & (r.risk_mean[valid] <= 1)).all())
            self.assertTrue(((r.intensity_mean[valid] >= 0)
                             & (r.intensity_mean[valid] <= 1)).all())
            self.assertTrue(((r.onset_risk_mean[valid] >= 0)
                             & (r.onset_risk_mean[valid] <= 1)).all())
            self.assertEqual(r.abstain.shape, (4,))

    def test_deterministic_mode(self):
        hist = synthetic_history(self.rng)[0]
        r = self.ens.rollout(hist, horizon=10, mode="deterministic",
                             seed=3)
        self.assertEqual(r.states.shape, (1, 1, 10, 48))
        r2 = self.ens.rollout(hist, horizon=10, mode="deterministic",
                              seed=99)
        self.assertTrue(np.array_equal(r.states, r2.states))

    def test_seed_determinism(self):
        hist = synthetic_history(self.rng)[0]
        a = self.ens.rollout(hist, trajectories=16, seed=7)
        b = self.ens.rollout(hist, trajectories=16, seed=7)
        c = self.ens.rollout(hist, trajectories=16, seed=8)
        self.assertTrue(np.array_equal(a.states, b.states))
        self.assertTrue(np.array_equal(a.sustained_risk,
                                       b.sustained_risk))
        self.assertFalse(np.array_equal(a.states, c.states))

    def test_support_and_stability_extreme_histories(self):
        rng = np.random.default_rng(1)
        histories = []
        histories.append(np.zeros((10, 48), np.float32))       # all zero
        sat = np.ones((10, 48), np.float32)
        sat[:, GROUP_IDX["A"]] = 1e9                            # extreme
        sat[:, GROUP_IDX["C"]] = 20.0
        sat[:, GROUP_IDX["D"]] = 2.0
        histories.append(sat)
        for _ in range(20):
            histories.append(synthetic_history(rng)[0])
        for hist in histories:
            r = self.ens.rollout(hist, trajectories=16, seed=5)
            self.assertTrue(np.isfinite(r.states).all())
            self.assertTrue(np.isfinite(r.risk_mean).all())
            b = r.states[..., GROUP_IDX["B"]]
            d = r.states[..., GROUP_IDX["D"]]
            ac = r.states[..., GROUP_IDX["A"] + GROUP_IDX["C"]]
            self.assertTrue(((b >= 0) & (b <= 1)).all())
            self.assertTrue(((d >= 0) & (d <= 2)).all())
            self.assertTrue((ac >= 0).all())

    def test_no_nan_over_many_histories(self):
        rng = np.random.default_rng(2)
        hist = synthetic_history(rng, batch=64)
        r = self.ens.rollout(hist, trajectories=8, seed=1)
        self.assertTrue(np.isfinite(r.states).all())
        self.assertTrue(np.isfinite(r.risk_mean).all())
        self.assertLess(r.clipping_rate, 0.05)

    def test_batch_consistency(self):
        hist = synthetic_history(self.rng, batch=3)
        r = self.ens.rollout(hist, trajectories=4, seed=2)
        self.assertEqual(r.states.shape, (3, 1, 4, 10, 48))
        self.assertEqual(r.risk_mean.shape, (3, 4))

    def test_invalid_inputs_rejected(self):
        hist = synthetic_history(self.rng)[0]
        bad = hist.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.ens.rollout(bad)
        with self.assertRaises(ValueError):
            self.ens.rollout(hist, masks=np.full(10, 2, np.float32))
        with self.assertRaises(ValueError):
            self.ens.rollout(hist, horizon=11)
        with self.assertRaises(ValueError):
            self.ens.rollout(hist, mode="teacher_forced")


class TestMaskHandling(unittest.TestCase):
    def setUp(self):
        self.member, _ = make_member()
        self.ens = ProbabilisticGRUEnsemble([self.member], version="t")
        self.hist = synthetic_history(np.random.default_rng(0))[0]

    def test_all_zero_masks_degraded_labelled(self):
        r = self.ens.rollout(self.hist, masks=np.zeros(10, np.float32),
                             trajectories=4, seed=1)
        self.assertTrue(r.degraded)
        self.assertIn("mask 0", r.degraded_reason)
        # Host block imputed (identity stats -> zeros) in feedback.
        self.assertTrue(np.isfinite(r.states).all())

    def test_mixed_masks_consumed_per_state(self):
        masks = np.array([1, 1, 0, 1, 0, 1, 1, 1, 1, 1], np.float32)
        r = self.ens.rollout(self.hist, masks=masks, trajectories=4,
                             seed=1)
        self.assertFalse(r.degraded)  # last mask observed, carried
        self.assertTrue(np.isfinite(r.states).all())

    def test_future_mask_scenario_honoured(self):
        future = np.ones(10, np.float32)
        future[2:] = 0  # host stream dies at step 3
        r = self.ens.rollout(self.hist, trajectories=4, seed=1,
                             future_masks=future)
        self.assertTrue(r.degraded)
        # Generated host block replaced by imputation from step 3 on.
        host_block = r.states[0, :, 2:, 24:]
        self.assertTrue(np.allclose(host_block, 0.0))


class TestFeedbackProof(unittest.TestCase):
    """Predicted state feeds next step; no true future enters."""

    def test_rollout_depends_only_on_history(self):
        member, _ = make_member()
        ens = ProbabilisticGRUEnsemble([member], version="t")
        hist = synthetic_history(np.random.default_rng(0))[0]
        # The interface accepts no future states at all; two rollouts
        # with identical history/seed are identical regardless of any
        # (unseen) future, and changing history changes the rollout.
        a = ens.rollout(hist, trajectories=8, seed=4)
        b = ens.rollout(hist, trajectories=8, seed=4)
        self.assertTrue(np.array_equal(a.states, b.states))
        hist2 = hist.copy()
        hist2[-1, GROUP_IDX["A"]] *= 50.0
        c = ens.rollout(hist2, trajectories=8, seed=4)
        self.assertFalse(np.array_equal(a.states, c.states))

    def test_step_k_consumes_generated_step_k_minus_1(self):
        # Intercept GRU step inputs: the state consumed at rollout
        # step k+1 must be exactly the generated state of step k
        # (after projection/imputation), never an observed state.
        member, _ = make_member(with_readout=False)
        model = member.dynamics
        consumed = []
        orig_step = model.step

        def spy(x_raw, mask, h, prev_phi):
            consumed.append(x_raw.clone())
            return orig_step(x_raw, mask, h, prev_phi)

        model.step = spy
        hist = synthetic_history(np.random.default_rng(0), batch=2)
        masks = np.ones((2, 10), np.float32)
        out = member.rollout_batch(hist, masks, horizon=10,
                                   trajectories=3, seed=6)
        model.step = orig_step
        # First 10 consumed states are the (replicated) history.
        self.assertEqual(len(consumed), 20)
        generated = out["states"].reshape(2 * 3, 10, 48)
        for k in range(10):
            fed = consumed[10 + k].numpy()
            self.assertTrue(
                np.allclose(fed, generated[:, k], atol=1e-6),
                f"step {k + 1} input is not the generated state")
        # And generated states differ from every history state
        # (free-running, not copying observations forward).
        self.assertFalse(np.allclose(generated[:, 0],
                                     np.repeat(hist[:, -1], 3, 0)))


class TestDistributionsAndLosses(unittest.TestCase):
    def setUp(self):
        self.member, self.stats = make_member()
        self.model = self.member.dynamics

    def test_nll_finite_and_gradients_flow(self):
        self.model.train()
        seq = torch.tensor(synthetic_history(np.random.default_rng(0),
                                             batch=8))
        # extend to 20 states
        seq = torch.cat([seq, seq], 1)
        masks = torch.ones(8, 20)
        loss, parts = stage_a_loss(
            self.model, seq, masks, p_ss=0.5,
            generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in self.model.parameters()
                 if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_nll_endpoint_masses(self):
        # Exact zeros/ones score through hurdle masses, finite NLL.
        params = torch.zeros(4, self.model.param_dim)
        x = torch.zeros(4, 48)
        x[:, GROUP_IDX["B"]] = 1.0
        nll = self.model.nll_per_feature(params, x)
        self.assertTrue(torch.isfinite(nll).all())

    def test_sample_moments_beta(self):
        # Zero/one masses near zero -> samples track Beta mean.
        params = torch.zeros(2000, self.model.param_dim)
        for j in GROUP_IDX["B"]:
            s = self.model._slices[j]
            params[:, s.start] = -20.0
            params[:, s.start + 1] = 20.0
            params[:, s.start + 2] = -20.0
            params[:, s.start + 3] = 0.0   # mu 0.5
            params[:, s.start + 4] = 5.0   # kappa ~ 7
        samples = self.model.sample(params,
                                    torch.Generator().manual_seed(0))
        b = samples[:, GROUP_IDX["B"]]
        self.assertAlmostEqual(float(b.mean()), 0.5, delta=0.03)
        self.assertTrue(((b >= 0) & (b <= 1)).all())

    def test_free_running_and_one_step_nll(self):
        rng = np.random.default_rng(0)
        seq = np.concatenate([synthetic_history(rng, 16)] * 2, 1)
        masks = np.ones((16, 20), np.float32)
        fr = free_running_nll(self.model, seq, masks, trajectories=2)
        os_ = one_step_nll(self.model, seq, masks)
        for report in (fr, os_):
            self.assertTrue(np.isfinite(report["weighted_nll"]))
            self.assertEqual(set(report["per_group_nll"]),
                             {"A", "B", "C", "D"})
        self.assertEqual(len(fr["per_step_nll"]), 10)

    def test_uncertainty_growth(self):
        ens = ProbabilisticGRUEnsemble([self.member], version="t")
        hist = synthetic_history(np.random.default_rng(3), batch=16)
        r = ens.rollout(hist, trajectories=32, seed=9)
        # Design Sec. 8.7: median over histories, step 10 >= step 1.
        # Untrained synthetic model: allow 5% tolerance; trained
        # growth is reported in the dev report.
        per_history = r.spread_by_step.mean(2)  # batch x steps
        self.assertGreaterEqual(
            float(np.median(per_history[:, -1])),
            0.95 * float(np.median(per_history[:, 0])))


class TestRiskReadout(unittest.TestCase):
    def setUp(self):
        self.member, self.stats = make_member()
        self.model = self.member.dynamics
        self.readout = self.member.readout

    def test_stop_gradient_into_dynamics(self):
        # Stage B loss on generated-state features must produce zero
        # gradient in every Stage A parameter.
        for p in self.model.parameters():
            p.requires_grad_(False)
        hist = torch.tensor(synthetic_history(np.random.default_rng(0),
                                              batch=4))
        masks = torch.ones(4, 10)
        with torch.no_grad():
            h, prev = self.model.encode_history(hist, masks)
            params = self.model.params_from_h(h)
            x_hat = self.model.sample(
                params, torch.Generator().manual_seed(0))
            x_hat, _ = self.model.project(x_hat)
            h_next, _ = self.model.step(x_hat, masks[:, -1], h, prev)
        feats = readout_features(
            self.model, h_next.detach(), x_hat.detach(),
            hist[:, -1], torch.zeros(4, 4)).detach()
        logits = self.readout(feats, torch.zeros(4, dtype=torch.long))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, 0], torch.ones(4))
        loss.backward()
        for name, p in self.model.named_parameters():
            self.assertTrue(p.grad is None or not p.grad.abs().sum(),
                            f"gradient leaked into dynamics: {name}")
        readout_grads = [p.grad for p in self.readout.parameters()
                         if p.grad is not None]
        self.assertTrue(readout_grads)

    def test_risk_comes_from_generated_states(self):
        # Same history, different sampling seed -> different generated
        # states -> risk readout output changes with them. A readout
        # on observed history only could not do this.
        ens = ProbabilisticGRUEnsemble([self.member], version="t")
        hist = synthetic_history(np.random.default_rng(0))[0]
        a = ens.rollout(hist, trajectories=32, seed=1)
        b = ens.rollout(hist, trajectories=32, seed=2)
        self.assertFalse(np.allclose(a.states, b.states))
        self.assertFalse(np.allclose(a.sustained_risk, b.sustained_risk))

    def test_labels_are_not_inputs(self):
        # Readout feature width is fixed by generated-state quantities
        # (h 192 + phi 48 + delta 48 + spread 4); no label channel.
        feats = readout_features(
            self.model, torch.zeros(2, 192), torch.zeros(2, 48),
            torch.zeros(2, 48), torch.zeros(2, 4))
        self.assertEqual(feats.shape, (2, 292))
        logits = self.readout(feats, torch.tensor([0, 3]))
        self.assertEqual(logits.shape, (2, 3))  # sustained/onset/int.

    def test_horizon_alignment(self):
        # Risk column i must be read from the generated state at
        # step HORIZON_STEPS[i]: intercept readout inputs and check
        # the phi block equals phi of that step's generated state.
        member = self.member
        seen = {}
        orig_forward = member.readout.forward

        def spy(features, horizon_idx):
            seen[int(horizon_idx[0])] = features.clone()
            return orig_forward(features, horizon_idx)

        member.readout.forward = spy
        hist = synthetic_history(np.random.default_rng(0), batch=2)
        out = member.rollout_batch(hist, np.ones((2, 10), np.float32),
                                   horizon=10, trajectories=3, seed=6)
        member.readout.forward = orig_forward
        states = out["states"].reshape(2 * 3, 10, 48)
        for hi, k in enumerate(HORIZON_STEPS):
            phi_block = seen[hi][:, 192:240].numpy()
            expected = member.dynamics.standardise_phi(
                torch.tensor(states[:, k - 1])).numpy()
            self.assertTrue(np.allclose(phi_block, expected, atol=1e-5),
                            f"horizon step {k} misaligned")

    def test_abstention_flag(self):
        member, _ = make_member()
        ens = ProbabilisticGRUEnsemble([member], version="t",
                                       abstention_width=-1.0)
        hist = synthetic_history(np.random.default_rng(0))[0]
        r = ens.rollout(hist, trajectories=8, seed=1)
        self.assertTrue(r.abstain.all())
        self.assertIn("width", r.abstain_reason)
        ens2 = ProbabilisticGRUEnsemble([member], version="t",
                                        abstention_width=2.0)
        r2 = ens2.rollout(hist, trajectories=8, seed=1)
        self.assertFalse(r2.abstain.any())


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_save_load_reproduces_rollout(self):
        member, stats = make_member()
        ens = ProbabilisticGRUEnsemble([member], version="probgru-test",
                                       abstention_width=0.4)
        hist = synthetic_history(np.random.default_rng(0))[0]
        before = ens.rollout(hist, trajectories=8, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            digest = save_member(Path(tmp) / "member_seed42.pt", member,
                                 stats, ARCH, seed=42)
            manifest = {
                "version": "probgru-test",
                "schema_version": 1,
                "schema_sha256": schema_sha256(),
                "abstention_risk_width": 0.4,
                "members": [{"seed": 42, "file": "member_seed42.pt",
                             "sha256": digest}],
            }
            (Path(tmp) / "manifest.json").write_text(json.dumps(manifest))
            loaded = ProbabilisticGRUEnsemble.load(tmp)
            after = loaded.rollout(hist, trajectories=8, seed=11)
            self.assertTrue(np.array_equal(before.states, after.states))
            self.assertTrue(np.allclose(before.risk_mean,
                                        after.risk_mean))
            # Schema-hash mismatch refuses to load.
            manifest["schema_sha256"] = "0" * 64
            (Path(tmp) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                ProbabilisticGRUEnsemble.load(tmp)
            # Member hash mismatch refuses to load.
            manifest["schema_sha256"] = schema_sha256()
            manifest["members"][0]["sha256"] = "0" * 64
            (Path(tmp) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                ProbabilisticGRUEnsemble.load(tmp)


if __name__ == "__main__":
    unittest.main()
