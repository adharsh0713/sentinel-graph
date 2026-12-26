"""Stage 6 integration: challenger identity, registry gate, CLI
explicit selection (default SentinelNet), trajectory attribution
with perturbation check, champion/offline regression.

Synthetic members for attribution; real checkpoint for registry/CLI
identity checks. No evaluation data loaded.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sentinel_cli import analyse  # noqa: E402
from src.pipeline.probabilistic_gru import (  # noqa: E402
    FeatureStats, Member, ProbabilisticGRU, ProbabilisticGRUEnsemble,
    RiskReadout, schema_sha256)
from src.pipeline.probabilistic_gru_explain import (  # noqa: E402
    trajectory_attribution)
from src.pipeline.registry import (  # noqa: E402
    PROBGRU_ID, ModelRegistry, RegistryError, build_default_registry,
    build_probgru_entry)


def tmp_registry(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(build_default_registry()))
    return ModelRegistry(path=path, audit_path=tmp_path / "audit.jsonl")


def test_challenger_registered_separate_champion_untouched(tmp_path):
    reg = tmp_registry(tmp_path)
    assert reg.champion()["id"] == "sentinelnet-ens5-v1"
    assert reg.data["champion_id"] == "sentinelnet-ens5-v1"
    entry = reg.get(PROBGRU_ID)
    assert entry["kind"] == "probabilistic_gru_transition"
    assert entry["status"] == "candidate"
    assert entry["version"] == "probgru-ens5-v1"
    assert entry["contract"]["host_features"] == 24
    assert entry["contract"]["aggregate_features"] == 24
    assert entry["schema_sha256"] == schema_sha256()
    assert entry["contract"]["schema_sha256"] == schema_sha256()
    assert entry["dynamics_evidence"]["sealed_status"].startswith(
        "INCONCLUSIVE_blocked")
    assert "mean_test_f1" not in entry["metrics"]
    assert reg.verify(entry)["ok"]
    assert reg.verify(reg.champion())["ok"]


def test_registry_file_champion_entry_unchanged():
    on_disk = json.loads((ROOT / "models/registry.json").read_text())
    assert on_disk["champion_id"] == "sentinelnet-ens5-v1"
    champ = [e for e in on_disk["entries"]
             if e["id"] == "sentinelnet-ens5-v1"][0]
    manifest = json.loads(
        (ROOT / "models/champion/manifest.json").read_text())
    for art in champ["artifacts"]:
        digest = hashlib.sha256(
            (ROOT / art["path"]).read_bytes()).hexdigest()
        assert digest == art["sha256"]
    assert champ["thresholds_by_horizon_seconds"] == \
        manifest["thresholds_by_horizon_seconds"]
    probgru = [e for e in on_disk["entries"] if e["id"] == PROBGRU_ID]
    assert len(probgru) == 1
    assert probgru[0]["status"] == "candidate"


def test_promotion_gate_blocks_challenger_without_sealed(tmp_path):
    reg = tmp_registry(tmp_path)
    gate = reg.promotion_gate(reg.get(PROBGRU_ID))
    assert not gate["passed"]
    assert gate["checks"]["host_contract"] is True
    assert gate["checks"]["schema_hash"] is True
    assert gate["checks"]["sealed_evidence"] is False
    assert gate["checks"]["metrics_present"] is False
    with pytest.raises(RegistryError):
        reg.promote(PROBGRU_ID)
    assert reg.champion()["id"] == "sentinelnet-ens5-v1"


def test_gate_rejects_challenger_with_broken_host_or_schema(tmp_path):
    reg = tmp_registry(tmp_path)
    entry = copy.deepcopy(build_probgru_entry())
    entry["id"] = "probgru-broken-host"
    entry["contract"]["host_features"] = 0
    reg.register(entry)
    gate = reg.promotion_gate(reg.get("probgru-broken-host"))
    assert gate["checks"]["host_contract"] is False

    entry2 = copy.deepcopy(build_probgru_entry())
    entry2["id"] = "probgru-broken-schema"
    entry2["schema_sha256"] = "0" * 64
    reg.register(entry2)
    gate2 = reg.promotion_gate(reg.get("probgru-broken-schema"))
    assert gate2["checks"]["schema_hash"] is False

    entry3 = copy.deepcopy(build_probgru_entry())
    entry3["id"] = "probgru-no-dynamics"
    entry3["dynamics_evidence"] = {}
    reg.register(entry3)
    gate3 = reg.promotion_gate(reg.get("probgru-no-dynamics"))
    assert gate3["checks"]["dynamics_evidence"] is False


def synthetic_ensemble():
    members = []
    for seed in (42, 1):
        torch_seed = seed
        import torch
        torch.manual_seed(torch_seed)
        member = Member(
            ProbabilisticGRU(FeatureStats.identity(), dropout=0.0),
            RiskReadout(dropout=0.0), seed=seed)
        member.dynamics.eval()
        member.readout.eval()
        members.append(member)
    return ProbabilisticGRUEnsemble(members, version="synthetic")


def synthetic_history():
    rng = np.random.default_rng(3)
    hist = np.abs(rng.normal(20, 10, (10, 48))).astype(np.float32)
    hist[:, 24:36] = np.abs(rng.normal(3, 1, (10, 12)))
    hist[:, [8, 9, 10, 11, 16, 17, 18, 19, 20, 21]] = 0.3
    hist[:, 47] = 1.0
    # One dominant signal feature so attribution has something to find.
    hist[:, 1] = np.linspace(100, 5000, 10)
    return hist


def test_trajectory_attribution_gradient_times_input():
    ens = synthetic_ensemble()
    hist = synthetic_history()
    out = trajectory_attribution(ens, hist, np.ones(10, np.float32),
                                 horizon_step=10, top_k=5)
    assert "gradient-times-input" in out["method"]
    assert "not SHAP" in out["method"]
    assert len(out["per_feature"]) == 48
    assert 0.0 <= out["deterministic_sustained_risk"] <= 1.0
    check = out["perturbation_check"]
    assert check["top_k"] == 5
    assert check["top_k_risk_delta"] >= 0
    # Perturbation verdict is reported either way, never hidden.
    assert isinstance(check["passed"], bool)
    with pytest.raises(ValueError):
        trajectory_attribution(ens, hist, np.ones(10, np.float32),
                               horizon_step=3)


def test_cli_default_is_sentinelnet_challenger_explicit():
    sample = ROOT / "samples/dashboard_attack_true_positive.csv"
    default = analyse(sample)
    assert "SentinelNet" in default["model"]
    assert "champion" in default["model"]
    challenger = analyse(sample, model="probabilistic_gru_transition")
    assert challenger["model_identity"] == \
        "probabilistic_gru_transition"
    assert challenger["schema_sha256"] == schema_sha256()
    t = challenger["timeline"][0]
    assert set(t["risk_by_horizon"]) == {"30s", "60s", "120s", "300s"}
    assert t["degraded"] is True        # sequence CSV: host missing
    assert t["host_coverage"] == 0.0
    assert "not SHAP" in t["attribution_method"]
    assert "perturbation" not in t["attribution_method"]
    assert isinstance(
        t["attribution_perturbation_check"]["passed"], bool)
    with pytest.raises(ValueError):
        analyse(sample, model="not-a-model")


def test_champion_offline_regression_samples():
    attack = analyse(ROOT / "samples/dashboard_attack_true_positive.csv")
    benign = analyse(ROOT / "samples/dashboard_benign_true_negative.csv")
    assert attack["timeline"][0]["flagged"] is True
    assert benign["flagged_windows"] == 0
    assert attack["timeline"][0]["degraded"] is True
