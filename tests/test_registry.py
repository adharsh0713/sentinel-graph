import copy, json
import numpy as np
import pytest
from src.pipeline.registry import (ModelRegistry, RegistryError, ShadowScorer,
                                   build_default_registry)

def tmp_registry(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(build_default_registry()))
    return ModelRegistry(path=path, audit_path=tmp_path / "audit.jsonl")

def test_registry_integrity_and_champion(tmp_path):
    reg = tmp_registry(tmp_path)
    assert reg.champion()["id"] == "sentinelnet-ens5-v1"
    assert reg.verify(reg.champion())["ok"]
    assert reg.verify(reg.get("gru10-challenger"))["ok"]
    assert not reg.verify(reg.get("tcn10-benchmark"))["ok"]  # no artifact

def test_promotion_gate_rejects_gru(tmp_path):
    reg = tmp_registry(tmp_path)
    gate = reg.promotion_gate(reg.get("gru10-challenger"))
    assert not gate["passed"]
    assert not gate["checks"]["f1_at_least_champion"]
    with pytest.raises(RegistryError):
        reg.promote("gru10-challenger")
    assert reg.champion()["id"] == "sentinelnet-ens5-v1"

def test_promotion_gate_accepts_better_candidate_and_rollback(tmp_path):
    reg = tmp_registry(tmp_path)
    entry = copy.deepcopy(reg.get("gru10-challenger"))
    entry["id"] = "gru10-v2-test"
    entry["metrics"] = {"mean_test_f1": 0.80, "quiet_day_h1_f1_mean": 0.30,
                        "onsets": {"total": 5, "caught_at_or_before": 1}}
    reg.register(entry)
    result = reg.promote("gru10-v2-test", actor="test", reason="gate pass")
    assert result["champion_id"] == "gru10-v2-test"
    assert reg.champion()["status"] == "champion"
    back = reg.rollback(actor="test")
    assert back["champion_id"] == "sentinelnet-ens5-v1"
    audit = (tmp_path / "audit.jsonl").read_text()
    assert "promote" in audit and "rollback" in audit

def test_register_cannot_create_champion(tmp_path):
    reg = tmp_registry(tmp_path)
    with pytest.raises(RegistryError):
        reg.register({"id": "x", "version": "x", "kind": "gru",
                      "status": "champion", "contract": {}, "metrics": {}})

def test_shadow_isolation_and_sampling(tmp_path):
    reg = tmp_registry(tmp_path)
    shadow = ShadowScorer(reg, "gru10-challenger", 1.0,
                          log_path=tmp_path / "shadow.jsonl")
    seq = np.zeros((10, 24), dtype=np.float32)
    fc = {"forecast_horizons": {"30s_ahead": 0.1},
          "early_warning": {"status": "NORMAL"},
          "model": {"version": "sentinelnet-ens5-v1"}}
    assert shadow.observe(seq, None, fc) is None
    assert shadow.status()["counters"]["scored"] == 1
    # Broken shadow must not raise into forecast path.
    shadow._scorer = object()
    assert shadow.observe(seq, None, fc) is None
    assert shadow.status()["counters"]["errors"] == 1
    # Incompatible contract loads as disabled, not an exception.
    bad = ShadowScorer(reg, "lstm30-challenger", 1.0,
                       log_path=tmp_path / "s2.jsonl")
    assert not bad.status()["enabled"] and bad.status()["load_error"]
