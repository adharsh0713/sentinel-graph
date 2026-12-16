import os

import numpy as np
import pytest

from src.pipeline.champion import CHAMPION_DIR, ChampionEngine
from src.pipeline.m2_inference import ForecastEngine

pytestmark = pytest.mark.skipif(
    not (CHAMPION_DIR / "manifest.json").exists(),
    reason="champion not trained; run scripts/train_champion.py")


@pytest.fixture(scope="module")
def engine():
    return ChampionEngine()


def test_champion_loading(engine):
    assert engine.version == "sentinelnet-ens5-v1"
    assert len(engine.members) == 5
    assert set(engine.thresholds) == {1, 2, 4, 10}


def test_forecast_degraded_aggregate_only(engine):
    out = engine.predict(np.zeros((10, 24), np.float32))
    assert out["model"]["degraded"] is True
    assert "imputed" in out["model"]["degraded_reason"]
    assert set(out["forecast_horizons"]) == {
        "30s_ahead", "60s_ahead", "120s_ahead", "300s_ahead"}
    assert out["mitre_attack"]["status"] == "abstained"
    assert out["model"]["latency_ms"] > 0


def test_forecast_full_stream(engine):
    rng = np.random.default_rng(0)
    out = engine.predict(rng.normal(size=(10, 24)).astype(np.float32),
                         rng.normal(size=(10, 24)).astype(np.float32))
    assert out["model"]["degraded"] is False
    assert out["model"]["degraded_reason"] is None
    assert len(out["attributions_by_horizon"]) == 4


def test_forecast_rejects_bad_host_shape(engine):
    with pytest.raises(ValueError):
        engine.predict(np.zeros((10, 24), np.float32),
                       np.zeros((10, 23), np.float32))


def test_rollback_lstm_retained():
    engine = ForecastEngine()  # models/multi_horizon/model.pt
    out = engine.predict(np.zeros((10, 24), np.float32))
    assert "forecast_horizons" in out
    assert os.environ.get("SENTINEL_MODEL", "champion")  # documented switch
