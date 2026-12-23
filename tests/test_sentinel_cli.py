import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sentinel_cli import analyse, load_states  # noqa: E402


def test_sequence_csv_sample_offline():
    result = analyse(ROOT / "samples/dashboard_attack_true_positive.csv")
    assert result["offline"] is True
    assert result["input_kind"] == "sequence_csv"
    assert result["windows_scored"] == 1
    t = result["timeline"][0]
    assert t["flagged"] is True
    assert t["degraded"] is True  # aggregate-only, labelled
    assert len(t["stage_progression"]) == 4
    assert t["top_features"]
    assert "not SHAP" in t["attribution_method"]


def test_benign_sample_not_flagged():
    result = analyse(ROOT / "samples/dashboard_benign_true_negative.csv")
    assert result["flagged_windows"] == 0


def test_load_states_rejects_unknown(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"\x00")
    try:
        load_states(p)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
