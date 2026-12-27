"""Programme 3 Phase 1: label integrity + frozen onset definition."""
import pytest

from src.pipeline.mitre import (
    LABEL_TO_FAMILY, audit_label, canonical_label, family_for_label,
    require_known_labels,
)
from src.pipeline.onset import detect_onsets, onset_in_horizon

# Every raw label observed in the 10 CSE-CIC-IDS2018 day files
# (reconciliation in docs/programme3/01_label_integrity_audit.md).
RAW_LABELS = {
    "Benign": "benign",
    "FTP-BruteForce": "brute_force",
    "SSH-Bruteforce": "brute_force",
    "DoS attacks-GoldenEye": "dos",
    "DoS attacks-Slowloris": "dos",
    "DoS attacks-Hulk": "dos",
    "DoS attacks-SlowHTTPTest": "dos",
    "DDoS attacks-LOIC-HTTP": "ddos",
    "DDOS attack-HOIC": "ddos",
    "DDOS attack-LOIC-UDP": "ddos",
    "Brute Force -Web": "web",
    "Brute Force -XSS": "web",
    "SQL Injection": "web",
    "Infilteration": "infiltration",
    "Bot": "botnet",
}


def test_exact_loic_udp_label_maps_to_ddos():
    assert family_for_label("DDOS attack-LOIC-UDP") == "ddos"


@pytest.mark.parametrize("variant", [
    "ddos attack-loic-udp", "  DDOS attack-LOIC-UDP  ",
    "DDOS  attack-LOIC-UDP", "Ddos Attack-Loic-Udp",
])
def test_loic_udp_case_whitespace_variants(variant):
    assert family_for_label(variant) == "ddos"


def test_all_observed_raw_labels_mapped():
    for raw, family in RAW_LABELS.items():
        assert family_for_label(raw) == family, raw


def test_known_aliases():
    assert family_for_label("DDoS attacks-LOIC-UDP") == "ddos"
    assert family_for_label("Infiltration") == "infiltration"


def test_unknown_attack_never_benign():
    rec = audit_label("Some Future Attack-XYZ")
    assert rec["binary_attack"] == 1
    assert rec["family"] is None
    assert rec["status"] == "unknown_attack"
    assert family_for_label("Some Future Attack-XYZ") is None


def test_require_known_labels_raises_on_unknown():
    require_known_labels(["Benign", "Bot", "DDOS attack-LOIC-UDP"])
    with pytest.raises(ValueError, match="unknown attack"):
        require_known_labels(["Benign", "Mystery Attack"])


def test_benign_and_binary_family_consistency():
    for raw, family in RAW_LABELS.items():
        rec = audit_label(raw)
        assert rec["family"] == family
        assert rec["binary_attack"] == (0 if family == "benign" else 1)
        assert rec["canonical"] == canonical_label(raw)
    assert audit_label(" benign ")["status"] == "benign"


def test_family_table_values_are_known_families():
    from src.pipeline.mitre import FAMILIES
    assert set(LABEL_TO_FAMILY.values()) <= set(FAMILIES)


def test_onset_requires_ten_minute_benign_runup():
    presence = [0] * 19 + [1] + [0] * 30 + [1]
    assert detect_onsets(presence) == [50]
    presence = [0] * 20 + [1, 1, 0, 1] + [0] * 20 + [1]
    assert detect_onsets(presence) == [20, 44]


def test_onset_missing_bins_break_eligibility():
    presence = [0] * 25 + [1]
    observed = [True] * 10 + [False] + [True] * 15
    assert detect_onsets(presence, observed) == []


def test_onset_in_horizon():
    assert onset_in_horizon([30], anchor=20, horizon_bins=10)
    assert not onset_in_horizon([30], anchor=30, horizon_bins=10)
    assert not onset_in_horizon([30], anchor=19, horizon_bins=10)
