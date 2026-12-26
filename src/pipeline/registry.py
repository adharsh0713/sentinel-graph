"""Model registry, shadow serving, gated promotion/rollback (ADR-0033).

Registry file: models/registry.json — versioned entries with artifact
hashes, feature contract, metrics, caveats, provenance, status
(champion|shadow|candidate|retired). Integrity is verified on load.
Promotion is gated (predeclared criteria, ADR-0033) and never automatic;
rollback to the previous champion bypasses the beat-the-champion gate but
not integrity/contract checks. Every switch is audit-logged.
Shadow scoring never affects the forecast response or alerts.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "models/registry.json"
AUDIT_PATH = ROOT / "logs/model_switch_audit.jsonl"
SHADOW_LOG_PATH = ROOT / "logs/shadow_comparison.jsonl"
STATUSES = ("champion", "shadow", "candidate", "retired")
SERVABLE_KINDS = ("sentinelnet_ensemble", "lstm", "gru",
                  "probabilistic_gru_transition")
#: Challenger identity (Stage 6). Candidate only; never the default,
#: promotion blocked until ADR-0077 sealed evidence exists.
PROBGRU_ID = "probabilistic_gru_transition"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact(rel: str) -> dict:
    p = ROOT / rel
    return {"path": rel, "sha256": sha256_file(p) if p.exists() else None,
            "exists": p.exists()}


def build_default_registry() -> dict:
    """Seed registry from artifacts that exist in the repo today."""
    champ_manifest = json.loads(
        (ROOT / "models/champion/manifest.json").read_text())
    entries = [
        {
            "id": "sentinelnet-ens5-v1", "version": champ_manifest["version"],
            "kind": "sentinelnet_ensemble", "status": "champion",
            "artifacts": [_artifact(f"models/champion/{m['file']}")
                          for m in champ_manifest["members"]]
                         + [_artifact("models/champion/manifest.json")],
            "contract": {"sequence_length": 10, "state_seconds": 30,
                         "aggregate_features": 24, "host_features": 24,
                         "horizons_seconds": [30, 60, 120, 300],
                         "degraded_mode": "aggregate-only, host imputed, labelled"},
            "thresholds_by_horizon_seconds":
                champ_manifest["thresholds_by_horizon_seconds"],
            "metrics": champ_manifest["metrics_test"],
            "caveats": champ_manifest["caveats"],
            "provenance": {"adr": ["0026", "0031"],
                           "training": champ_manifest["training"]},
        },
        {
            "id": "lstm10-rollback", "version": "lstm-10-rollback",
            "kind": "lstm", "status": "retired", "role": "rollback",
            "artifacts": [_artifact("models/multi_horizon/model.pt")],
            "contract": {"sequence_length": 10, "state_seconds": 30,
                         "aggregate_features": 24, "host_features": 0,
                         "horizons_seconds": [30, 60, 120, 300]},
            "metrics": {"mean_test_f1": 0.253, "seed": 42,
                        "note": "corrected-protocol seed-42; multi-seed "
                                "0.573±0.183 (ADR-0021)"},
            "caveats": ["Worst seed of five; retained only as rollback"],
            "provenance": {"adr": ["0019", "0021", "0031"]},
        },
        {
            "id": "gru10-challenger", "version": "gru-10-seed42",
            "kind": "gru", "status": "shadow",
            "artifacts": [_artifact("models/gru_challenger/model.pt")],
            "contract": {"sequence_length": 10, "state_seconds": 30,
                         "aggregate_features": 24, "host_features": 0,
                         "horizons_seconds": [30, 60, 120, 300]},
            "metrics": {"mean_test_f1": 0.670, "multiseed_mean_test_f1": 0.668,
                        "multiseed_sd": 0.004, "quiet_day_h1_f1_mean": 0.0,
                        "onsets": {"total": 5, "caught_at_or_before": 0}},
            "caveats": ["Botnet-driven aggregate; quiet days 0.000",
                        "Validation ranking below chance (ADR-0021)"],
            "provenance": {"adr": ["0015", "0021", "0024"]},
        },
        {
            "id": "lstm30-challenger", "version": "lstm-30-seed42",
            "kind": "lstm", "status": "candidate",
            "artifacts": [_artifact("models/lstm30_challenger/model.pt")],
            "contract": {"sequence_length": 30, "state_seconds": 30,
                         "aggregate_features": 24, "host_features": 0,
                         "horizons_seconds": [30, 60, 120, 300]},
            "metrics": {"mean_test_f1": 0.652, "multiseed_mean_test_f1": 0.604,
                        "multiseed_sd": 0.082,
                        "note": "best ranking; threshold swing by seed"},
            "caveats": ["15-minute history contract: not shadow-scorable on "
                        "10-step serving traffic without an adapter"],
            "provenance": {"adr": ["0020", "0021", "0022"]},
        },
        {
            "id": "gnn-subset", "version": "gnn-subset-v1",
            "kind": "gnn", "status": "retired",
            "artifacts": [_artifact("models/gnn_challenger.pt")],
            "contract": {"sequence_length": 10, "state_seconds": 30,
                         "aggregate_features": 0, "host_features": 0,
                         "input": "host interaction graph per state",
                         "horizons_seconds": [30, 60, 120, 300]},
            "metrics": {"mean_test_f1": 0.161, "quiet_day_h1_f1_mean": 0.265,
                        "note": "5-seed subset ensemble; gate not passed"},
            "caveats": ["Subset host coverage (~23/440 hosts/day)",
                        "Full-coverage retrain pending (ADR-0030)"],
            "provenance": {"adr": ["0018", "0025"]},
        },
        {
            "id": "tcn10-benchmark", "version": "tcn-10-benchmark",
            "kind": "tcn", "status": "retired",
            "artifacts": [],
            "contract": {"sequence_length": 10, "state_seconds": 30,
                         "aggregate_features": 24, "host_features": 0,
                         "horizons_seconds": [30, 60, 120, 300]},
            "metrics": {"mean_test_f1": 0.660, "multiseed_sd": 0.025,
                        "quiet_day_h1_f1_mean": 0.075},
            "caveats": ["No checkpoint retained; benchmark record only, "
                        "not servable or shadow-scorable"],
            "provenance": {"adr": ["0022"]},
        },
    ]
    probgru = build_probgru_entry()
    if probgru is not None:
        entries.append(probgru)
    return {"schema_version": 1, "champion_id": "sentinelnet-ens5-v1",
            "previous_champion_id": "lstm10-rollback", "entries": entries}


def build_probgru_entry() -> dict | None:
    """Registry entry for the probabilistic-GRU challenger.

    Separate identity ``probabilistic_gru_transition``, candidate
    status, host contract + schema hash + dynamics evidence carried
    explicitly (audit Section 2 gap). Metrics are dev-only and
    labelled as such; there is deliberately no ``mean_test_f1``
    (exposed test never loaded, sealed data does not exist), so the
    promotion gate cannot pass. Champion entry/default untouched.
    """
    manifest_path = ROOT / "models/probabilistic_gru/manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    dynamics_evidence = {
        "report": "reports/probabilistic_gru_dev_evaluation.json",
        "surface": "dev (train+val) exploratory, not sealed",
        "sealed_status": "INCONCLUSIVE_blocked_no_sealed_data",
    }
    metrics = {"dev_only": True,
               "note": "exploratory dev metrics; no exposed-test or "
                       "sealed metrics exist"}
    report_path = ROOT / "reports/probabilistic_gru_dev_evaluation.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        dyn = report["dynamics"]
        dynamics_evidence.update({
            "transition_mae_mean_steps_1_2_4_compact23":
                dyn["transition_mae_mean_steps_1_2_4_compact23"],
            "strongest_simple_baseline":
                dyn["strongest_simple_baseline_named_on_dev"],
            "relative_improvement_vs_strongest":
                dyn["relative_improvement_vs_strongest"],
            "day_clustered_ci95_relative_improvement":
                dyn["day_clustered_ci_relative_improvement_vs_ridge_ar"]
                ["ci95"],
        })
        metrics.update({
            "dev_mean_pr_auc": report["risk"]["probabilistic_gru"]
            ["mean_pr_auc"],
            "dev_mean_pr_auc_matched_lr": report["risk"]
            ["matched_lr_490"]["mean_pr_auc"],
            "dev_mean_pr_auc_diff_vs_lr": report["risk"]
            ["mean_pr_auc_diff_challenger_minus_lr"],
            "onsets_dev_descriptive": {
                "total": report["onset"]["events_total"],
                "caught_before_onset_any_horizon":
                    report["onset"]["caught_before_onset_any_horizon"],
            },
        })
    return {
        "id": PROBGRU_ID,
        "version": manifest["version"],
        "kind": "probabilistic_gru_transition",
        "status": "candidate",
        "artifacts": [_artifact(f"models/probabilistic_gru/{m['file']}")
                      for m in manifest["members"]]
                     + [_artifact("models/probabilistic_gru/manifest.json")],
        "contract": {"sequence_length": 10, "state_seconds": 30,
                     "aggregate_features": 24, "host_features": 24,
                     "mask_feature": "host_coverage_mask (conditioned, "
                                     "never generated)",
                     "horizons_seconds": [30, 60, 120, 300],
                     "schema_version": manifest["schema_version"],
                     "schema_sha256": manifest["schema_sha256"],
                     "config_sha256": manifest["config_sha256"],
                     "degraded_mode": "per-state mask; host imputed "
                                      "where mask 0, labelled degraded"},
        "schema_sha256": manifest["schema_sha256"],
        "dynamics_evidence": dynamics_evidence,
        "thresholds_by_horizon_seconds": {},
        "metrics": metrics,
        "caveats": [
            "Candidate/research only; champion sentinelnet-ens5-v1 "
            "unchanged and still serving by default",
            "No sealed evaluation exists (ADR-0077 addendum "
            "required); promotion gate cannot pass",
            "Dev dynamics lose to ridge AR (-1.5%, CI includes 0); "
            "pooled dev risk diff vs matched LR is in-sample "
            "dominated and validation days trail LR (Stage 4 "
            "report); recorded as a bound",
            "No onset/early-warning or MITRE-stage claim",
        ],
        "provenance": {"adr": ["0076", "0077"],
                       "design": "docs/research/probabilistic_gru_design.md",
                       "dev_report": "docs/research/probabilistic_gru_dev_report.md",
                       "dev_evaluation": "docs/research/probabilistic_gru_dev_evaluation.md"},
    }


class RegistryError(Exception):
    pass


class ModelRegistry:
    def __init__(self, path=None, root=None, audit_path=None):
        self.path = Path(path) if path else REGISTRY_PATH
        self.root = Path(root) if root else ROOT
        self.audit_path = Path(audit_path) if audit_path else AUDIT_PATH
        self._lock = threading.Lock()
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = build_default_registry()
            self._save()

    # -- persistence ---------------------------------------------------
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)  # atomic switch

    def _audit(self, action, detail):
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "action": action, **detail}
            with open(self.audit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    # -- queries ---------------------------------------------------------
    def list_entries(self):
        return self.data["entries"]

    def get(self, model_id):
        for e in self.data["entries"]:
            if e["id"] == model_id:
                return e
        raise RegistryError(f"Unknown model id: {model_id}")

    def champion(self):
        return self.get(self.data["champion_id"])

    def verify(self, entry) -> dict:
        """Integrity: every artifact exists and hash matches."""
        problems = []
        if not entry.get("artifacts"):
            problems.append("no artifacts registered")
        for art in entry.get("artifacts", []):
            p = self.root / art["path"]
            if not p.exists():
                problems.append(f"missing artifact {art['path']}")
            elif art.get("sha256") and sha256_file(p) != art["sha256"]:
                problems.append(f"hash mismatch {art['path']}")
        return {"ok": not problems, "problems": problems}

    def register(self, entry: dict):
        for field in ("id", "version", "kind", "contract", "metrics"):
            if field not in entry:
                raise RegistryError(f"entry missing {field}")
        if entry.get("status", "candidate") not in STATUSES:
            raise RegistryError(f"bad status {entry.get('status')}")
        if entry.get("status") == "champion":
            raise RegistryError("register cannot create a champion; "
                                "use gated promotion")
        with self._lock:
            if any(e["id"] == entry["id"] for e in self.data["entries"]):
                raise RegistryError(f"duplicate id {entry['id']}")
            entry.setdefault("status", "candidate")
            entry.setdefault("caveats", [])
            entry.setdefault("provenance", {})
            for art in entry.get("artifacts", []):
                if not art.get("sha256"):
                    art.update(_artifact(art["path"]))
            self.data["entries"].append(entry)
            self._save()
            self._audit("register", {"model_id": entry["id"]})
        return entry

    # -- promotion gate (predeclared, ADR-0033) --------------------------
    def promotion_gate(self, entry) -> dict:
        """Criteria declared in ADR-0033 before any Phase-3 evaluation:
        integrity ok; servable kind; contract compatible with serving
        (10x30s, aggregate 24, horizons 30/60/120/300); metrics present;
        mean test F1 >= champion; quiet-day h1 >= champion quiet
        (when champion reports it); onsets reported."""
        champ = self.champion()
        checks = {}
        checks["integrity"] = self.verify(entry)["ok"]
        checks["servable_kind"] = entry["kind"] in SERVABLE_KINDS
        c = entry.get("contract", {})
        checks["contract_compatible"] = (
            c.get("sequence_length") == 10 and c.get("state_seconds") == 30
            and c.get("aggregate_features") == 24
            and c.get("horizons_seconds") == [30, 60, 120, 300])
        m = entry.get("metrics", {})
        checks["metrics_present"] = isinstance(m.get("mean_test_f1"), (int, float))
        champ_f1 = champ.get("metrics", {}).get("mean_test_f1")
        checks["f1_at_least_champion"] = bool(
            checks["metrics_present"] and champ_f1 is not None
            and m["mean_test_f1"] >= champ_f1)
        champ_quiet = champ.get("metrics", {}).get("quiet_day_h1_f1_mean")
        if champ_quiet is not None:
            q = m.get("quiet_day_h1_f1_mean")
            checks["quiet_at_least_champion"] = bool(
                isinstance(q, (int, float)) and q >= champ_quiet)
        checks["onsets_reported"] = "onsets" in m or \
            "onsets_dev_descriptive" in m
        # Stage 6 extension (audit Section 2 / ADR-0076): a
        # 49-schema dynamics challenger must prove its host
        # contract, schema hash, and dynamics evidence, and cannot
        # promote without sealed evidence. Other kinds are
        # unaffected (checks pass as not-applicable).
        if entry.get("kind") == "probabilistic_gru_transition":
            checks["host_contract"] = c.get("host_features") == 24
            schema_hash = entry.get("schema_sha256")
            checks["schema_hash"] = bool(
                isinstance(schema_hash, str)
                and len(schema_hash) == 64
                and c.get("schema_sha256") == schema_hash)
            evidence = entry.get("dynamics_evidence") or {}
            checks["dynamics_evidence"] = bool(
                evidence.get("report")
                and evidence.get("strongest_simple_baseline")
                and isinstance(
                    evidence.get("relative_improvement_vs_strongest"),
                    (int, float)))
            checks["sealed_evidence"] = bool(
                evidence.get("sealed_status") == "passed"
                and isinstance(m.get("sealed_mean_pr_auc"),
                               (int, float)))
        else:
            checks["host_contract"] = True
            checks["schema_hash"] = True
            checks["dynamics_evidence"] = True
            checks["sealed_evidence"] = True
        return {"passed": all(checks.values()), "checks": checks,
                "champion_id": champ["id"], "candidate_id": entry["id"]}

    def promote(self, model_id, actor="cli", reason=""):
        with self._lock:
            entry = self.get(model_id)
            if entry["id"] == self.data["champion_id"]:
                raise RegistryError("already champion")
            gate = self.promotion_gate(entry)
            if not gate["passed"]:
                self._audit("promote_rejected",
                            {"model_id": model_id, "actor": actor,
                             "reason": reason, "gate": gate})
                raise RegistryError(
                    f"promotion gate failed: "
                    f"{[k for k, v in gate['checks'].items() if not v]}")
            old = self.champion()
            old["status"] = "retired"
            old["role"] = "rollback"
            entry["status"] = "champion"
            entry.pop("role", None)
            self.data["previous_champion_id"] = old["id"]
            self.data["champion_id"] = entry["id"]
            self._save()
            self._audit("promote", {"from": old["id"], "to": entry["id"],
                                    "actor": actor, "reason": reason,
                                    "gate": gate})
            return {"champion_id": entry["id"], "previous_id": old["id"],
                    "gate": gate}

    def rollback(self, actor="cli", reason=""):
        """Switch back to previous champion. Integrity + contract checked;
        beat-the-champion gate intentionally not applied."""
        with self._lock:
            prev_id = self.data.get("previous_champion_id")
            if not prev_id:
                raise RegistryError("no previous champion recorded")
            prev = self.get(prev_id)
            integrity = self.verify(prev)
            if not integrity["ok"]:
                raise RegistryError(
                    f"rollback integrity failed: {integrity['problems']}")
            if prev["kind"] not in SERVABLE_KINDS:
                raise RegistryError("previous champion not servable")
            cur = self.champion()
            cur["status"] = "retired"
            cur["role"] = "rollback"
            prev["status"] = "champion"
            prev.pop("role", None)
            self.data["previous_champion_id"] = cur["id"]
            self.data["champion_id"] = prev["id"]
            self._save()
            self._audit("rollback", {"from": cur["id"], "to": prev["id"],
                                     "actor": actor, "reason": reason})
            return {"champion_id": prev["id"], "previous_id": cur["id"]}


# -- shadow serving ------------------------------------------------------

class _AggregateScorer:
    """GRU/LSTM aggregate-only scorer (risks + thresholds, no attributions)."""
    def __init__(self, entry, root=ROOT):
        import numpy as np
        import torch
        from torch import nn
        self.entry = entry
        ckpt_path = root / entry["artifacts"][0]["path"]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.mean = np.asarray(ckpt["feature_mean"], np.float32)
        self.std = np.asarray(ckpt["feature_std"], np.float32)
        self.thresholds = {int(k): float(v)
                           for k, v in ckpt.get("thresholds", {}).items()}
        hidden = int(ckpt["hidden_dim"])

        class Net(nn.Module):
            def __init__(self, kind):
                super().__init__()
                enc = nn.GRU if kind == "gru" else nn.LSTM
                self.encoder = enc(24, hidden, num_layers=2,
                                   batch_first=True, dropout=.2)
                self.risk_heads = nn.ModuleList(
                    [nn.Linear(hidden, 1) for _ in range(4)])
                self.intensity_heads = nn.ModuleList(
                    [nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
                     for _ in range(4)])

            def forward(self, x):
                out, _ = self.encoder(x)
                z = out[:, -1]
                return torch.cat([h(z) for h in self.risk_heads], 1)

        self.model = Net(entry["kind"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._torch = torch

    def risks(self, sequence, host_features=None):
        import numpy as np
        x = np.asarray(sequence, dtype=np.float32)
        if x.shape != (10, 24):
            raise ValueError(f"shadow expected (10,24), got {x.shape}")
        z = self._torch.tensor(((x - self.mean) / self.std)[None],
                               dtype=self._torch.float32)
        with self._torch.no_grad():
            probs = self._torch.sigmoid(self.model(z))[0].numpy()
        return {f"{h}s_ahead": float(probs[i])
                for i, h in enumerate((30, 60, 120, 300))}


class ShadowScorer:
    """Scores traffic in parallel; never affects response or alerts.
    Failure-isolated, sampled, comparison-logged."""
    def __init__(self, registry: ModelRegistry, model_id=None,
                 sample_rate=1.0, log_path=None, rng=None):
        self.registry = registry
        self.model_id = model_id
        self.sample_rate = max(0.0, min(1.0, float(sample_rate)))
        self.log_path = Path(log_path) if log_path else SHADOW_LOG_PATH
        self.rng = rng or random.Random()
        self._scorer = None
        self._load_error = None
        self.recent = deque(maxlen=200)
        self.counters = {"scored": 0, "sampled_out": 0, "errors": 0,
                         "alert_agree": 0, "alert_disagree": 0}
        if model_id:
            self.configure(model_id, sample_rate)

    def configure(self, model_id, sample_rate=1.0):
        self.model_id = model_id
        self.sample_rate = max(0.0, min(1.0, float(sample_rate)))
        self._scorer = None
        self._load_error = None
        if not model_id:
            return self.status()
        try:
            entry = self.registry.get(model_id)
            integrity = self.registry.verify(entry)
            if not integrity["ok"]:
                raise RegistryError(f"integrity: {integrity['problems']}")
            if entry["contract"].get("sequence_length") != 10:
                raise RegistryError(
                    "shadow contract incompatible: sequence_length "
                    f"{entry['contract'].get('sequence_length')} != 10")
            if entry["kind"] in ("gru", "lstm"):
                self._scorer = _AggregateScorer(entry, self.registry.root)
            elif entry["kind"] == "probabilistic_gru_transition":
                self._scorer = _ProbGRUAdapter(entry, self.registry.root)
            elif entry["kind"] == "sentinelnet_ensemble":
                from src.pipeline.champion import ChampionEngine
                engine = ChampionEngine()
                self._scorer = _ChampionAdapter(engine)
            else:
                raise RegistryError(
                    f"kind {entry['kind']} not shadow-scorable on forecast traffic")
        except Exception as exc:  # failure isolation starts at load
            self._load_error = str(exc)
        return self.status()

    def status(self):
        recent = list(self.recent)
        deltas = [abs(r["risk_delta_30s"]) for r in recent
                  if r.get("risk_delta_30s") is not None]
        return {"enabled": bool(self.model_id and self._scorer),
                "model_id": self.model_id,
                "sample_rate": self.sample_rate,
                "load_error": self._load_error,
                "counters": dict(self.counters),
                "mean_abs_risk_delta_30s": (sum(deltas) / len(deltas)
                                            if deltas else None),
                "recent": recent[-10:]}

    def observe(self, sequence, host_features, champion_forecast):
        """Fire-and-forget comparison. Returns None always; swallows errors."""
        if not self.model_id or self._scorer is None:
            return None
        if self.rng.random() > self.sample_rate:
            self.counters["sampled_out"] += 1
            return None
        try:
            t0 = time.perf_counter()
            risks = self._scorer.risks(sequence, host_features)
            latency_ms = (time.perf_counter() - t0) * 1000
            champ_risks = champion_forecast.get("forecast_horizons", {})
            champ_alert = champion_forecast.get(
                "early_warning", {}).get("status") != "NORMAL"
            entry = self.registry.get(self.model_id)
            thr = entry.get("thresholds_by_horizon_seconds", {}).get("30")
            if thr is None and hasattr(self._scorer, "thresholds"):
                thr = self._scorer.thresholds.get(1)
            shadow_alert = (risks.get("30s_ahead", 0) >= thr
                            if thr is not None else None)
            agree = (shadow_alert == champ_alert
                     if shadow_alert is not None else None)
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "shadow_model": self.model_id,
                "champion_version": champion_forecast.get(
                    "model", {}).get("version"),
                "shadow_risks": risks, "champion_risks": champ_risks,
                "risk_delta_30s": (risks.get("30s_ahead", 0)
                                   - champ_risks.get("30s_ahead", 0)),
                "shadow_alert": shadow_alert, "champion_alert": champ_alert,
                "alert_agree": agree,
                "shadow_latency_ms": round(latency_ms, 2),
            }
            self.counters["scored"] += 1
            if agree is True:
                self.counters["alert_agree"] += 1
            elif agree is False:
                self.counters["alert_disagree"] += 1
            self.recent.append(record)
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
            except Exception:
                pass
        except Exception:
            self.counters["errors"] += 1
        return None


class _ChampionAdapter:
    def __init__(self, engine):
        self.engine = engine
        self.thresholds = engine.thresholds

    def risks(self, sequence, host_features=None):
        return self.engine.predict(sequence, host_features)["forecast_horizons"]


class _GenericServingEngine:
    """Serving wrapper for promoted aggregate GRU/LSTM entries."""
    def __init__(self, entry, root=ROOT):
        self.entry = entry
        self.version = entry["version"]
        self.device = "cpu"
        self._scorer = _AggregateScorer(entry, root)
        self.thresholds = self._scorer.thresholds

    def predict(self, sequence, host_features=None):
        risks = self._scorer.risks(sequence, host_features)
        thr = self.thresholds.get(1, 0.5)
        risk = risks["30s_ahead"]
        alert = ("CRITICAL" if risk >= max(.85, thr) else
                 "ELEVATED" if risk >= max(.5, thr) else
                 "WATCH" if risk >= thr else "NORMAL")
        return {
            "model": {"name": self.entry["kind"].upper(),
                      "version": self.version, "members": 1,
                      "degraded": False, "degraded_reason": None},
            "forecast_horizons": risks,
            "thresholds_by_horizon": {
                f"{h}s_ahead": float(self.thresholds.get(h // 30, thr))
                for h in (30, 60, 120, 300)},
            "predicted_intensity": None, "intensity_by_horizon": {},
            "early_warning": {"status": alert, "threshold": thr,
                              "validation_fpr_target": 0.05},
            "mitre_attack": {"tactic": "Unassigned", "technique_id": "N/A",
                             "status": "abstained",
                             "description": "MITRE assignment abstained "
                                            "(ADR-0014)."},
            "top_attributions": [], "attributions_by_horizon": [],
            "current_state_summary": {},
        }


class _ProbGRUAdapter:
    """Explicit-selection adapter for the probabilistic-GRU challenger.

    Never the default: only constructed when a caller names the
    challenger (CLI --model, shadow config). Promotion remains
    gated on sealed evidence that does not exist yet.
    """

    def __init__(self, entry, root=ROOT, trajectories=32, seed=0):
        import numpy as np
        from src.pipeline.probabilistic_gru import (
            ProbabilisticGRUEnsemble)
        self.entry = entry
        self.version = entry["version"]
        self.identity = entry["id"]
        self.trajectories = trajectories
        self.seed = seed
        self._np = np
        self.ensemble = ProbabilisticGRUEnsemble.load(
            root / "models/probabilistic_gru")
        self.thresholds = {}

    def _history_masks(self, sequence, host_features):
        np = self._np
        agg = np.asarray(sequence, dtype=np.float32)
        if agg.shape != (10, 24):
            raise ValueError(f"expected (10,24) aggregate, got {agg.shape}")
        history = np.zeros((10, 48), np.float32)
        history[:, :24] = agg
        if host_features is None:
            masks = np.zeros(10, np.float32)
        else:
            host = np.asarray(host_features, dtype=np.float32)
            if host.shape != (10, 24):
                raise ValueError(
                    f"expected (10,24) host, got {host.shape}")
            history[:, 24:] = host
            masks = np.ones(10, np.float32)
        return history, masks

    def risks(self, sequence, host_features=None):
        history, masks = self._history_masks(sequence, host_features)
        result = self.ensemble.rollout(
            history, masks, trajectories=self.trajectories,
            seed=self.seed)
        return {f"{h}s_ahead": float(result.risk_mean[i])
                for i, h in enumerate((30, 60, 120, 300))}

    def predict(self, sequence, host_features=None):
        history, masks = self._history_masks(sequence, host_features)
        result = self.ensemble.rollout(
            history, masks, trajectories=self.trajectories,
            seed=self.seed)
        horizons = (30, 60, 120, 300)
        return {
            "model": {"name": self.identity, "version": self.version,
                      "members": len(self.ensemble.members),
                      "degraded": bool(result.degraded),
                      "degraded_reason": result.degraded_reason or None,
                      "candidate_only": True,
                      "schema_sha256": result.schema_sha256},
            "forecast_horizons": {
                f"{h}s_ahead": float(result.risk_mean[i])
                for i, h in enumerate(horizons)},
            "risk_quantiles": {
                f"{h}s": {"q10": float(result.risk_q10[i]),
                          "q90": float(result.risk_q90[i])}
                for i, h in enumerate(horizons)},
            "onset_risk_by_horizon": {
                f"{h}s": float(result.onset_risk_mean[i])
                for i, h in enumerate(horizons)},
            "intensity_by_horizon": {
                f"{h}s": float(result.intensity_mean[i])
                for i, h in enumerate(horizons)},
            "abstain_by_horizon": {
                f"{h}s": bool(result.abstain[i])
                for i, h in enumerate(horizons)},
            "abstain_reason": result.abstain_reason,
            "clipping_rate": result.clipping_rate,
            "caveats": "Candidate challenger, explicit selection "
                       "only; sustained-risk forecasting, no "
                       "early-warning claim; no sealed evidence.",
        }


def make_serving_engine(entry, root=ROOT):
    """Instantiate serving engine for a registry entry (integrity first
    is caller's job via ModelRegistry.verify)."""
    if entry["kind"] == "sentinelnet_ensemble":
        from src.pipeline.champion import ChampionEngine
        return ChampionEngine()
    if entry["kind"] == "probabilistic_gru_transition":
        return _ProbGRUAdapter(entry, root)
    if entry["kind"] == "lstm" and entry["id"] == "lstm10-rollback":
        from src.pipeline.m2_inference import ForecastEngine
        engine = ForecastEngine()
        engine.version = entry["version"]
        return engine
    if entry["kind"] in ("gru", "lstm"):
        return _GenericServingEngine(entry, root)
    raise RegistryError(f"kind {entry['kind']} is not servable")
