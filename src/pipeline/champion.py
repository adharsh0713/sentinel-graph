"""Champion serving: SentinelNet 5-seed ensemble (ADR-0031).

Full request: aggregate (10,24) + host features (10,24).
Aggregate-only request: host block train-mean imputed, coverage mask 0,
response labelled degraded. Rollback: SENTINEL_MODEL=lstm (server).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES
from src.pipeline.m2_inference import FEATURES, ForecastEngine
from src.pipeline.sentinelnet import HORIZONS, SentinelNet

ROOT = Path(__file__).resolve().parents[2]
CHAMPION_DIR = ROOT / "models/champion"


class ChampionEngine:
    def __init__(self, champion_dir=None, device=None):
        self.dir = Path(champion_dir) if champion_dir else CHAMPION_DIR
        manifest_path = self.dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Champion manifest not found: {manifest_path}. "
                "Run python scripts/train_champion.py first.")
        self.manifest = json.loads(manifest_path.read_text())
        self.version = self.manifest["version"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mean = np.asarray(self.manifest["feature_mean"], np.float32)
        self.std = np.asarray(self.manifest["feature_std"], np.float32)
        self.host_mean = np.asarray(
            self.manifest["host_imputation_mean"], np.float32)
        self.thresholds = {int(k) // 30: float(v) for k, v in
                           self.manifest["thresholds_by_horizon_seconds"].items()}
        self.members = []
        for member in self.manifest["members"]:
            ckpt = torch.load(self.dir / member["file"],
                              map_location=self.device, weights_only=True)
            model = SentinelNet(49, 24).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.members.append(model)
        # Family/MITRE evidence path unchanged (ADR-0014 abstention).
        self._family = ForecastEngine(device=self.device)

    def _build_input(self, sequence, host_features):
        x = np.asarray(sequence, dtype=np.float32)
        if x.shape != (10, 24):
            raise ValueError(f"Expected sequence (10,24), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("Sequence contains NaN or infinite values")
        if host_features is None:
            host = np.tile(self.host_mean, (10, 1)).astype(np.float32)
            mask = np.zeros((10, 1), np.float32)
            degraded = True
        else:
            host = np.asarray(host_features, dtype=np.float32)
            if host.shape != (10, 24):
                raise ValueError(
                    f"Expected host_features (10,24), got {host.shape}")
            if not np.isfinite(host).all():
                raise ValueError("host_features contains NaN or infinite values")
            mask = np.ones((10, 1), np.float32)
            degraded = False
        return x, np.concatenate([x, host, mask], axis=1), degraded

    def predict(self, sequence, host_features=None):
        x, full, degraded = self._build_input(sequence, host_features)
        z = torch.tensor(np.nan_to_num((full - self.mean) / self.std)[None],
                         dtype=torch.float32, device=self.device,
                         requires_grad=True)
        t0 = time.perf_counter()
        probs_list, intens_list, grads, signed_grads = [], [], [], []
        for model in self.members:
            logits, intensity = model(z)
            probs_list.append(torch.sigmoid(logits)[0].detach().cpu().numpy())
            intens_list.append(intensity[0].detach().cpu().numpy())
            member_grads, member_signed = [], []
            for i in range(len(HORIZONS)):
                model.zero_grad(set_to_none=True)
                grad = torch.autograd.grad(
                    logits[0, i], z, retain_graph=True)[0]
                member_grads.append(
                    (grad * z).detach().abs().mean(dim=1)[0].cpu().numpy())
                member_signed.append(
                    (grad * z).detach().mean(dim=1)[0].cpu().numpy())
            grads.append(member_grads)
            signed_grads.append(member_signed)
        latency_ms = (time.perf_counter() - t0) * 1000
        probs = np.mean(probs_list, axis=0)
        intens = np.mean(intens_list, axis=0)
        contrib = np.mean(grads, axis=0)  # (horizons, 49)
        names = list(FEATURES) + [f"host_{n}" for n in HOST_FEATURES] \
            + ["host_coverage_mask"]
        attrs = []
        for i, h in enumerate(HORIZONS):
            ids = np.argsort(contrib[i])[::-1][:5]
            attrs.append({"horizon_seconds": h * 30, "features": [
                {"feature": names[j], "attribution": float(contrib[i][j]),
                 "delta": float(contrib[i][j]),
                 "current_value": float(full[-1, j])} for j in ids]})
        # Rollout-change attribution: signed gradient-times-input at the
        # 300 s horizon minus the 30 s horizon. Shows which features drive
        # the forecast change across the rollout, not just its level.
        # Gradient-times-input, not SHAP.
        signed = np.mean(signed_grads, axis=0)  # (horizons, 49)
        change = signed[-1] - signed[0]
        change_ids = np.argsort(np.abs(change))[::-1][:5]
        rollout_change = {
            "method": "signed gradient-times-input, 300s minus 30s (not SHAP)",
            "risk_change_30s_to_300s": float(probs[-1] - probs[0]),
            "features": [
                {"feature": names[j], "attribution_change": float(change[j]),
                 "attribution_30s": float(signed[0][j]),
                 "attribution_300s": float(signed[-1][j])}
                for j in change_ids],
        }
        threshold = self.thresholds[1]
        risk = float(probs[0])
        alert = ("CRITICAL" if risk >= max(.85, threshold) else
                 "ELEVATED" if risk >= max(.5, threshold) else
                 "WATCH" if risk >= threshold else "NORMAL")
        mitre = self._family._mitre_evidence(x, attrs[0]["features"])
        return {
            "model": {"name": "SentinelNet", "version": self.version,
                      "members": len(self.members),
                      "degraded": degraded,
                      "degraded_reason": (
                          "host stream missing: train-mean imputed, "
                          "coverage mask 0" if degraded else None),
                      "latency_ms": round(latency_ms, 2)},
            "forecast_horizons": {f"{h*30}s_ahead": float(probs[i])
                                  for i, h in enumerate(HORIZONS)},
            "thresholds_by_horizon": {f"{h*30}s_ahead": float(self.thresholds[h])
                                      for h in HORIZONS},
            "predicted_intensity": float(intens[0]),
            "intensity_by_horizon": {f"{h*30}s_ahead": float(intens[i])
                                     for i, h in enumerate(HORIZONS)},
            "early_warning": {"status": alert, "threshold": threshold,
                              "validation_fpr_target": 0.05},
            "mitre_attack": mitre,
            "top_attributions": attrs[0]["features"],
            "attributions_by_horizon": attrs,
            "rollout_change_attribution": rollout_change,
            "current_state_summary": {
                "total_packets": float(x[-1, 1]),
                "total_bytes": float(x[-1, 4]),
                "packet_rate": float(x[-1, 14])},
        }
