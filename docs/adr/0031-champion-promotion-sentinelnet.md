# ADR-0031: Champion promotion — SentinelNet ensemble

Date: 2026-12-16
Status: Accepted (owner approved Phase 1 product build)

## Decision
Promote SentinelNet −onset-weight 5-seed ensemble
(`sentinelnet-ens5-v1`, ADR-0026) to production champion, replacing
LSTM-10. Retrained via `scripts/train_champion.py`, reproducing ADR-0026
exactly: test F1 0.707, ROC 0.832, PR 0.833, val ROC 0.597, quiet-day
h1 0.213, ECE 0.143, 16 alert episodes (4 false), onsets 0/5.
Thresholds 0.388/0.403/0.433/0.452 (validation FPR≤5% on ensemble).

## Evidence
Best operating point in the completed decision matrix (ADR-0021/0022/
0024–0026): GRU+host ens 0.687/quiet 0.221/40 episodes, GRU aggregate
0.669/quiet 0.000, LSTM-30 ens 0.661, TCN-10 0.660, GNN subset gate not
passed. SentinelNet is the only candidate combining best F1, quiet
signal, and controlled episodes.

## Serving contract
- Artifact: `models/champion/` members + `manifest.json` (hashes,
  feature contract, thresholds, metrics, caveats).
- Full request: aggregate (10×24) + host_features (10×24).
- Aggregate-only request: host block train-mean imputed, coverage
  mask 0, response `model.degraded=true` with reason. Backward
  compatible; degraded is labelled, never silent.
- Response adds `model` {name, version, members, degraded, latency_ms};
  attributions gradient×input averaged over members; MITRE
  candidate+abstention unchanged (ADR-0014). Auth/rate-limit/audit kept.
- Latency CPU: ~200 ms median per forecast (5 members × 4-horizon
  attributions dominate).
- Rollback: `SENTINEL_MODEL=lstm` serves retained
  `models/multi_horizon/model.pt`; tested both modes.

## Caveats (unchanged by promotion)
Onsets 0/5 — sustained-risk forecasting, not early warning. Quiet
signal partial, host-subset coverage. Cross-dataset operating point
does not transfer (ADR-0029); calibration per-regime (ADR-0028).
Full-coverage streaming (ADR-0030) may produce a challenger; it enters
through the same gate, not by replacement.

## Consequences
Phase 2 (live ingestion parity) must produce both aggregate and host
streams to avoid degraded mode. Champion changes require a new ADR,
manifest version bump, and rollback test.
