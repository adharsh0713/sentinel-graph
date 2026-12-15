# SentinelGraph Console — Frontend Spec v2 (for owner approval)

Design language: SOC console, light + dark modes, earth palette (owner,
2026-12-15). Manrope UI, mono numerals. Dark: deep forest-soil #141712,
panels #1B1F18, borders #2B2F24, text #ECE7DA, muted moss #A8B394, risk
ochre #D9A441, critical terracotta #E07856, healthy sage #9DBB7A. Light:
warm paper #F6F1E5, panels #FBF8F0, sand borders #E4DAC4, text #2E2A20,
muted #6D7A52, risk clay-ochre #B97E1E, critical #B5502E, healthy moss
#5D7D3A. Same colour semantics in both modes; risk is never neon. Mode
follows system by default, manual toggle, persisted. No gradients, no 3D,
no decorative topology. Density: compact, 13px base, 8px spacing grid.

## Global chrome
- Top bar: product mark, source switcher (Live / Recorded / Test) with
  source health dot, champion model + version, challenger shadow indicator,
  alert count, operator menu.
- Left nav: Forecast, Hosts, Incidents, Evaluation, Models, Sources.
- Every number shows provenance on hover: model, threshold, window, source.

## Forecast (home)
- Risk now per horizon (30/60/120/300s) vs threshold, intensity, alert state.
- Risk timeline with threshold line, onset markers (test/recorded), lead-time
  annotation when an alert precedes confirmed onset.
- Explanation panel: top drivers with direction/magnitude, change vs previous
  window, calibrated confidence, data-quality flags.
- MITRE panel: technique, confidence, evidence list; abstention state shown
  honestly when evidence is weak.
- Current-state inspector: 24 features, sparkline per feature, empty-window
  and parity warnings.

## Hosts (gated on GNN value, ADR-0011)
- IP/host node graph, edge formation over time, per-host risk, progression
  replay scrubber. Research label until GNN earns production role.

## Incidents
- Alert timeline, lead time, analyst verdict (true/false/unknown), verdicts
  feed FPR accounting. Export for SIEM/webhook status.

## Evaluation
- Benchmark table: every model under locked protocol — F1/PR-AUC/ROC-AUC/FPR
  per horizon, persistence baseline, onset subset, per-day breakdown, holdout.
- Test-data scoring: upload labelled capture, get scored forecasts.

## Models
- Champion card (version, training manifest, metrics, promoted when/why),
  challengers in shadow with live comparison, promotion/rollback actions
  (admin only, audit-logged).

## Sources
- Live capture/flow, recorded files, test datasets; ingestion health,
  feature-parity status, state-builder lag, dropped/empty windows.

## States every view must handle
Loading, no source connected, source stale, parity failure, model abstaining,
empty windows, permission-denied. No screen ever shows invented data;
research-stage capability is labelled research.
