# SentinelGraph — Milestone 2 Completion Record

**Milestone:** Operational Temporal Forecasting MVP implementation  
**Audit date:** 2026-11-13

## Implemented

1. Four independent horizon-specific risk heads (30/60/120/300 seconds).
2. Four independent horizon-specific intensity heads.
3. Train-only feature normalization and validation-loss checkpoint selection.
4. Validation-only threshold selection under a 5% FPR constraint.
5. Per-horizon test metrics: precision, recall, F1, FPR, ROC-AUC, PR-AUC, confusion counts and intensity MAE.
6. Model checkpoint with feature statistics and thresholds.
7. New inference engine and API integration.
8. Gradient-times-input attribution per horizon.
9. Removed synthetic fake-traffic live inference from the frontend; added prepared-state CSV upload.
10. Added frontend package manifest and TS config.
11. Added M2 focused tests and execution documentation.

## Verification performed in this runtime

| Check | Result |
|---|---|
| Python compileall | Passed |
| M2 unit tests | 4 passed |
| Four-horizon checkpoint/inference smoke test | Passed with a temporary randomly initialized test checkpoint |
| Real training on CIC-IDS2018 sequence splits | Not run: dataset files are on the user's machine, not in this runtime |
| Test metrics | Not generated; must come from real training run |
| Frontend npm install/build | Not completed; dependency installation timed out in this runtime |
| Full legacy test suite | Not passed: legacy tests require old `unified_scaler.joblib`, trained checkpoints, and a built frontend; these are not included in the supplied repository archive |

## Important boundaries

- The model outputs independent horizon forecasts; no artificial decay projection is used.
- It does not yet predict future feature vectors/state transitions. That remains M4.
- Threshold tuning uses validation only. A 5% validation FPR constraint is not a deployment guarantee.
- Attribution uses gradient-times-input, not SHAP.
- ATT&CK tactic is returned as Unassigned rather than inferred from feature heuristics.
- Dashboard CSV input is a prepared 10x24 temporal-state CSV, not a raw CIC-IDS2018 CSV.

## Required local execution before M2 can be marked fully validated

1. Confirm all eight unified sequence NPZ files exist under `data/sequences_unified/`.
2. Run `python -m src.training.multi_horizon --epochs 20`.
3. Inspect `reports/m2_multi_horizon_metrics.json`, including per-horizon FPR and class metrics.
4. Run `npm --prefix frontend install` and `npm --prefix frontend run build`.
5. Start the API, upload a prepared 10x24 state CSV and verify the displayed forecast matches the API response.
6. Run the full test suite after M1 and M2 artifacts exist; classify remaining legacy failures before changing code.

**Exit decision:** M2 implementation is complete and unit-tested. Dataset-trained model, frontend build, and end-to-end live validation remain pending local execution. No real performance or operational-success claim is made yet.


## Dashboard upload usability correction (2026-11-13)

The first live-upload UI did not clearly confirm a successful upload, explain the forecast values, or make two sequential uploads easy to compare. The live view could also imply unsupported information: it displayed the scenario topology, a duplicate LSTM value labelled as XGBoost, fixed temporal contribution percentages and an operational alert-rate claim. These displays were corrected.

- Successful CSV inference now displays the uploaded filename, completion time, model device, four horizon predictions and their per-horizon validation thresholds, next-state intensity, and latest-state traffic summary.
- The last two successful uploads are shown side by side, so benign/attack examples can be compared visibly.
- CSV headers are checked against the canonical 24-feature order; malformed row counts, column counts and non-finite values produce specific errors. Headerless 10x24 numeric CSVs remain accepted.
- Live mode no longer shows the illustrative service-port topology, hard-coded XGBoost duplicate, or fabricated temporal-attribution percentages. The topology remains scenario-only.
- The four risk gauges now show each horizon's actual validation-selected threshold. Intensity is explicitly explained as a predicted malicious-flow fraction rather than an attack probability.
- The live UI describes the result as a forecast from a static uploaded history, not as a continuously running stream.

The inference response now returns `thresholds_by_horizon`. Python tests verify that the response contains the four actual checkpoint thresholds and that inference feature ordering matches the canonical M1 YAML configuration.

### Rebuild after applying this update

Stop the running API with Ctrl+C, then run:

```powershell
npm --prefix frontend run build
python src/api/server.py 8080
```

Hard-refresh `http://localhost:8080/app/` with Ctrl+Shift+R. Choose **Live Backend**, upload `dashboard_benign.csv`, then `dashboard_attack.csv`. Each successful run must display an explicit success panel. After the second upload, the side-by-side comparison must contain both filenames.

The source changes were made and Python tests were run in the packaging environment. The frontend production build could not be re-run here because npm dependency installation timed out; run the build on the same Windows environment where npm install already succeeded.
