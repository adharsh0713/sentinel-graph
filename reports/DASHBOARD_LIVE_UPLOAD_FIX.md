# SentinelGraph live CSV dashboard correction

## Why the first upload appeared to do nothing

The first live upload path sent the CSV to the API, but it did not show a clear successful-upload panel, preserve a visible filename, or compare sequential uploads. The live display also included a service-port topology that was not derived from the current 24-feature state, a duplicate LSTM score labelled as XGBoost, a fixed temporal attribution graphic and static alert-rate text. Those elements could obscure the actual forecast or imply capabilities not present in the model.

## What changed

- A successful response now shows an explicit green `INFERENCE COMPLETED — REAL MODEL OUTPUT` panel.
- It displays the input filename, completion time, inference device, the four risk values and their actual checkpoint thresholds.
- It displays the 30-second predicted intensity and traffic summary from the most recent input state.
- The two most recent successful CSV uploads are retained in the page and shown in a comparison table.
- CSV parsing validates row count, column count, numeric values and, when present, exact canonical feature-header order.
- The inference API returns `thresholds_by_horizon` for the display to use.
- Scenario topology is shown only in Scenario Mode. Live Mode shows the uploaded state-window dimensions and actual state summary instead.
- The duplicate XGBoost label and hard-coded temporal percentages were removed from Live Mode.
- Per-horizon gauges display their own validation-calibrated thresholds.

## Apply the correction on Windows

1. Stop the running API with `Ctrl+C`.
2. Extract the updated source archive over the current project, choosing to replace existing source files. Keep the existing `data/` and `models/` directories: they contain the large dataset outputs and trained checkpoint and are not included in the source ZIP.
3. From the project root, run:

```powershell
npm --prefix frontend run build
python -m unittest discover -s tests -p "test_m2_engine.py" -v
python src/api/server.py 8080
```

4. Hard-refresh `http://localhost:8080/app/` with `Ctrl+Shift+R`.
5. Select **Live Backend** and upload `dashboard_benign.csv`, then `dashboard_attack.csv`.
6. Each upload should produce an explicit completion panel. After the second upload, a side-by-side table should show both filenames and forecast outputs.

The CSV upload accepts prepared 10-row × 24-feature sequences only. It does not accept raw CIC-IDS2018 flow files. The current source validates the feature names in the optional header against `config/pipeline.yaml`.

## Verification note

Python compilation and focused M1/M2 unit tests passed in the patch environment. The frontend production build was not verified in this environment because installing npm dependencies timed out. Run the frontend build locally after applying the patch; the project already installed these dependencies successfully in the user's Windows environment before this correction.
