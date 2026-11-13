# SentinelGraph — Integrated M1 + M2 Repository

**Integration date:** 2026-11-13

## Source of truth and merge decisions

This repository combines the M1-completed archive with the M2 implementation archive.

| Area | Integration decision |
|---|---|
| M1 `config/pipeline.yaml` | Preserved as canonical config |
| M1 `src/pipeline/data_pipeline.py` | Preserved as canonical raw-to-sequence pipeline |
| M1 `src/pipeline/cli.py` and `benchmark.py` | Preserved |
| M1 `tests/test_data_pipeline.py` | Preserved |
| M1 README and completion report | Preserved; M2 instructions appended |
| M1 `requirements.txt` | Preserved because it has valid versioned requirements; M2 requirements file had a malformed concatenated `pyyaml` / `joblib` entry |
| M2 training package | Added |
| M2 inference engine | Added as `src/pipeline/m2_inference.py` |
| API server | Replaced with M2 version so it loads `ForecastEngine` |
| Frontend App | Replaced with M2 version to disable synthetic traffic and accept prepared state CSV |
| Frontend package manifest and TypeScript config | Added |
| M2 unit tests and completion record | Added |

## Data contract between M1 and M2

M1 writes per-day sequence archives at `data/sequences_unified/<source-day-stem>.npz`. Each archive contains `X`, `y_attack_h1`, `y_attack_h2`, `y_attack_h4`, `y_attack_h10`, `y_intensity_h1`, `y_intensity_h2`, `y_intensity_h4`, and `y_intensity_h10`.

The M2 trainer reads the same eight daily file names and concatenates files based on the same four/two/two chronological assignment. The trainer therefore consumes M1 outputs directly; no second sequence builder is required.

## Required local execution

```bash
python -m pip install -r requirements.txt
python -m src.pipeline.cli inventory
python -m src.pipeline.cli build
python -m src.pipeline.cli audit
python -m src.pipeline.cli benchmark
python -m src.training.multi_horizon --epochs 20
npm --prefix frontend install
npm --prefix frontend run build
python src/api/server.py 8080
```

The API starts only after `models/multi_horizon/model.pt` exists. Dashboard live inference accepts a prepared 10×24 CSV, not a raw flow CSV. Keep the CIC-IDS2018 raw files local; they are deliberately not included in this source archive.

## Validation caveat

M1 and M2 unit tests can run without the large raw dataset. A real M2 training run and generated metrics cannot be certified from this merged source archive alone. The eight original CIC-IDS2018 CSV files are local inputs and must be present at `data/raw/CIC-IDS2018/` when executing the pipeline. The M2 completion report documents that the prior smoke test used random weights and was not an accuracy evaluation.
