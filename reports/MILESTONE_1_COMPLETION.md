# SentinelGraph — Milestone 1 Completion Record

**Milestone:** Research Foundation & Reproducible Flow Pipeline  
**Audit date:** 2026-11-13  
**Source archive:** `sentinel-graph-copy-main.zip`

## Outcome

The canonical flow-level pipeline, configuration, baseline runner, CLI and focused regression tests are implemented. The focused test suite passes. A full CIC-IDS2018 rebuild and baseline reproduction could not be run because none of the eight configured raw dataset files were present in the supplied archive or working directory. The Python environment used for this audit also did not have PyArrow installed, and package installation was unavailable. PyArrow is declared in `requirements.txt`; install the project dependencies before running the full pipeline.

Therefore, M1 is **implementation-complete and unit-tested, but dataset-execution pending**. Do not describe the dataset rebuild or new benchmark as reproduced until it has been run with the original CIC-IDS2018 files.

## Implemented components

- `config/pipeline.yaml`: one authoritative configuration for eight source days, 24 features, 30-second states, 10-state history, four horizons and day-level splits.
- `src/pipeline/data_pipeline.py`: column normalization, cleaning, feature engineering, regular state aggregation, sequence/target construction, atomic Parquet/NPZ output, split creation, audit reports and a configuration-hashed manifest.
- `src/pipeline/cli.py`: `inventory`, `build`, `audit` and `benchmark` commands.
- `src/pipeline/benchmark.py`: majority, persistence, Logistic Regression, Random Forest and optional XGBoost baselines; train-only median imputation and train-only scaling for Logistic Regression; validation/test metrics including precision, recall, F1, PR-AUC, ROC-AUC and false-positive rate.
- `tests/test_data_pipeline.py`: regression tests for configuration, split integrity, cleaning, empty windows, future-only targets and benchmark metrics.
- `README.md`: authoritative two-semester plan, status matrix, reproducibility rules and CLI instructions.

## Defect found and corrected

The state aggregator previously identified empty windows only when `flow_count` was null. Pandas resampling can emit an empty interval with `flow_count == 0`, so those windows could be incorrectly marked as populated. The implementation now treats both null and zero flow counts as empty. A regression test covers a real 30-second gap.

Configuration validation now also rejects missing or unexpected day assignments, in addition to train/validation/test overlap.

## Verification performed

| Check | Result |
|---|---|
| Python compilation (`compileall`) | Passed |
| Focused M1 unit tests | 7 passed |
| CIC-IDS2018 inventory | Blocked: 0 of 8 source files present |
| Full canonical Parquet build | Not run: raw data absent; PyArrow unavailable in audit runtime |
| Baseline benchmark on actual dataset | Not run: generated split files absent |
| Existing inference/frontend regression tests | Still blocked by missing trained model artifacts and missing frontend build; these are M2 integration dependencies |

## Commands on a machine with the dataset

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the eight configured `TrafficForML_CICFlowMeter.csv` files in `data/raw/CIC-IDS2018/`, then run:

```bash
python -m src.pipeline.cli inventory
python -m src.pipeline.cli build
python -m src.pipeline.cli audit
python -m src.pipeline.cli benchmark
```

Run focused tests:

```bash
python -m unittest discover -s tests -p "test_data_pipeline.py" -v
```

Expected generated evidence includes:

- `reports/milestone_1_cleaning_audit.csv`
- `reports/milestone_1_day_summary.csv`
- `reports/milestone_1_data_audit.md`
- `reports/milestone_1_baseline_metrics.csv`
- `reports/milestone_1_baseline_results.md`
- `artifacts/pipeline_manifest.json`
- `models/m1_baselines/`

## Methodological qualifications

1. Day-held-out splitting avoids placing windows from the same source day into multiple splits. It does not, by itself, establish generalization to every unseen attack family.
2. Empty 30-second intervals within a file's first-to-last observed timestamp are treated as zero-traffic states. CIC-IDS2018 CSVs alone do not prove continuous capture availability.
3. The current labels represent attack presence/intensity in a future state, not ground-truth causal attack progression.
4. The benchmark's fixed 0.50 threshold is predeclared; test data is not used for threshold selection.
5. The benchmark runner's Logistic Regression receives median-imputed and standardized inputs. Tree models receive median-imputed inputs without scaling. All preprocessing is fitted on training data only.
6. Historical experiment reports remain historical until the canonical pipeline and benchmark have been executed successfully and compared against them.

## M1 exit decision

**Code-level exit criteria: passed. Dataset-level reproducibility criterion: pending the original CIC-IDS2018 files and a dependency-complete runtime.** M2 may proceed on the basis of the canonical contracts, but final semester validation must include a successful clean rebuild and baseline run.
