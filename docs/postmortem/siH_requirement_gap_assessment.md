# SIH PS 26153 requirement gap assessment — SentinelGraph postmortem

Scope note: the full problem-statement text is not in the repository
(UNKNOWN beyond recorded fragments in `docs/` and ADRs). This assessment maps
the recorded elements: world model P(S_t+1|S_t), K-step rollout, infiltration
probability timeline, MITRE stage prediction, explainability, flow + packet
features, logistic-regression benchmark, offline PCAP/CSV demo, and the five
submission deliverables. Confidence grades: CONFIRMED / STRONGLY SUPPORTED /
PLAUSIBLE / UNKNOWN. Supporting detail: `system_dataflow_reconstruction.md`,
`packet_failure_analysis.md`, `dynamics_risk_gap_analysis.md`,
`label_target_audit.md`, `dataset_and_generalisation_analysis.md`.

| Requirement | Exists | Works | Evaluated | Failed | Unknown | Completion evidence would be |
|---|---|---|---|---|---|---|
| Flow-level features | Yes, 24/state | Yes, serving | Yes | — | 61/80 flow columns never read; value unknown | Schema audit showing discarded columns carry no conditional signal, or their inclusion with increment proof |
| Packet-level features | Extracted, 24 pooled + 5s subwindows + event seq | Pipeline yes, model input no | Yes, ablations A–F | Incremental value FAIL all tested representations (CONFIRMED bound) | Direction/host/flow-conditioned packet value at full coverage; lateral/C2/recon families unrepresented | Full-coverage conditioned representation beating flow+host by predeclared ΔPR-AUC with day CI, shuffle control |
| Packet + flow integration in final model | No (packet excluded ADR-0080; host24 is packet-derived and is in) | Host integration yes | Yes | Second pooled packet summary subtracts value | Whether conditioned packet stream integrates usefully | As above, in serving contract with coverage/degraded semantics |
| World-model transition dynamics | RSSM v1–6, probGRU, ridge-anchored residual | Residual yes (transition subset) | Dev + fresh CIDDS-001 | probGRU vs ridge; quiet/overall MAE vs persistence | Whether dynamics capture attack-relevant transitions (label-change slice unreported for residual) | Dynamics gain on attack-transition slice, not only large-change subset, day CI |
| K-step recursive rollout | probGRU + residual, 1/2/4/10 steps, feedback test | Yes mechanically | Free-running, error growth bounded | Risk value from rollout | Long-horizon (>300s) stability | Rollout risk/trajectory beating history-only readout on fresh data |
| Infiltration / future-risk timeline | SentinelNet horizon heads; generated-state readouts research | Sustained-risk yes | Exposed test + dev + fresh | Generated-state improvement FAIL; onset at prevalence | Precursor existence in better-powered data | Fresh-data ΔPR-AUC ≥ +0.02 vs matched LR, day CI excluding 0 |
| Attack onset / early warning | Onset heads, event protocol | No | Placebo, chance tests, fresh | 0/5, AUC 0.382, onset PR-AUC ≈ prevalence (CONFIRMED for tested surfaces) | Precursors in per-host/conditioned telemetry, more episodes | Event recall before onset with lead-time distribution, false alarms/benign-hour, ≥2 families, placebo-clean |
| MITRE stage prediction | Candidate mapping + abstention; ordinal proxy | Abstention yes, prediction no | Monotonicity 4.16% violations; CORAL 0.181 vs persistence 0.894 | Stage accuracy FAIL (CONFIRMED) | Everything: no stage ground truth exists in any dataset used | Stage-annotated data; macro-F1 beating persistence/majority with abstention rate reported |
| Explainability | Gradient×input, rollout-change attribution | Yes, labelled not SHAP | Perturbation checks partial | Sign/timing/host identity destroyed in serving attribution | Faithfulness under generated-state readout | Attribution tied to horizon + host/flow identity, ablation-validated |
| LR benchmark | Matched 490-feature LR | Yes | Dev + fresh elastic variant | — (it is the bar others fail) | — | Already complete; keep protocols unmixed |
| Offline PCAP/CSV demo | Console + CLI, real outputs | Yes | Smoke + freeze verification | — | Clean-machine install by third party | Independent reproduction log |
| Independent generalisation | CIC-IDS2017, CIC-DDoS2019, CIDDS-001 | Dynamics form yes; risk/operating point no | Yes | Zero-shot operating point, calibration transfer (CONFIRMED bounds) | Full serving contract (weights+schema) transfer | Frozen weights+schema on untouched environment, operating point intact |
| Operational applicability | Live provisional emission, sensor health, abstention, CIDR fail-safe | Engineering yes | Latency p95 ~0.27s measured in VM | No real capture deployment | Real sensor drop/freshness behaviour, enterprise traffic | Shadow deployment on real capture with sensor-health logs |
| Submission deliverables | README, 2-page architecture, 5 slides, 72.7s video, index; tag `sih-submission-freeze` | Yes | Checklist PASS | Narrated video (silent captioned, stated) | — | Complete as frozen |

## Reading of the table

Three requirements are genuinely complete: flow pipeline, LR benchmark,
offline demo/deliverables. Two are complete as engineering but not as
science: rollout mechanics and live ingestion. Four are proven bounds, not
open engineering tickets: packet increment (tested representations),
generated-state risk improvement, early warning (tested surfaces), stage
accuracy. Two cannot even be tested with current data: conditioned packet
value for lateral/C2/recon behaviour, and stage prediction proper. That
split, not a single missing model, is the remaining gap.
