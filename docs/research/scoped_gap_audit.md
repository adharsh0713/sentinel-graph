# Scoped gap audit — Stage 0 (2026-12-26)

Base revision audited: `bb79642` (main). This is a read-only
reconciliation of settled evidence (ADRs, reports, code, manifests).
No experiment was rerun, nothing was trained or downloaded, and no
sealed data was accessed for this audit. Champion
`sentinelnet-ens5-v1` is untouched and keeps serving.

Scope of the proposed new work: one probabilistic-GRU challenger that
models `P(S_{t+1} | S_{t-L+1:t})` over the existing state schema and
reads risk off free-running generated states
(`docs/research/probabilistic_gru_design.md`), decided in ADR-0076 and
frozen, as an explicit protocol amendment, in ADR-0077 before any
sealed access.

## 1. Gap table

| Area | Existing implementation | Evidence available | New work required |
|---|---|---|---|
| Champion contract | SentinelNet dual-stream delta-GRU + attention, direct per-horizon heads; `src/pipeline/sentinelnet.py`, `src/pipeline/champion.py`, `models/champion/manifest.json` | ADR-0026/0031; final reporting ADR-0074/0075, `reports/final_test_run.json` | None to champion. Challenger must not reuse its direct-head claim; it is a dynamics model or it is nothing |
| State schema | 30 s states, 10-state history, 24 aggregate + 24 host + 1 coverage mask = 49; `config/pipeline.yaml`, `src/pipeline/m2_inference.py:FEATURES`, `src/pipeline/host_packet_features.py:FEATURES` | ADR-0003/0019/0023; manifest `feature_contract` | Freeze challenger on the same 49 (48 generated + mask carried, not generated). Packet 24 (`src/pipeline/packet_features.py`) excluded: ADR-0042 negative |
| Latent dynamics (RSSM v1–v6) | Six RSSM variants, `src/pipeline/world_model{,_v2,_v3,_v4,_v5,_v6}.py`, checkpoints `models/world_model_*/` | ADR-0039–0049, 0054–0057; `reports/world_model_*.json`, `reports/dynamics_controls.json`, `reports/lofo_detached_v6.json` | A non-latent, observation-space probabilistic transition is genuinely unbuilt; every RSSM either failed dynamics or paid for it in risk (Section 3) |
| Simple-baseline comparator | Persistence, damped persistence, train-mean, time-of-day, ridge AR controls; matched logistic regression | ADR-0054/0055, `reports/dynamics_controls.json`, `reports/logistic_regression_benchmark.json` | Reuse exactly these as the frozen comparator set; select "strongest simple baseline" on dev, never on sealed |
| Risk readout | Direct heads (champion); readout on rollout latent (RSSM v1–v3 joint, v4/v5 frozen, v6 detached) | ADR-0026, 0040–0049, 0057 | Readout trained on generated (free-running) states with stop-gradient into dynamics; joint training and frozen-latent readout both have recorded failure modes |
| Evaluation partitions | Chronological 5/2/3 day split; LOFO inside train; test days heavily reused, then "sealed" only within W0–W5, then spent in the final run | ADR-0002/0055/0056/0064–0075 | Honest relabelling (Section 5): train+val = dev, 28 Feb–2 Mar = exposed, sealed = not-yet-accessed data only. No untouched in-domain day exists |
| Uncertainty / calibration | Raw probabilities, ECE reported per regime; temperature/Platt/isotonic and adaptive transfer all failed adoption | ADR-0013/0028/0072/0073 | Predictive distributions per feature + Monte-Carlo trajectory spread are new; calibration claims still require local labels, intervals must be coverage-checked on dev |
| Onset / early warning | Onset subsets, chance test, precursor existence test with placebo | ADR-0055/0064/0065; onsets 0/5 champion, chance-consistent everywhere | No onset claim for the challenger. Onsets reported descriptively only; not a promotion gate |
| MITRE stage | Candidate + abstention; stage monotonicity diagnostic; progression forecast negative | ADR-0014/0062/0063/0066/0067 | No stage work in this challenger. Consistency-only framing stands |
| Offline inference | `scripts/sentinel_cli.py`: PCAP / CIC flow CSV / sequence CSV in, JSON/text timeline out, champion only | ADR-0063-era deliverables; `tests/test_sentinel_cli.py` (3 tests) | Challenger rollout needs its own offline path (sampled trajectories, intervals) behind the same CLI shape, labelled challenger, never default |
| Live ingestion + latency | `src/pipeline/live_ingestion.py` watermark builder, three adapters (packets/Zeek/CIC), parity-tested | ADR-0032, `reports/live_parity.json`, `tests/test_live_ingestion.py` (9 tests) | Verify defaults in code (Section 6): they are as documented, but emit lag is 185 s before any model runs; challenger adds sampling latency on top and must be budgeted |
| Sensor health / missing data | Coverage mask + degraded labelling, drop/eviction counters, ops degraded-rate alert | ADR-0031/0032/0035; `src/api/monitoring.py` | Real gaps (Section 7): sensor death is indistinguishable from zero traffic; no heartbeat, clock-skew, or capture-drop signal |
| Internal-network identity | Live path: configurable CIDRs, training-network default. Offline host-graph builder: hardcoded prefix | ADR-0032; `docs/operator-guide.md` host-scope section | Fix or fence the hardcoded offline builder before any new-network data is built with it (Section 6) |
| Registry / promotion | `models/registry.json` schema v1, hash integrity, shadow serving, gated promotion, rollback; `src/pipeline/registry.py` | ADR-0033, `tests/test_registry.py` (5 tests) | Gate checks aggregate-24 contract but not host-24, schema hash, or dynamics evidence; challenger entry needs those fields before it can be registered honestly |
| Tests / reusable infra | 153 tests in 29 files at `bb79642`; per-version world-model tests; dynamics-controls and final-run guards | `tests/test_world_model*.py`, `tests/test_dynamics_controls.py`, `tests/test_final_test_run.py` | Rollout-interface tests (shape, seed determinism, no NaN, mask handling, interval sanity) are new; the rest is reusable as-is |

## 2. Champion contract, reconciled

Source of truth: `models/champion/manifest.json` +
`models/registry.json` (champion id `sentinelnet-ens5-v1`, schema
version 1) + `src/pipeline/champion.py` serving code. Where docs and
manifest disagree, the manifest wins; no disagreement was found.

- **Schema**: per state, 24 aggregate features (packet/byte volume,
  packet size, direction ratios, byte/packet rates, SYN/ACK/RST rates,
  flow duration; exact names in manifest `feature_contract.aggregate`,
  defined in `src/pipeline/m2_inference.py:FEATURES` and
  `config/pipeline.yaml:features.names`) + 24 host features (active/new
  hosts and edges, fan-in/out, host packet share, per-host SYN/RST
  ratios, external peers, port entropy/rarity, small-packet and
  SYN-no-ACK fractions, burstiness, coverage;
  `src/pipeline/host_packet_features.py:FEATURES`) + 1 coverage mask
  (1 = host stream observed, 0 = train-mean imputed). Model input is
  `(batch, 10, 49)`; the host stream inside the network is 25 wide
  (24 host + mask), aggregate stream 24 (`SentinelNet(49, 24)`).
- **Sequence length / state width**: 10 consecutive 30 s states
  (5 minutes). Empty 30 s bins are zero-traffic states
  (`config/pipeline.yaml:empty_window_policy`); capture liveness in
  those bins is unverified, an explicit assumption.
- **Horizons / outputs**: steps 1/2/4/10 = 30/60/120/300 s. Per
  horizon: attack-presence probability (sigmoid of a direct head,
  averaged over members) and intensity in [0,1] (sigmoid head; label =
  `is_attack_mean` of the target state, attack = intensity > 0).
  There is no generated state and no rollout in the champion; the
  "rollout-change attribution" in `champion.py` is signed
  gradient×input at 300 s minus 30 s, not a simulated trajectory.
- **Architecture**: each stream delta-augmented
  (Δx_t = x_t − x_{t−1}, Δx_1 = 0), projected to d=48, own GRU
  (hidden 64), learned-query attention pooling over fused steps, MLP,
  separate risk/intensity heads per horizon
  (`src/pipeline/sentinelnet.py`). ~57,480 parameters/member.
  Loss: class-weighted BCE + 2·L1 intensity, no onset weight,
  20 epochs/member.
- **Checkpoint / ensemble**: five members, seeds 42/1/7/123/2024,
  `models/champion/member_seed{42,1,7,123,2024}.pt`, SHA-256 per
  member in the manifest and registry; integrity verified on load,
  shadow, promotion, rollback (`src/pipeline/registry.py:verify`).
  Normalisation is manifest `feature_mean`/`feature_std` (49-vectors),
  applied as `nan_to_num((x − mean)/std)` in serving.
- **Thresholds**: per horizon, validation FPR ≤ 5% on ensemble
  scores: 0.388 / 0.403 / 0.433 / 0.452. This is an alert-budget
  policy, not a validated operating point (ADR-0020: no threshold
  rule passed its predeclared criteria).
- **Degraded mode**: aggregate-only request (10×24) is accepted;
  host block train-mean imputed (`host_imputation_mean`), mask 0,
  response `model.degraded=true` with reason. Never silent.
- **Registry**: entries carry artifact paths + hashes, contract
  (sequence length, state seconds, aggregate/host feature counts,
  horizons, degraded mode), thresholds, metrics, caveats, provenance,
  status (champion|shadow|candidate|retired). Promotion gate
  (ADR-0033): integrity, servable kind, contract compatible
  (10×30 s, aggregate 24, horizons 30/60/120/300), metrics present,
  mean test F1 ≥ champion, quiet-day h1 F1 ≥ champion, onsets
  reported; never automatic. **Gap**: the gate does not check
  host-feature count, feature-name order/hash, or any dynamics
  evidence — a 49-schema challenger could pass the contract check
  while consuming a different host block. Rollback:
  `SENTINEL_MODEL=lstm` or one audited registry rollback to
  `lstm10-rollback`.
- **Settled performance** (exposed test, ADR-0075): mean F1 0.707,
  ROC 0.832, PR 0.833, ECE 0.143, realised FPR 0.011, quiet-day h1
  F1 0.213, 16 alert episodes (4 false), onsets 0/5, onset AUC 0.382.
  Host features in champion training are PCAP **subset** coverage
  (~23 of ~440 hosts/day, ADR-0017/0023); full-coverage retrains
  (ADR-0037) are challengers, not the champion. Latency ~200 ms
  median CPU per forecast (ADR-0031), attributions dominating.

What the champion actually consumes, plainly: flow-aggregate
summaries and host-behaviour summaries of the last 5 minutes. No
labels, ports-as-identities, IPs, packet payloads, or packet-level
block. The packet 24 (`ttl_*`, `win_*`, `frag_*`, `payload_*`,
scan/retransmission, protocol mix in `src/pipeline/packet_features.py`)
was built at full coverage and did not help (ADR-0042: GRU+host+packet
F1 0.649, SentinelNet+packet 0.708, both below their host-only
counterparts); it is not in the champion contract.

## 3. RSSM v1–v6: what actually passed

All six share: chronological 5/2/3 split, corrected 30 s grid
(ADR-0019), 10-state history, horizons = rollout steps 1/2/4/10,
seeds 42/1/7/123/2024, ensemble = mean risk, per-horizon validation
FPR ≤ 5% thresholds unless stated, labels never inputs, Tue-20/Wed-21
host block train-mean imputed + mask 0. "Dynamics" below always means
**free-running prior rollout decoded to observation space**, scored by
MAE in standardised space — never latent-space distance, never
teacher-forced reconstruction. That distinction is the whole story:
posterior/teacher-forced fit was never the criterion, and no version
was credited for it.

| Ver | Code (last-touch rev) | Input → predicted state | Config essence | Dynamics verdict (free-running) | Risk (mean F1 / ROC / episodes / onsets) |
|---|---|---|---|---|---|
| v1 (W2) | `src/pipeline/world_model.py` `8415f39`, `scripts/world_model_w2.py` `4b314b2` | 49 (agg+host+mask) → decoded 49 | h128/z32 Gaussian RSSM, recon MSE 1.0, KL 0.1 free-bits 0.1/dim, risk on posterior + rollout, 20 ep, best-val composite | **FAIL** overall: MAE 0.558/0.556/0.556/0.565 at steps 1/2/4/10 vs persistence 0.323/0.342/0.364/0.400 (ADR-0040) | 0.685 / 0.869 / 54 / 1/5; ECE 0.263 |
| v2 | `world_model_v2.py` `a3b7fed`, `scripts/world_model_v2.py` | 73 (agg+host+packet+mask) → residual-delta decoded 72 | per-block encoders, h192/z64, rollout state loss 5.0, KL balancing, 60 ep, best-val composite (selected epochs 1–2) | **FAIL** overall, every block: 0.394/0.422/0.459/0.523 vs persistence 0.393/0.419/0.452/0.502 (ADR-0043) | 0.732 / 0.884 / 61 / 1/5; ECE 0.069 |
| v3 | `world_model_v3.py` `063304c`, `scripts/world_model_v3.py` | 49 → compact 23-dim moving state (`COMPACT_IDX`) | transition-weighted rollout loss (×4 above val-q75 τ), prior-mean rollout in loss, near-persistence init, 60 ep, best-val composite (epochs 1–3) | **FAIL** on transition subset too: 0.545/0.590/0.614/0.691 vs persistence 0.544/0.589/0.613/0.688; damped persistence 0.531/0.569/0.600/0.661 beat both (ADR-0045) | 0.685 / 0.905 / 80 / 1/5 |
| v4 | `world_model_v4.py` `1833b96`, `scripts/world_model_v4.py` | 49 → compact 23 | two-stage: dynamics-only 40 ep (selection on val transition MAE), frozen risk head 20 ep (selection on val ROC); no KL floor; anchor-conditioned decoder | **PASS transition subset** vs persistence **and** damped: 0.466/0.494/0.518/0.583 vs damped 0.531/0.569/0.600/0.661 (−12–14%). Overall MAE still fails every step (quiet-step noise tax) (ADR-0047) | 0.566 / 0.843 / 69 / 1/5 — forecasting regressed |
| v5 | `world_model_v5.py` `811f5eb`, `scripts/world_model_v5.py` | v4 dynamics frozen bit-identical → richer readout + val-chosen delta shrinkage α≈0.9 | readout MLP on [h, z, last state, anchor, predicted, delta], 40 ep, selection on val PR-AUC | **PASS retained** transitions: 0.469/0.494/0.514/0.575; overall now beats persistence at steps 1/2 only, fails 4/10 (ADR-0049) | 0.482 / 0.873 / 171 / 0/5 — readout recovery failed |
| v6 | `world_model_v6.py` `3ef1d51`, `scripts/lofo_detached_v6.py` `8f2cad4` | 49 → compact 23, detached E_dyn / E_read | LOFO selection inside train, fixed epochs, train-only τ/damped-k, train-only alarm-rate threshold (0.0265) | **PASS all controls** transitions (train-only τ surface, not comparable cell-for-cell with v4/v5): 0.395/0.433/0.468/0.530 vs persistence 0.448/0.496/0.532/0.597, damped 0.448/0.483/0.518/0.571, ridge AR 0.423/0.467/0.506/0.572. Quiet cost +21–37% vs persistence (ADR-0057) | 0.708 mean-horizon F1 at 59.5% alarm rate; LOFO mean/worst 0.499/0.152, best of four architectures, still far below the 0.73 bar |

External controls (ADR-0054/0055, `reports/dynamics_controls.json`,
`scripts/dynamics_controls.py`): on identical windows and the compact
23-dim state, v4/v5 transition MAE also beats train-mean (~0.69–0.75),
time-of-day (~0.71–0.73) and ridge AR (0.496/0.540/0.571/0.644 at
steps 1/2/4/10) by 0.027–0.057. Quiet-step cost must accompany the
claim: v5 quiet MAE +7.3/+9.8/+19.3/+21.3% vs persistence. Compact-state
selection is **not** independently auditable from repo code
(`COMPACT_IDX` is a hardcoded constant, no selection script); it rests
on ADR-0044's predeclared criteria.

Reading, without inflation:

- **Latent dynamics**: learned in the narrow sense that a prior over
  z exists and rolls forward in all versions; KL was inert at its
  free-bits floor in v1/v3 and small-but-live in v4 (settled
  ~0.016–0.018). Latent quality was never directly scored.
- **Observation dynamics**: only v4–v6 beat copying, only on the
  transition subset, only on 23 of 48 dims, at a quantified quiet-step
  cost. Full-state, overall-MAE superiority has never been shown.
- **Transition vs free-running**: every PASS above is free-running
  prior-mean rollout from a 10-state history. No version demonstrated
  calibrated *sampled* trajectories; evaluation always rolled means.
- **Risk from rollout**: best when dynamics failed (v2, joint
  training, F1 0.732) and worst when dynamics were protected
  (v5, 0.482). The dynamics↔risk tension is empirical, repeated, and
  the central design constraint for any successor. V6's detached
  topology is the only arrangement that kept both at champion level,
  and its ablation shows the readout stream, not dynamics features,
  carries most cross-family signal (zero E_read → F1 0.000; zero
  dynamics → 0.465 vs 0.499).
- **Repro commands** (historical; rerunning overwrites reports and
  re-spends the exposed test — do not rerun to "check"):
  `PYTHONPATH=. .venv/bin/python scripts/world_model_w2.py`,
  `scripts/world_model_v{2,3,4,5}.py` (each `--smoke` for code-path
  only), `scripts/lofo_detached_v6.py --stage {lofo,final,report}`,
  `scripts/dynamics_controls.py`. Checkpoints:
  `models/world_model_w2/`, `models/world_model_v{2,3,4,5,6}/`
  (5 seeds + `normalisation.npz` where applicable).

## 4. Logistic regression: 0.012 / 0.675 / 0.742 are three protocols

| Figure | Protocol | Features | Threshold | ROC / PR | Source |
|---|---|---|---|---|---|
| F1 0.012 | Challenger batch 2, aggregate-only era | Flattened 10×24 + per-feature delta/mean/max/slope = 336, per horizon, `class_weight=balanced`, 3 seeds | Validation FPR ≤ 5% | 0.684 / 0.593 | ADR-0022, `scripts/benchmark_batch2.py` (`1d8e13b`), `reports/challenger_batch2.json` |
| F1 0.675 | External-review controls, full-coverage era | Flattened 10×49 = 490 (agg+host+mask), StandardScaler train-only, C=1.0, balanced, lbfgs, per horizon | Fixed 0.5 | 0.873 / 0.811 | ADR-0054/0055, `scripts/logistic_regression_benchmark.py` (`3c5d3cb`), `reports/logistic_regression_benchmark.json` |
| F1 0.742 | Same fitted model as 0.675, different operating point | Same 490 | Validation FPR ≤ 5% (thresholds saturate at 0.995–0.999; ECE 0.312) | 0.873 / 0.811 (identical ranking) | Same report, `old_protocol_val_fpr5` |

The 0.012 collapse is a representation + threshold-transfer artefact
(no host features, alert-budget threshold on a regime-shifted
validation set), not evidence that linear models cannot rank this
data. The matched comparator for any new challenger is therefore the
**490-feature full-coverage LR** (same schema, same windows, same
labels, scaler train-only), compared on threshold-free PR-AUC
(0.811 mean over horizons on exposed test) — threshold choice then
cannot manufacture or hide a gap. Its fixed-0.5 operating point
(F1 0.675, FPR 0.43–0.71 by horizon, 74 merged episodes, onsets 4/5
at 61% alarm rate, chance-consistent per ADR-0055) is reported for
context, never as the bar. Any claim of the form "beats logistic
regression" that cites 0.012 is invalid and must not ship.

## 5. Evaluation partitions and the sealed protocol

Honest partition labels at `bb79642`:

- **Dev** (selection allowed, with discipline): train 14/15/16/20/21
  Feb + validation 22/23 Feb 2018. Validation is regime-inverted vs
  test (quiet web attacks; val ROC ~0.45–0.66 across models while test
  ROC is 0.79–0.91), so anything selected on validation —
  thresholds, checkpoints, blend weights — transferred worst
  (ADR-0052). LOFO inside train (brute/DoS/DDoS folds, ADR-0056) is
  the least-poisoned selection surface available and is still only
  3 folds / 5 days.
- **Exploratory / exposed**: test 28 Feb / 1 Mar / 2 Mar 2018.
  ~69 model/configurations (>130 with threshold/calibration/
  operating-point variants) were evaluated on these days with
  programme direction adjusted from the results (ADR-0055). W0–W5
  (ADR-0064–0073) then treated them as sealed *within that programme*
  and did not load them; ADR-0074/0075 spent them once more in a
  locked final reporting run with a run-once guard. They are
  **exposed**, permanently. No future number on these days is a
  holdout confirmation, whatever it is called.
- **Sealed**: nothing in-domain qualifies. A sealed partition for the
  challenger can only be data not yet accessed — a future capture or
  an external dataset designated, hashed, and frozen before first
  load. Cross-dataset evidence so far says to expect a hard surface:
  CIC-IDS2017 zero-shot ROC 0.61–0.64 with dead operating point
  (ADR-0029), external DDoS ROC 0.660 [0.577, 0.821] with F1@0.5 = 0
  (ADR-0069), asymmetric transfer (ADR-0071). ADR-0077 freezes the
  sealed protocol on exactly this basis.

Protocol elements already established and reusable: day-level splits
with no shared windows (ADR-0002); per-day reporting alongside pooled
(aggregate is botnet-day-driven); onset subset reported separately;
persistence always alongside headline F1; predeclared criteria in an
ADR before training, results ADR after, negatives recorded as bounds;
day-clustered bootstrap CIs (3 test days → intervals like h1 F1
[0.195, 0.966] that mostly restate per-day spread, ADR-0075;
episode-cluster bootstrap as sensitivity, ADR-0065/0067, because
day-clustering at 1–2 days/family understates variance and its CIs
exclude chance too often — the placebo failure). Predeclared primary
metrics, not metric shopping, is the norm since ADR-0039.

## 6. Live latency defaults and the CIDR question — verified in code

**Latency defaults are exactly as documented.**
`src/pipeline/live_ingestion.py:LiveStateBuilder.__init__` (lines
200–204): `allowed_lateness_s=5.0`, `emit_grace_s=180.0`,
`flow_idle_timeout_s=120.0`, `flow_active_timeout_s=120.0`.
Semantics, also verified: watermark = max observed ts − 5 s
(`watermark` property); a bin emits when watermark ≥ bin_end + 180 s
(`_emit_ready`), or on `flush()`; late packets/flows for emitted bins
are counted (`dropped_late_packets`/`dropped_late_flows`) and dropped,
emitted states never mutate; flows close on idle > 120 s or active
> 120 s, checked both on ingest and by watermark sweep. Consequences
that must be stated wherever "live" is claimed:

- `status()["emit_lag_s"] = 185.0` s: the freshest complete state is
  ~3 minutes old before inference (~200 ms) even starts, and a
  10-state window spans 5 minutes ending 185 s ago. The 30 s horizon
  forecast is therefore about a window that, in wall-clock terms, has
  already happened. This is a correctness-over-freshness choice
  (flows need their 120 s timeouts to close into the right bin), but
  it bounds any operational "early" language independently of model
  quality.
- The API does not expose lateness/grace/timeout knobs:
  `src/api/server.py:/live/start` passes only `internal_cidrs`,
  `host_scope_cidrs`, `aggregate_from_packets`,
  `host_stream_expected`. Changing latency behaviour today means
  code change, not configuration.
- Parity tests deliberately disable the watermark
  (`scripts/evaluate_live_parity.py`: `emit_grace_s=1e9,
  allowed_lateness_s=1e9`, flush-emitted), so parity evidence does
  not cover watermark-path emission timing. No test asserts the
  5/180/120 defaults or emit-lag behaviour.

**CIDR verdict: configurable on the live path, hardcoded offline.**
Live: `internal_cidrs` defaults to `("172.31.0.0/16",)` in
`LiveStateBuilder` and `["172.31.0.0/16"]` in `/live/start`, but is a
proper `ipaddress.ip_network` list the operator sets per network
(`docs/operator-guide.md`: "Set this to your network";
`host_scope_cidrs` optionally restricts the host stream to match the
subset-capture training distribution). Offline: 
`src/pipeline/host_graph.py:is_internal` is
`return ip.startswith("172.31.")` — a hardcoded string prefix for the
training network, used by the host-graph/host-feature builders.
`scripts/ddos_external.py` similarly hardcodes its external victim
net `192.168.50.0/24`, correctly labelled as that dataset's testbed.
So: a new network served live is fine if configured; a new network
whose training/evaluation features are built offline would silently
classify every host as external. That builder must take CIDRs as a
parameter (with the training default preserved) before sealed-data
feature building, and a test must pin it.

## 7. Sensor-health and missing-data gaps

What exists: coverage mask + degraded labelling end-to-end
(champion, CLI, console, ops `degraded_rate` with a >50% alert,
`src/api/monitoring.py`); `coverage_ratio`/`log_coverage_packets`
features so the model can discount thin states; builder counters
(packets, flows, dropped-late, duplicates, force-closed flows,
evictions) via `LiveStateBuilder.status()`; bounded memory with
eviction counters; `/health`, `/health/live`, `/health/ready` process
endpoints; forecast audit log (input hash + outcome, no raw traffic).

What does not exist, in order of operational consequence:

1. **Sensor death ≡ zero traffic.** Once `host_stream_seen` is true,
   a covered-but-empty bin emits a zero host state with mask 1
   (`_host_features`), and empty aggregate bins emit zeros. A dead
   capture interface, a stalled Zeek, or a silent flow exporter all
   look like a quiet network at full confidence. There is no
   heartbeat, no expected-rate floor, no "no packets for N bins"
   alarm. `host_stream_expected` only seeds the seen-flag.
2. **No capture-drop signal.** PCAP drop counters (kernel/interface),
   Zeek `capture_loss`, exporter sequence gaps — none are ingested.
   `coverage_ratio` compares host packets to flow-CSV packet totals
   and is clipped to [0,2]; on a packet-only deployment it is
   self-referential.
3. **No clock discipline.** Bins are epoch-aligned and lateness is
   handled, but sensor clock skew vs server time is neither measured
   nor alarmed; a skewed sensor silently shifts states and inflates
   dropped-late counters, which nobody is alerted on (counters are
   pull-only via `/live/status`).
4. **Partial-window degradation is all-or-nothing.** `window()`
   returns host=None if *any* of the 10 states lacks host data, so
   one missing bin degrades the whole forecast; per-state mask
   information is computed (`masks` list) but the champion contract
   cannot consume a mixed window (mask is per-state inside the model,
   yet serving imputes the entire block). The challenger design
   should not repeat this.
5. **Missingness is not modelled.** Mask 0 states are train-mean
   imputed; the model never sees *why* data is missing, how long it
   has been missing, or a missingness-duration feature. Training
   missingness (two whole days imputed) does not resemble deployment
   missingness (intermittent bins).

None of these block Stage 0 design work. Items 1 and 4 block any
honest live claim for a challenger and are listed as required work
in ADR-0076, not silently inherited.

## 8. Onset and stage findings (settled, not to be reopened by the challenger)

- Onsets: champion 0/5, every architecture 0–2/5, all
  chance-consistent under matched-alarm nulls (ADR-0055: 20,000
  sims; LR 4/5 at 61% alarm rate still p≈0.14–0.31). Risk
  trajectories are flat before onset and rise after (ADR-0075:
  0.076/0.076/0.078 at −60/−30/0 s, 0.120 at +120 s). Precursor
  existence at H ≥ 60 s is not established; the mechanical positive
  was placebo-invalidated (ADR-0065). Claim ceiling:
  sustained-risk forecasting.
- Stage: monotonicity is a consistency diagnostic (4.16% window
  violations, 1.43% pair violations, concentrated on the botnet day;
  ADR-0063). Progression forecasting from rollout latents is a
  proven negative (model 0.18 vs persistence 0.89 pooled accuracy at
  k=2, violations 6.47%; ADR-0067). MITRE stays candidate +
  abstention (ADR-0014); family-disjoint splits make test families
  unseen by construction.

## 9. Tests and reusable infrastructure

153 tests, 29 files, at `bb79642` (counted from `tests/test_*.py`;
the programme record at ADR-0075 is also 153/153). Directly reusable
for the challenger: world-model test patterns
(`test_world_model*.py`, 6/7/7/10/4/4 tests for v1–v6 — shape,
rollout, stop-gradient properties), dynamics-controls tests,
live-ingestion tests (9), champion/registry tests (5+5), CLI tests
(3), final-run guard tests (6, synthetic data only — the pattern for
sealed-run protection). Reusable code: state building
(`src/pipeline/data_pipeline.py`, timestamp correction ADR-0019),
host/packet feature builders, live builder + adapters, registry +
shadow + audit, ops monitoring, CLI shell, dynamics-control
implementations (persistence/damped/ridge/ToD) in
`scripts/dynamics_controls.py`, day/episode-cluster bootstrap in
`scripts/precursor_w0.py` / `scripts/cross_dataset_w4.py`.

Not reusable without change: registry gate contract check (Section 2
gap), offline host-graph CIDR (Section 6), watermark-path test
coverage (Section 6), mixed-mask window serving (Section 7.4).

## 10. Bottom line

The gap is real but narrow. Observation-space probabilistic
transition modelling with sampled free-running rollouts and a risk
readout trained on generated states has not been built; latent RSSMs
proved transition dynamics only where state changes, only on a
compact subset, and paid for it in risk every time dynamics were
protected. The comparator bar is the matched 490-feature LR
(PR-AUC 0.811 exposed), not the 0.012 artefact. There is no sealed
in-domain data left, so promotion-grade evidence requires
not-yet-accessed data under a protocol frozen before first load
(ADR-0077), and the challenger was not in the original
preregistration — it enters as an explicit amendment, with the
multiple-testing disclosure (ADR-0055) carried forward, not reset.
