# SentinelGraph postmortem 1/4 — label and target audit

Status: read-only diagnostic. No training, download, reprocessing, model,
config, protocol, registry, tag or ADR change was made for this document.
New arithmetic is over train/validation artifacts only
(`data/states_unified/*`, `data/family_labels/*.corrected12h.json` for
14/15/16/20/21/22/23 Feb 2018). No new exposed-evaluation access:
exposed-test quantities are quoted from `models/champion/manifest.json`
and prior reports. Companion: `docs/postmortem/system_dataflow_reconstruction.md`.

Evidence grades: **CONFIRMED** (code/contract or reproduced artifact
arithmetic), **STRONGLY SUPPORTED** (predeclared measurement / converging
artifacts), **PLAUSIBLE** (consistent, confounded), **UNKNOWN** (not
determinable from retained artifacts).

## 0. Headline findings

1. **The trained target is future attack *presence in one 30 s bin*,
   dominated by continuation of attacks already active.** On train
   anchors, 97.8% of h1 positives already have attack in the last
   observed state; clean onsets (no attack in the 10-state history or
   intervening states) are 1.4% of positives. The loss therefore
   rewards persistence recognition, not anticipation. **CONFIRMED**
   (artifact arithmetic, §4).
2. **"Onset" names at least four different targets** in this codebase
   (next-bin onset, horizon onset-vs-current, precursor episode onset
   after ≥10 min benign, ProbGRU onset head), plus a fifth colloquial
   use in evaluation ("caught at or before" = alert at one anchor).
   Numbers across these definitions are not comparable. **CONFIRMED**
   (§3).
3. **Intensity is a flow-count fraction, not severity.** It is
   attack-flows/total-flows in the target bin, so it conflates attack
   volume with benign volume, flow-splitting behaviour of the tool,
   and CICFlowMeter timeout artefacts. A 3-flow web probe in a quiet
   bin and a flood can share intensity; a flood in a busy bin can
   score lower than a probe in an empty one. **CONFIRMED** definition;
   consequences §2.
4. **Family target has a silent label-mapping defect**: `DDOS
   attack-LOIC-UDP` (1,730 flows, ~70 bins on 21 Feb) is absent from
   `LABEL_TO_FAMILY` and dropped, so those bins are family-labelled
   benign while presence-labelled attack. **CONFIRMED** (§7). Impact
   is bounded (family path always abstains in serving) but it
   invalidates fine-grained family-training readings for that day.
5. **The precursor placebo invalidates the W0 decision rule, not the
   existence question.** It proves the day-bootstrap CI + hit-count
   rule fires on benign pseudo-onsets at this episode/day count. It
   does not prove no precursor exists, in any representation.
   **CONFIRMED** scope (§9).
6. **There is no stage ground truth anywhere in the system.** Stage
   labels are elapsed-time bins; stage proxy is digitised risk;
   MITRE mapping is a hand table over family. Risk ≠ intensity ≠
   technique ≠ tactic ≠ stage transition, and none of the five is
   validated against independent annotation. **CONFIRMED** (§10–§11).

## 1. Primitive: from flow label to state label

Per flow row: `is_attack = 1[label != "Benign"]` (case-insensitive,
stripped), in `clean_flows` (`src/pipeline/data_pipeline.py`). Every
non-benign string — including any future/unknown attack name — is
attack for presence/intensity. Family mapping is a separate, stricter
table (§7) where unknown means dropped. The two paths therefore
disagree on unknown labels by construction. **CONFIRMED.**

Flows are binned by **start timestamp** into left-closed 30 s bins
`B_t = [t, t+30s)`. For bin t with flow set F_t:

- `flow_count_t = |F_t|`, `attack_flow_count_t = Σ is_attack`
- **Intensity** `r_t = attack_flow_count_t / flow_count_t`, with
  `r_t = 0` for empty bins (`is_attack_mean` in state tables).
- **Presence** `a_t = 1[r_t > 0] = 1[attack_flow_count_t ≥ 1]`.

Consequences, all **CONFIRMED** from definitions:

- One attack flow starting in a bin makes the whole bin "attack",
  regardless of its duration, volume or whether it is still active
  in later bins. A long attack flow starting in bin t contributes
  presence to t only; bins where it is actually emitting packets but
  no new attack flow starts are benign-labelled. Presence is a
  statement about *flow starts*, not about attack activity during
  the bin. (Mitigated in practice for floods, which start flows
  continuously; severe for slow/long-flow attacks — Slowloris/
  SlowHTTPTest/LOIC median durations up to ~120 s per ADR-0065.)
- Empty bins are benign with r=0, indistinguishable in target space
  from busy benign bins. Capture outage and true silence share a
  label.
- Intensity denominator includes benign flow count, which varies by
  orders of magnitude across days/bins (train/val median flow_count
  per bin ranges 0 on empty-heavy days to 6,242 on 20 Feb; reproduced
  from artifacts). Intensity is therefore not comparable across
  regimes as a severity measure.

## 2. Target definitions as trained

Anchor: history states `t-9 … t` (10×30 s), `t` = last observed state.
Horizons k ∈ {1,2,4,10} steps = 30/60/120/300 s nominal.
Code: `build_temporal_sequences` / `sequences()`; champion loss in
`scripts/programme_gru_host_own.py: train_model`.

| Target | Definition | Trained? | Notes |
|---|---|---|---|
| Presence / sustained risk | `y_k = a_{t+k}` | Yes, BCE pos-weighted per horizon | Point bin at t+k, not "any attack in (t, t+k]" |
| Intensity | `r_{t+k}` | Yes, 2·L1, sigmoid head | Flow-fraction, §1 |
| Onset (next-bin) | `o_1 = a_{t+1}·(1-a_t)` | No (champion); derived for evaluation | `y_onset_h1` |
| Onset-vs-current (horizon) | `o_k = a_{t+k}·(1-a_t)` | Only as optional loss weight (promoted model: weight 0) | `onset_h`; ignores attack in t+1…t+k-1 and in history |
| Family | dominant non-benign family by flow count in bin t+1, else benign | Separate LSTM, agg-only | §7; +30 s only, no other horizon |
| Stage (weak) | elapsed-time bin since episode onset, §10 | Research head only | Not MITRE ground truth |
| Stage proxy | digitise(risk_k; 0.2/0.4/0.6/0.8) | Diagnostic only | Renaming of risk, §11 |

### Horizon window inclusion — the point-bin trap

`y_k` inspects exactly one bin: `B_{t+k}`. It does **not** ask whether
an attack occurs at any time in the next k·30 s. Therefore:

- An attack that starts at t+2 and ends before t+10 gives
  `y_10 = 0` ("no attack in 300 s" reading is false; correct reading
  is "bin starting 300 s ahead contains no attack-flow starts").
- Nominal lead time is also fuzzy: bin `B_{t+1}` starts 0–30 s after
  the end of history depending on where in `B_t` "now" is, and its
  label can be determined by a flow starting up to ~60 s after the
  last history bin began. "30 s ahead" is a bin offset, not a
  guaranteed 30 s warning. **CONFIRMED** from binning arithmetic.
- Adjacent-horizon targets are near-duplicates under sustained
  attacks (same episode fills all four bins), so mean-over-horizons
  metrics quadruple-count continuation success. Champion F1 0.707 is
  such a mean (manifest); h1-only F1 at serving threshold is 0.717
  and quiet-day h1 F1 0.213 — the mean hides regime spread.
  **CONFIRMED** (quoted values).

Alternative target forms never trained: any-attack-in-window
`max_{1≤j≤k} a_{t+j}`, time-to-onset (survival), onset-in-window with
clean history, attack-flow-count regression, per-family presence.
Their absence is a design choice, not an oversight claim; but every
"forecasting" reading of current numbers must use the point-bin
definition. **CONFIRMED.**

## 3. Onset: four definitions, one word

| Name in code/reports | Definition | Where |
|---|---|---|
| `y_onset_h1` | `a_{t+1}=1, a_t=0` (history may contain attack) | `data_pipeline.py` |
| `onset_h` | `a_{t+k}=1, a_t=0` per horizon (intervening bins ignored) | `programme_gru_host_own.py` |
| Precursor episode onset | first attack state after ≥20 consecutive benign states (10 min), ≥20 states history in day | ADR-0064, `scripts/precursor_w0.py` |
| ProbGRU onset risk | attack at t+k and no attack in last observed state (head definition) | `src/pipeline/probabilistic_gru.py` docstring |
| Evaluation "caught at or before" | alert at the single anchor t where `o_1=1` for t+1; earlier anchors not credited | `programme_gru_host_own.py: evaluate` |

**CONFIRMED.** Only the precursor definition requires a clean benign
run-up, i.e. only it isolates genuinely new episodes. The trained/
evaluated onset counts (champion 0/5 exposed; full-coverage 1/5)
use the next-bin definition on test days whose attack structure is
sustained blocks — 5 onsets total across 3,268 windows (manifest/
ADR-0037). A 0/5 vs 1/5 difference is one anchor; no onset-rate
inference survives that denominator. **STRONGLY SUPPORTED.**

Onset representation in training is weaker still: the promoted
champion has onset loss weight 0, class pos-weighting is by presence
prevalence (dominated by continuation), and no onset-only risk set
(`a_t=0` anchors) is ever scored as a headline. Onset PR-AUC ≈
prevalence for every arm where measured (ADR-0082/0084) — i.e. on
the eligible risk set, ranking is chance-level. **STRONGLY SUPPORTED.**

## 4. Active-attack dominance: measured composition

New arithmetic on train/val state artifacts, anchors exactly as
trained (history 10, require t+10 to exist). Categories per anchor/
horizon: continuation (`a_t=1, a_{t+k}=1`); attack-between
(`a_t=0`, attack in t+1…t+k−1, `a_{t+k}=1`); return (`a_t=0`, no
intervening attack, attack somewhere in history, `a_{t+k}=1`);
clean onset (no attack in history or intervening, `a_{t+k}=1`);
offset (`a_t=1, a_{t+k}=0`); benign.

**Train (4,942 anchors; prevalence ≈0.17):**

| k | Positives | Continuation | Attack-between | Return | Clean onset |
|---|---:|---:|---:|---:|---:|
| 1 | 848 | 829 (97.8%) | — | 7 (0.8%) | 12 (1.4%) |
| 2 | 849 | 819 (96.5%) | 18 (2.1%) | 1 | 11 (1.3%) |
| 4 | 853 | 807 (94.6%) | 33 (3.9%) | 2 | 11 (1.3%) |
| 10 | 865 | 748 (86.5%) | 104 (12.0%) | 3 | 10 (1.2%) |

Persistence at h1 (predict `a_t`): TP 829 FP 18 FN 19 TN 4,076,
F1 0.978. A model that only recognises "attack already active"
captures almost all train positives; gradient signal from clean
onsets is ~1% of positive examples before pos-weighting, and
pos-weighting scales all positives equally, preserving the ratio.
**CONFIRMED.**

**Validation (2,171 anchors; prevalence 0.150; web-attack flicker):**

| k | Positives | Continuation | Attack-between | Return | Clean onset |
|---|---:|---:|---:|---:|---:|
| 1 | 325 | 132 (40.6%) | — | 185 (56.9%) | 8 (2.5%) |
| 2 | 325 | 273 (84.0%) | 35 (10.8%) | 10 | 7 (2.2%) |
| 4 | 325 | 255 (78.5%) | 59 (18.2%) | 4 | 7 (2.2%) |
| 10 | 325 | 201 (61.8%) | 116 (35.7%) | 1 | 7 (2.2%) |

Persistence h1 F1 0.406 (TP 132 FP 193 FN 193). Validation attack
states are mostly isolated singletons (22 Feb: 103 runs, median
length 1; 23 Feb: 90 runs, median 1; reproduced from artifacts), so
next-bin presence is dominated by flicker timing, while train/test
sustained days are dominated by continuation. Thresholds and
checkpoint selection on validation therefore optimise for the regime
where the target is least persistent — a structural explanation for
threshold-transfer failure (ADR-0020) that does not require any
model defect. **CONFIRMED** composition; causal weight
**STRONGLY SUPPORTED**.

Per-day label regimes (train/val, reproduced): attack-state share
0.10–0.35 train, 0.12–0.18 val; median intensity within attack bins
0.11–1.00 train (16 Feb median 1.00, 21 Feb 0.50, 14 Feb 0.62) vs
0.003 val (median 2–3 attack flows/bin). Presence equates a bin with
3 web flows among ~800 with a bin that is 100% flood. Any single
threshold/probability scale across these regimes is a compromise
the target definition forces. **CONFIRMED.**

## 5. Annotation precision and label noise

- **Flow-label provenance:** labels are dataset-provided per flow;
  the repo contains no independent re-annotation, no inter-rater
  check, and no per-flow label confidence. Known CSE-CIC-IDS2018
  labelling quirks beyond what ADRs record are **UNKNOWN** from
  retained artifacts and are not asserted here.
- **Temporal precision:** precursor label audit (ADR-0065,
  train/val, 17 episodes): first attack-labelled flow falls inside
  the onset state for all episodes, offset 0–27 s, median 14 s; zero
  attack flows in [−300,0) s. The label transition is sharp at flow
  level; there is no labelled ramp leaking into pre-onset windows
  and no evidence labels lag a labelled ramp. **STRONGLY SUPPORTED**
  for those episodes/families. First *packet* time is not retained
  (extract-process-discard), so packet-level precursors before the
  first labelled flow start cannot be excluded — **UNKNOWN**.
- **Bin-boundary quantisation:** an attack starting at second 29 of
  a bin and one starting at second 0 share a label timeline offset
  by up to 30 s; onset timing error is uniform-ish ±1 bin. Any
  lead-time claim finer than 30 s is unsupported by construction.
  **CONFIRMED.**
- **Trickle vs flood onsets:** onset-bin intensity ranges from
  0.001–0.011 (web, 1–10 flows) to 0.67–1.0 (DoS/DDoS floods)
  (ADR-0065). Presence treats both as the same event; intensity
  separates them but is not the alerting target. **CONFIRMED.**
- **12 h clock:** if the ADR-0019 correction were wrong for any day,
  labels and features would misalign by 12 h for afternoon traffic.
  Correction evidence (hour distribution + PCAP correlation) is
  strong; residual per-day misalignment is **UNKNOWN** but bounded
  by the sharp-transition audit above.
- **Empty-bin labels:** zero-traffic assumption (§1). On 16/21 Feb
  most of the day is empty bins; if capture was down rather than
  traffic absent, benign labels there are wrong and sequences learn
  "silence → flood" transitions that are really "capture resumes".
  **PLAUSIBLE** risk, **UNKNOWN** magnitude; manifest discloses the
  assumption.

## 6. Campaign correlation and effective sample size

- Attack presence is campaign-blocked: train attack runs per day
  2/5/2/9/2 with max run 70–196 states (35–98 min); validation is
  the opposite extreme (flicker). Family is almost perfectly
  confounded with day: each train/val day has exactly one dominant
  family and zero mixed-family attack bins (reproduced from family
  caches, §7). Chronological split therefore = family split =
  regime split simultaneously. No analysis on this data can separate
  "unseen family" from "unseen day/regime/threshold environment".
  **CONFIRMED** confounding.
- Windows are not independent: stride-1 anchors share 9/10 history
  states and targets overlap across horizons. Effective N is closer
  to episodes/days (train clean onsets: 12 anchors, fewer episodes;
  precursor episodes: 17 over 7 days) than to 4,942/2,171 anchors.
  Any CI treating windows as independent understates variance —
  demonstrated concretely by the placebo (§9). **CONFIRMED.**
- Precursor content: pre-onset windows by construction contain zero
  attack-labelled flows (audit §5), so any precursor signal must be
  in benign-labelled traffic behaviour (recon, staging, tooling
  setup that the dataset labels benign, or background correlation
  with scheduled attack times). The dataset provides no annotation
  distinguishing those; a positive precursor result would still not
  identify *what* precedes onset without further labelling.
  **CONFIRMED** as a labelling bound.

## 7. Family target audit (including defect)

Definition (`scripts/train_family_classifier.py`): re-aggregate raw
label counts per 30 s bin (corrected clock), map label→family via
`LABEL_TO_FAMILY` (`src/pipeline/mitre.py`: benign, brute_force, dos,
ddos, web, infiltration, botnet), target = argmax over non-benign
families by flow count in bin t+1; benign if no mapped attack flows.
Single-label: co-occurring families are erased by argmax — measured
mixed-family attack bins on train/val: 0, so argmax loss is nil on
this surface but the definition cannot represent multi-family bins.
**CONFIRMED.**

**Defect (CONFIRMED, reproduced):** raw label `DDOS attack-LOIC-UDP`
(singular "attack", 1,730 flows on 21 Feb; `reports/precursor_label_audit.json`
day label counts) is not a key in `LABEL_TO_FAMILY` (which has
`ddos attacks-loic-udp`, plural). `family_for_label` returns None;
`family_counts_for_day` counts it as unknown and drops it. Result:
21 Feb family cache has 45 attack bins vs 115 presence-attack states;
~70 bins whose only attack flows are LOIC-UDP are family-target
benign. All other train/val days reconcile exactly (attack bins =
attack states; dominant share median 1.0). The script prints a
warning for unknown labels, so the drop was visible at build time
but not acted on. Serving impact: nil beyond candidate quality —
assignment always abstains (ADR-0014). Training/evaluation impact:
family classifier is taught benign for a real DDoS trickle phase;
per-family metrics for ddos are computed against a target missing
its low-intensity phase. Any future family work must fix the map
and rebuild caches; this audit makes no change.

Family learnability bound: test families (infiltration, botnet) are
absent from train/val, so family precision on them is 0 by
construction of the split, not merely by model weakness
(`reports/family_mitre_metrics.json`: infiltration support 576,
botnet 684, precision/recall 0; benign precision 0.72). The
abstention design correctly refuses to convert this into technique
claims. **CONFIRMED.**

## 8. Task distinction: five tasks that share vocabulary

| Task | Question | Target | Status in system |
|---|---|---|---|
| Persistence | Will the current state repeat? | `a_{t+k}=a_t` | Baseline; F1 0.978 train h1, 0.406 val h1 (reproduced); ~0.996 h1 on sustained test days per architecture doc (quoted) |
| Future activity (sustained risk) | Will attack flows start in bin t+k? | `y_k=a_{t+k}` | **Trained headline**; champion F1 0.707 mean-horizon exposed |
| Onset forecasting | Will a *new* episode begin, given clean history? | precursor-style onset / onset risk set | Not trained (weight 0); chance-level where measured; 0/5 champion |
| Family forecasting | Which family dominates bin t+1? | argmax family | Trained separately; unseen-family precision 0; abstains |
| Stage progression | How far has an intrusion progressed / will it advance? | elapsed-time weak label / risk proxy | Diagnostic only; persistence crushes model (ADR-0067); no ground truth |

Conflating row 2 with row 3 is the central interpretive error this
postmortem exists to prevent: sustained-risk F1 can rise while onset
skill stays at chance, and did (full-coverage F1 0.757, onsets 1/5).
**STRONGLY SUPPORTED.**

## 9. Placebo conclusion: exact scope

Design (ADR-0064/0065; `scripts/precursor_w0.py`,
`scripts/precursor_placebo.py`, `scripts/precursor_label_audit.py`):
17 precursor episodes (13 with host/packet), 5 activity-matched
benign controls each, per-feature AUC + supervised ceiling probe +
V6 divergence, day-clustered bootstrap CIs, predeclared POSITIVE
rule (CI excludes 0.5 at H≥60 s, replicated ≥2 families). Mechanical
rule returned POSITIVE (146 qualifying hits). Placebo: benign
pseudo-onsets (same count/day, benign ±10 states, ≥40 states from
real onsets/each other) through identical machinery returned
POSITIVE on 5/5 seeds, 30–79 qualifying hits, placebo ceiling LOFO
AUC 0.643 CI [0.595,0.700].

What the placebo **rules out** (**CONFIRMED**):
- The specific CI+rule pair as evidence: at 13–17 episodes over
  5–7 days (1–2 days/family), stratified day-bootstrap barely
  changes composition, CIs understate episode sampling variance, and
  the rule fires on benign windows. The mechanical POSITIVE is
  invalid as a precursor claim.
- Any reading of the W0 hit counts (132 per-feature) as signal
  magnitude; placebo produces the same order (61–99/288 CI-excludes).

What it **does not rule out** (**CONFIRMED** scope bound):
- Existence of precursor signal in the same features with a
  better-powered design (more episodes/days, episode-level
  inference, placebo gate predeclared). Host/packet point estimates
  (e.g. dst_port_entropy H120 AUC 0.741, episode CI [0.586,0.884];
  retrans_frac H60 0.720 [0.627,0.813]) remain suggestive, not
  evidence and not refuted.
- Precursor signal in raw packets, sub-30 s host/packet shape
  (unretained), payload/DNS/TLS metadata (never extracted),
  per-host/per-edge representations, other families/datasets, or
  horizons outside {60,120,300} s.
- Precursor signal *beyond activity matching*: primary controls
  match on flow-count activity, so "network gets busy before
  attacks" was excluded by design from the primary test (secondary
  unmatched controls showed similar tails; 1 s flow-count sweep
  showed no sharp ramp). The bound is "no established signal beyond
  matched activity in 30 s window summaries at this n", exactly as
  ADR-0065 states.

Correct citation form: "precursor existence not established; W0
decision rule placebo-invalidated" — never "precursors do not
exist" and never "W0 found precursors". **CONFIRMED** as the
recorded verdict.

## 10. Stage labels: what would ground truth require?

Current weak labels (`scripts/stage_progression.py: weak_stage_labels`,
ADR-0066): episodes = attack runs merged across ≤3 benign states;
stage = digitise(elapsed states since episode onset; bounds
2/10/30/100) into Reconnaissance / Initial Access / Lateral
Movement / Command and Control / Exfiltration; benign states −1
(including gaps inside merged episodes). This is a clock, not an
observation: stage is a deterministic function of time since first
attack bin. Predicting it well requires only episode-age estimation;
persistence of stage beats the CORAL head everywhere (e.g.
brute_force k=1 persistence 0.979 vs model 0.226; ADR-0067), and
"progression AUC" largely measures clock readability. **CONFIRMED.**

Genuine stage ground truth would require, at minimum:

1. **Per-episode tactic/technique annotation with timestamps** from
   a source independent of the features (operator logs, red-team
   timeline, host/EDR telemetry, payload/DNS evidence) — none exists
   in CSE-CIC-IDS2018 flow/PCAP labels, which name tool/family only.
2. **Multi-label, possibly concurrent stages** (recon can recur
   after C2; exfiltration can overlap lateral movement) with
   start/end intervals, not a single ordinal per bin. The ordinal
   CORAL assumption (stage only advances) is false in general
   intrusion behaviour. **STRONGLY SUPPORTED** as domain fact;
   frequency in this dataset **UNKNOWN**.
3. **Host-scoped stage** (which host is at which stage) — network-
   level stage for a 440-host capture with one attacker tool is
   ill-defined when most hosts are benign throughout.
4. **Annotator agreement / adjudication** and a held-out family/day
   protocol, else stage accuracy is unmeasurable in principle.
5. **Negative evidence semantics**: distinguishing "stage absent"
   from "stage unobserved" (subset coverage, encrypted C2).

Until (1)–(5) exist, stage outputs can only be consistency
diagnostics or visual proxies, and must be labelled as such —
which current serving does (candidate+abstention). **CONFIRMED.**

## 11. Risk ≠ intensity ≠ technique ≠ tactic ≠ stage transition

| Quantity | Actually is | Is not | Failure if conflated |
|---|---|---|---|
| Risk `p_k` | Uncalibrated ranking score for `a_{t+k}=1` (ECE 0.143) | Calibrated probability; onset probability; severity | Alert budgets set from p as probability misfire; "300 s risk" read as warning time |
| Intensity `r_{t+k}` (predicted) | Expected attack-flow fraction in target bin | Attack volume, damage, stage, confidence | Quiet-bin probe outranks busy-bin flood; L1 head optimises median fraction, mostly ~0 |
| Family candidate | Dominant tool-family guess for t+1 from agg features | Observed technique; attribution | Unseen families forced into known labels (precision 0) |
| Technique (MITRE ID) | Hand-table lookup from family | Measured behaviour in this traffic | T1190/T1078 etc. asserted without payload/host evidence |
| Tactic | Hand-table column of the same lookup | Kill-chain position of this episode | "Initial Access" claimed for hour-3 of a flood |
| Stage proxy | Digitised risk magnitude | Progression through intrusion phases | Rising volume relabelled as advancing stage; monotonicity of proxy read as stage accuracy (ADR-0063 explicitly forbids) |
| Stage transition | Elapsed-time bin change (weak label) | Adversary action | Clock prediction sold as behaviour forecasting |

**CONFIRMED** distinctions from code/definitions. The serving API
mostly respects them (abstention, not-SHAP labels, sustained-risk
language); the residual risk is in downstream reading of field
names (`early_warning.status`, stage names in the proxy) — naming
debt, **PLAUSIBLE** as a source of external misreading.

## 12. Implications recorded, no changes made

For whoever scopes postmortem parts 2–4 or a successor protocol:

1. Report onset-risk-set metrics (anchors with clean history)
   beside every sustained-risk headline; never mean-over-horizons
   alone. (Accounting fix; no data needed.)
2. Decide the target before the model: point-bin presence,
   any-in-window, time-to-onset and clean-onset are different
   products with different achievable scores. Current numbers
   answer only the first.
3. Fix `LABEL_TO_FAMILY` (`ddos attack-loic-udp`) and rebuild family
   caches before any family claim; add an unknown-label hard failure
   so silent drops cannot recur. (Not done here: read-only scope.)
4. Treat day/episode as the sample unit in every CI; predeclare a
   placebo gate for any future precursor/onset claim (ADR-0065
   lesson).
5. Do not rename risk/intensity outputs with stage/tactic language
   in any surface; keep abstention until independent stage
   annotation (§10) exists.
6. Intensity, if retained, needs a denominator-free companion
   (attack-flow count) before it can mean severity across regimes.

Cross-reference: pipeline stages, information-loss ledger and
PS 26153 mapping in `docs/postmortem/system_dataflow_reconstruction.md`.
