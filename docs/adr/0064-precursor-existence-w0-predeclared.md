# ADR-0064: W0 precursor existence test — predeclared

Date: 2026-12-23
Status: Accepted (predeclared before running any detector below;
no promotion, no test-set access)

## Context

Champion SentinelNet ens5 (F1 0.707) is a sustained-risk forecaster:
onset counts are chance-level (ADR-0055) and no early-warning claim
is supported. Before building any precursor/early-warning machinery
(W1), this test asks the existence question only: is there *any*
signal in the minutes before a labelled attack onset that separates
pre-onset windows from matched benign windows, on train/validation
days only? A negative answer is a deliverable bound (G1), not a
failure to iterate around.

## Data and sealing

- Days: train 14/15/16/20/21 Feb + validation 22/23 Feb only.
  Test days 28 Feb / 1 Mar / 2 Mar are sealed and are not loaded.
- Families: brute_force (14 Feb), dos (15, 16 Feb), ddos
  (20, 21 Feb), web (22, 23 Feb).
- Streams, all on the corrected 30 s state grid:
  - flow24: the 24 aggregate features of
    `src/dataset/build_unified_sequences.py`, all 7 days.
  - host24: `data/host_graph_full/*_host_features.npy`
    (`src/pipeline/host_packet_features.py` FEATURES), full
    coverage, but only 14/15/16/22/23 Feb exist — there is no
    host/packet coverage of the DDoS days. Host/packet results
    therefore cover brute_force/dos/web only; this bound is
    stated wherever those numbers appear.
  - packet24: `data/packet_features_full/*_packet_features.npy`
    (`src/pipeline/packet_features.py` FEATURES), same 5 days.
- Independent unit is the episode/day, never the state. All
  governing confidence intervals are day-clustered bootstrap
  (resample days with replacement within family, 2000 replicates,
  percentile 95% CI, seed fixed). Brute_force has one day, so its
  within-family resampling contributes no day variance; CIs are
  read with that caveat.

## Episodes, pre-onset windows, matched controls

- Attack state: `is_attack_mean > 0` on the 30 s grid.
- Episode onset `o`: first attack state after at least 20
  consecutive benign states (10 min), with at least 20 states of
  history in the day. One sample per episode per horizon.
- Pre-onset window for horizon H in {30, 60, 120, 300} s:
  states `[o - H/30, o)`. The sample is the per-feature mean over
  the window (plus, for supervised probes at H >= 60 s, the
  second-half minus first-half mean as a slope feature).
- Matched controls (primary): K = 5 benign windows per episode,
  same day, same window length, start hour within +/-1 h of the
  pre-onset window start (relax to +/-2 h, then any hour, only if
  fewer than 5 candidates; relaxations recorded), window and the
  following 10 states all benign (no onset contamination within
  300 s after the control window), not overlapping any pre-onset
  window, chosen by nearest |log flow_count mean difference|
  (host-activity proxy; `flow_count` is not one of flow24).
  Matching on activity means the primary test asks for precursor
  signal *beyond* "the network was busy", which is the
  operationally relevant question (busy benign periods are the
  false-alarm source). Deterministic given the fixed seed;
  controls may be reused across episodes.
- Secondary controls: same construction without the activity
  nearest-neighbour step (day/hour only, seeded random draw).
  Reported to show how much of any signal is raw activity; the
  verdict uses primary matched controls only.

## Detectors

1. Per-feature AUC: for every stream/feature/H, AUC of episode
   samples vs their matched controls (signed; AUC < 0.5 is signal
   in the opposite direction), day-clustered bootstrap CI.
   Multiplicity is explicit: 72 features x 4 horizons are
   screened, so a lone CI excluding 0.5 is not evidence. A
   per-feature hit counts toward a positive verdict only if the
   pooled CI excludes 0.5 *and* the point AUC is on the same side
   of 0.5 in at least 2 families individually.
2. V6 E_dyn rollout divergence: if checkpoint/code are usable,
   score = mean over window states t of the step-1 rollout
   divergence `mean|d|` from `WorldModelV6.detached_features`
   (history = 10 states ending at t, 49-dim flow+host+mask input
   as trained), averaged over the 5 seeds in
   `models/world_model_v6/`. AUC + day CI as above, per H and per
   family. V6 was trained on train days, so brute/dos scores are
   in-sample for E_dyn; web (validation) is the out-of-sample
   family. This asymmetry is stated with the numbers and a
   V6-only positive driven solely by in-sample families does not
   gate W1.
3. Supervised ceiling probe (upper bound, not a candidate):
   HistGradientBoosting and logistic regression on window
   mean+slope features per stream (and all streams concatenated
   where available), grouped cross-validation:
   - primary: leave-one-family-out (train on other families'
     episodes+controls, predict held-out family), pooled
     out-of-fold AUC + day-clustered bootstrap CI over OOF scores;
   - secondary: 5-fold grouped by episode (an episode and its
     controls always in the same fold).
   This is supervised on pre-onset labels and is labelled a
   ceiling probe wherever reported. It bounds what any detector
   using these window summaries could extract; it is not a
   deployable early-warning model.

Baseline to beat is chance (AUC 0.5) against matched controls;
there is no incumbent precursor detector.

## Finer-resolution sweep (one sweep, no iteration)

- 5 s: `data/states_res5/` flow states exist for all days.
  Within-window shape features per H >= 60 s: per-feature slope
  (second-half minus first-half mean) and last-30 s mean minus
  window mean, for flow24; per-feature AUC + day CI, same
  replication rule. Window means at 5 s are near-identical to
  30 s means and are not re-reported as a separate result.
- 1 s: recomputed from raw flow timestamps
  (`data/raw/CIC-IDS2018/*_TrafficForML_CICFlowMeter.csv`,
  Timestamp + Label columns only, corrected 12 h clock) for
  pre-onset and matched-control regions: per-second flow count
  summarised as window mean, max, last-10 s mean, and slope.
  AUC + day CI as above.
- Host/packet finer than 30 s is not possible from retained
  data: PCAPs were extract-process-discard and only 30 s
  aggregates survive. Re-downloading ~353 GiB for this test is
  out of scope; the bound is stated, not worked around.

## Label audit (one audit, no iteration)

Per attack day/episode, from raw flow CSVs and the 30 s streams:

- first attack-labelled flow timestamp vs the grid onset state;
  attack-flow count/ratio in the onset state and the following
  states (is the label transition sharp or a trickle?);
- activity ramp: mean flow_count (and host coverage where
  available) in [-300,-60), [-60,0), [0,60), [60,300) s relative
  to onset, vs matched controls;
- attack flow durations (label timestamp is flow start; long
  durations do not imply label lag, and this is checked, not
  assumed);
- first packet time is not retained in merged aggregates, so
  "first labelled flow vs first packet" is bounded by the 30 s
  host/packet coverage states, stated plainly.
- Corrected-onset rule, fixed now: corrected onset = start of
  the first state in [o-20, o) with flow_count above the day's
  benign median + 3*MAD sustained for 2 consecutive states, if
  any. If corrected onsets precede labelled onsets by >= 60 s
  for at least half of episodes, rerun the primary detectors
  (per-feature + ceiling probe) once against corrected onsets
  and report both. Otherwise no rerun.

## Decision rule and stop rule

- POSITIVE (gates W1): at some H >= 60 s, a detector's
  day-clustered 95% CI excludes 0.5 against primary matched
  controls, replicated in at least 2 families (per-feature:
  same-side point AUC in >= 2 families; ceiling probe: LOFO
  pooled CI excludes 0.5 with same-side point AUC in >= 2
  held-out families; V6: as per-feature, with at least one
  contributing family out-of-sample for E_dyn).
- NEGATIVE (G1 bounded): all CIs include 0.5, or signal only at
  H = 30 s, or signal only against secondary unmatched controls,
  or signal in a single family only. The bound is then: no
  precursor signal beyond matched activity was detected in
  flow/host/packet 30 s window summaries (plus 5 s/1 s flow
  shape) at H >= 60 s on train/validation families, at this
  episode count and day count. It does not prove no precursor
  exists in raw packets, other features, or unseen families.
- Stop: one resolution sweep + one label audit (+ the single
  corrected-onset rerun if triggered). No feature engineering
  iteration, no horizon fishing beyond {30,60,120,300}, no test
  access, no promotion. Results in ADR-0065 with tables;
  machine-readable output in `reports/precursor_*.json`.

## Consequences

Either outcome is recorded as-is. A positive gates a separately
predeclared W1; a negative closes the precursor direction at
this representation and the sustained-risk framing stands.
