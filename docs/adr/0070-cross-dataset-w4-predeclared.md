# ADR-0070: W4 cross-dataset generalisation — predeclared protocol

Date: 2026-12-23
Status: Accepted (predeclared before any W4 run; W3 results
ADR-0069 and ADR-0029/0060/0061/0072/0073 are prior evidence,
no W4 score examined before this ADR)

## Context / governing rules

ADR-0029 (CIC-IDS2017): zero-shot ranking weak (ROC 0.61-0.64),
operating point does not transfer (FPR 17-27% vs 5% budget);
no generalisation claim; fine-tuning curve vs local labelled
days named as the remaining follow-up. ADR-0068/0069 (W3,
CIC-DDoS2019): schema/state parity PASS, A1 zero-shot ROC
0.660 [0.577, 0.821] day-CI, F1@0.5 = 0, alarm rate 0;
prevalence saturation (attack-state prevalence 0.970/0.999,
29 benign h1 windows total) makes the primary surface weakly
identified, intensity>=0.5 sensitivity ROC 0.690/0.767;
1-day fine-tune rescues operating point partly (F1 0.265),
not ranking. ADR-0060/0061: cross-fit (out-of-fold) alarm-rate
thresholds fix in-sample saturation where family shift allows.
ADR-0072/0073 (W5): unlabeled adaptive thresholds do not
transfer uniformly; not transferable without local labels at
fixed budgets.

W4 asks the leave-one-dataset-out (LODO) question both ways
between CSE-CIC-IDS2018 and CIC-DDoS2019, with cross-fit
alarm-rate thresholds and a few-day fine-tune curve, so the
claim (zero-shot, few-day, or bound) is decided per direction
on day-clustered CIs.

Governing: CSE-CIC test days sealed (never loaded; CSE pool is
train+val days only); day-clustered bootstrap CI is the
decision surface; negative result = a bound, reported as such;
never fake days, host identity, or coverage; no promotion,
no champion change; coordinator commits, W4 agent does not.

## Data (reuse, no re-download)

- CSE-CIC-IDS2018: train days Wed-14, Thu-15, Fri-16, Tue-20,
  Wed-21 Feb 2018; val days Thu-22, Fri-23 Feb 2018. Test days
  (28 Feb-02 Mar) sealed, not loaded. Arrays exactly as W3
  (`cse_arrays`: 24 aggregate + 24 host + mask = 49; full-
  coverage host where covered, DDoS train days train-mean
  imputed + mask 0). Val days are host-covered.
- CIC-DDoS2019: states already built in `data/external_ddos/`
  (2018-11-03: 998 states, prevalence 0.970; 2018-12-01: 960
  states, prevalence 0.999; parity PASS, ADR-0069). Reused
  as-is; re-download only if missing (it is not).
- Windows 10x49, horizons 1/2/4/10 steps, **h1 primary**,
  label = any attack flow in bin, intensity = attack-flow
  fraction (same contract both datasets).

Known identification bounds, stated ex ante:
- External prevalence saturation: 28 + 1 benign h1 windows.
  Primary ROC/F1 on external eval rest on 29 benign windows;
  F1 has a trivial alarm-all ceiling (~0.99). Intensity
  sensitivity surface (below) is the better-identified read
  and is reported beside every primary number, never instead
  of it silently.
- CSE val days (22/23 Feb) have max intensity ~0.01: zero
  intensity>=0.5 windows. Intensity-surface cells there are
  undefined (reported null), not zero.
- External has exactly 2 days. Adaptation curve in the
  CSE->EXT direction can only reach k=1 with a held-out
  external eval day; k=2 leaves no eval day and k=5 does not
  exist. Those cells are reported as infeasible bounds, not
  filled by episode splits pretending to be days. (Within-day
  episode splits are not used: adjacent episodes share the
  day's regime and benign support is 29 windows; they would
  manufacture precision the data do not contain.)

## Model / training recipe (fixed, W3-identical)

SentinelNet 49-dim, 3 seeds (42/1/7) ensemble mean probability,
20 epochs, final-epoch weights, no validation/test selection,
AdamW lr 1e-3 wd 1e-4, batch 256, pos_weight from train
(clipped [1,100] as W3), loss BCE + 2*L1 intensity,
normalisation from source train. Fine-tune: all parameters,
lr 3e-4, 5 epochs, pos_weight from adaptation days, source
normalisation kept (W3 C1 recipe). Determinism per W3
`seed_everything`. Host-semantics shift (flow-derived external
host block vs packet host block, coverage_ratio=1 by
construction) is a named confound in both directions, as in
ADR-0068; no aggregate-only arm in W4 (W3 A2 already bounds
that contrast in the CSE->EXT direction).

## Arms

Direction A, CSE -> EXT (source = CSE train 5 days):
- A-k0 zero-shot: train CSE train, eval both external days.
  (Replication of W3 A1 under W4 operating table; same recipe,
  scores recomputed, W3 numbers not copied.)
- A-k1: fine-tune on one external day, eval the other, both
  directions (W3 C1 analogue).
- A-k2, A-k5: infeasible (bound above), reported as such.

Direction B, EXT -> CSE (source = both external days):
- B-k0 zero-shot: train external 2 days, eval all 7 CSE
  train+val days (LODO primary for this direction). The
  val-2 subset of the same scores is the k=0 row of the
  curve (fixed eval set, below).
- B-k1/k2/k5: fine-tune the B-k0 models on the first k CSE
  train days in chronological order (k=1: 14 Feb; k=2:
  +15 Feb; k=5: all 5 train days), eval CSE val 2 days
  (22/23 Feb) — eval set fixed across k so the curve is
  like-for-like. Named confound: adaptation-day family
  composition changes with k (14 Feb brute-force/DoS-heavy,
  DDoS days enter only at k=5); the curve is "first-k
  chronological days", not a family-balanced dose.
- B-local reference: train CSE train 5 days from scratch,
  eval val 2 days (in-domain ceiling for the curve eval set;
  not a transfer arm).

In-domain references (operating table): source cross-fit OOF
scores (below) give each source's own held-day ROC/F1, the
gap denominator for its zero-shot target numbers. External
OOF (train 1 day, score other) doubles as the local-train
reference for direction A eval days (W3 C2 analogue).

## Cross-fit alarm-rate thresholds (ADR-0060 method)

Per source, leave-one-day-out inner CV: CSE source 5 folds
(train 4 days, score held day), external source 2 folds
(train 1 day, score other); 3 seeds each, ensemble mean.
OOF h1 scores pooled over source days; thresholds = OOF
quantiles at alarm rates alpha in {1%, 5%, 10%} (5% primary,
ADR-0058/0060 convention). Thresholds are source-only; applied
unchanged to zero-shot target scores. Reported per alpha:
threshold, realised target alarm rate, target F1 (per day,
pooled, day-bootstrap CI), FPR where benign support allows.
Also reported, labelled non-deployable diagnostics only:
matched-alarm oracle F1 on target (target-score quantile at
same alpha; ADR-0059) separating ranking failure from
threshold failure, and fixed F1@0.5 / alarm@0.5 (ADR-0052).
No threshold is selected on target data; alpha=5% is primary
before seeing results.

## Operating table + shift diagnostics (per direction pair)

Per direction: source OOF vs target zero-shot ROC, F1@0.5,
F1@cross-fit 1/5/10%, realised alarm, prevalence, benign
windows, per day and pooled, day-bootstrap 95% CIs
(10,000 draws, seed 0, resample eval days, pooled metric;
2-day CIs are coarse bounds by construction).
Shift explanation, reported regardless of outcome:
- Prevalence per day both datasets (primary label and
  intensity>=0.5).
- Score KS statistic + median/q90 shift, source OOF vs target
  zero-shot scores, pooled and per target day (ADR-0061/0073
  convention).
- Feature KS (aggregate 24, pooled states source vs target):
  median and max KS with the argmax feature named. Descriptive
  only; no feature selection from it.

## Intensity sensitivity surface (identification bound)

For every arm's eval scores: ROC, F1@0.5, prevalence against
relabeled targets intensity > 0 (primary), >= 0.1, >= 0.25,
>= 0.5, per eval day and pooled with day-bootstrap CI for ROC.
Undefined cells (single-class relabel, e.g. CSE val at
>=0.5) reported null with the positive count. The surface
shows how much of each verdict survives the saturation bound;
it does not override the primary decision surface, but a
claim whose sign flips across the surface must be stated as
surface-dependent in ADR-0071.

## Fine-tune curve (deliverable regardless of verdict)

Rows k in {0, 1, 2, 5} per direction (infeasible cells marked,
not interpolated): ROC and F1@0.5 pooled + per eval day +
day-bootstrap CI, alarm rate, paired day-bootstrap delta vs
k=0 on matched eval days (A: both external days; B: val 2
days). Curve is reported even if every claim fails.

## Decision table (per direction, fixed now)

- **Zero-shot supported**: ROC day-CI lower bound > 0.5 AND
  F1@cross-fit-5% day-CI lower bound > 0 AND realised alarm
  @cross-fit-5% in [0.5%, 25%] (not collapsed, not saturated).
  Ranking-only transfer (ROC passes, operating fails) is
  named as such, not upgraded.
- **Few-day supported**: smallest feasible k >= 1 with ROC
  day-CI lower > 0.5 AND F1@0.5 day-CI lower > 0 AND paired
  delta-F1 vs k=0 day-CI lower > 0. Claim states that k and
  the adaptation-day composition; no extrapolation beyond
  feasible k.
- **Bound**: otherwise. Report the tightest supported bound
  (e.g. ranking transfers but operating point needs >1
  labelled day; or curve capped at k=1 by 2 external days)
  and what data would resolve it.
Claims are per direction; one direction passing does not
license a general "cross-dataset generalisation" claim, and
ADR-0029's no-generalisation-claim stands unless both
directions support zero-shot under the table above.

Outputs: `scripts/cross_dataset_w4.py`,
`reports/cross_dataset_w4.json`,
`tests/test_cross_dataset_w4.py`, ADR-0071 results.
Score cache for resumability lives in /tmp only (not repo
state). Coordinator commits; W4 agent does not git add/commit.
