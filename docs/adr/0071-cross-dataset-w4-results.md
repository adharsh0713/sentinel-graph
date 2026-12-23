# ADR-0071: W4 cross-dataset generalisation — results

Date: 2026-12-23
Status: Accepted (results of ADR-0070 predeclared protocol;
CSE-CIC test sealed throughout; no promotion)

Report: `reports/cross_dataset_w4.json`.
Script: `scripts/cross_dataset_w4.py`.
Tests: `tests/test_cross_dataset_w4.py` (6 passed).

LODO both directions, SentinelNet 49-dim, 3 seeds, W3 recipe.
Direction A source = CSE-CIC train 5 days, eval CIC-DDoS2019
2 days. Direction B source = CIC-DDoS2019 2 days, eval CSE-CIC
train+val 7 days (curve eval fixed at val 2 days). Day-clustered
bootstrap CIs throughout (exact enumeration of day-count
compositions, the same distribution as the predeclared 10,000
draws without Monte Carlo error; see incidents).

## Identification bounds (read first)

External prevalence saturates (0.970/0.999, 29 benign h1
windows): every direction-A primary ROC/F1 rests on those 29
windows and F1 has a trivial alarm-all ceiling ~0.99. CSE val
days have max intensity ~0.01 (zero intensity>=0.5 windows):
direction-B curve intensity-surface cells above >0 are
undefined (null in report), and val attacks are quiet
(web/infiltration/bot regime), so the B curve eval set is
hard even in-domain (local reference below). External has
2 days: direction-A curve caps at k=1; k=2 leaves no held
eval day, k=5 does not exist. Those cells are bounds, not
interpolated.

## Direction A: CSE -> EXT

In-domain source OOF (leave-one-day-out, 5 train days):
ROC 0.828 [0.650, 0.951], F1@0.5 0.544, prevalence 0.172.
Per-day OOF ROC 0.65-0.98 (DDoS days weakest: 20 Feb 0.712,
21 Feb 0.650, F1 0.265/0.000).

Zero-shot (replicates W3 A1 exactly, same recipe):
ROC 0.660 [0.577, 0.821] (Nov 0.577 / Dec 0.821),
F1@0.5 = 0.000, alarm rate 0.000. Cross-fit alarm-rate
thresholds from CSE OOF (1%: 0.998, 5%: 0.976, 10%: 0.630)
all give realised alarm 0.000 and F1 0.000 [0, 0] on
external scores; matched-alarm oracle (non-deployable)
F1 @1/5/10% = 0.021/0.097/0.184. Cross-fit fixes in-sample
saturation (ADR-0061) but cannot fix this: target scores
never reach even the 10% OOF quantile. Score shift OOF vs
zero-shot: KS 0.567 pooled (Nov 0.684 / Dec 0.450), q90
shift -0.579, q95 shift -0.789 (source q95 0.976 vs target
0.187); median shift ~0. Feature KS (aggregate 24): median
0.365, max 0.680 (`byte_rate_mean`). Prevalence gap
0.172 -> 0.985 explains the F1 ceiling; score collapse
explains the dead operating point. They are separate
failures and both bind.

Intensity surface (zero-shot ROC): >0: 0.660 [0.577, 0.821];
>=0.1: 0.698; >=0.25: 0.704; >=0.5: 0.744 [0.690, 0.767]
(Nov 0.690 / Dec 0.767). Ranking sign does not flip across
the surface; it strengthens as the label becomes
better-identified. F1@0.5 = 0 at every cut.

Fine-tune curve A (eval = held external day(s)):

| k | ROC [day-CI] | F1@0.5 [day-CI] | Alarm | ΔROC vs k0 | ΔF1 vs k0 |
|---|---|---|---|---|---|
| 0 | 0.660 [0.577, 0.821] | 0.000 [0, 0] | 0.000 | — | — |
| 1 | 0.682 [0.597, 0.727] | 0.265 [0.153, 0.365] | 0.151 | -0.008 [-0.095, 0.022] | +0.262 [0.153, 0.365] |
| 2 | infeasible: no held external day | | | | |
| 5 | infeasible: only 2 external days exist | | | | |

k=1 per eval day: Dec ROC 0.727 F1 0.365; Nov ROC 0.597
F1 0.153. Intensity>=0.5 surface ROC at k=1: 0.727 pooled,
F1@0.5 0.425 — the gain is not an artefact of the saturated
label. Fine-tuning rescues the operating point, not ranking
(ΔROC CI includes 0), replicating W3 C1.

Verdict A per ADR-0070 table: **ranking transfers,
operating point does not** zero-shot; **few-day supported
at k=1** (ROC CI lower 0.597 > 0.5, F1 CI lower 0.153 > 0,
paired ΔF1 CI lower 0.153 > 0), bounded exactly as stated:
1 labelled external day, eval the other, prevalence-
saturated primary surface, F1 0.265 is partial rescue, not
a usable detector claim, and nothing is known about k>=2
in this direction because the days do not exist.

## Direction B: EXT -> CSE

In-domain source OOF (train 1 external day, eval other):
ROC 0.477 [0.477, 0.781] pooled (per-day 0.635/0.781; pooled
is dragged by cross-day score offset), F1@0.5 0.992 at alarm
1.000 — the alarm-all ceiling, not detection. External
training data teach "almost always attack" (prevalence
0.985, pos_weight clipped at 1).

Zero-shot (eval 7 CSE train+val days): ROC 0.621
[0.438, 0.781], F1@0.5 0.283, alarm rate 1.000, FPR 1.000.
Per-day ROC is wildly heterogeneous: 21 Feb (DDoS) 0.984,
16 Feb 0.923, 14 Feb 0.750, val 22/23 Feb 0.478/0.462,
20 Feb (DDoS) 0.433, 15 Feb (DoS) 0.286 (inverted). The
model ranks some CSE regimes well and others below chance;
the day-CI includes 0.5, so no ranking claim. Cross-fit
thresholds from external OOF are saturated (5%: 0.999):
realised alarm 0.012, F1 0.121, day-CI [0.000, 0.347]
includes 0; @1% alarm 0.000 F1 0.000; @10% F1 0.128
[0.000, 0.358]. Matched-alarm oracle F1 @5% = 0.242.
Score shift: pooled KS 0.189 but per-day KS 0.31-0.87
(16 Feb 0.867, 21 Feb 0.803); source and target scores are
both saturated near 1 (medians 0.996/0.995), so the pooled
KS understates day-level shift. Feature KS median 0.396,
max 0.735 (`ack_rate_max`). Prevalence gap reverses sign
vs direction A (0.985 -> 0.165) and the operating failure
reverses with it: alarm-all instead of alarm-none.

Intensity surface (zero-shot ROC, 7 days): >0: 0.621
[0.438, 0.781]; >=0.1: 0.632; >=0.25: 0.623; >=0.5: 0.662,
all CIs include 0.5 (day heterogeneity, not label cut, is
the binding uncertainty). F1@0.5 falls 0.283 -> 0.127 as
prevalence falls, the alarm-all signature.

Fine-tune curve B (adapt first-k chronological CSE train
days, eval val 22/23 Feb fixed; local reference train-5
from scratch: ROC 0.592 [0.523, 0.724], F1 0.219, alarm
0.182):

| k | ROC [day-CI] | F1@0.5 [day-CI] | Alarm | ΔROC vs k0 | ΔF1 vs k0 |
|---|---|---|---|---|---|
| 0 | 0.465 [0.462, 0.478] | 0.260 [0.214, 0.304] | 1.000 | — | — |
| 1 | 0.517 [0.477, 0.565] | 0.260 [0.214, 0.304] | 1.000 | +0.052 [0.015, 0.086] | 0.000 [0, 0] |
| 2 | 0.560 [0.502, 0.625] | 0.260 [0.214, 0.304] | 1.000 | +0.095 [0.040, 0.147] | 0.000 [0, 0] |
| 5 | 0.555 [0.521, 0.601] | 0.012 [0.000, 0.030] | 0.004 | +0.091 [0.059, 0.123] | -0.246 [-0.304, -0.183] |

Ranking on val improves monotonically-ish with adaptation
(ΔROC CI excludes 0 at every k; k=2/k=5 ROC CI lower bound
just above 0.5, approaching the local reference 0.592),
but the operating point never lands: k=1/k=2 still alarm
on everything (F1 = prevalence ceiling 0.260, ΔF1 = 0),
k=5 overshoots to alarm 0.004 and F1 0.012. No k satisfies
the few-day table (paired ΔF1 CI lower > 0 never holds).
Named confounds: source (external) normalisation kept
during fine-tune per ADR-0070, adaptation family
composition changes with k, val intensity surface
undefined above >0.

Verdict B: **zero-shot not supported; few-day not
supported at k in {1, 2, 5}** under the predeclared table.
Bound: external-trained ranking carries some signal into
CSE regimes resembling external DDoS (per-day ROC up to
0.98) and adaptation improves val ranking toward the
in-domain reference, but no tested amount of labelled CSE
days (up to all 5 train days) produces a supported
operating point on val from this initialisation. That is
a bound on this recipe (source normalisation, 5-epoch
fine-tune), not proof that no adaptation could.

## Overall W4 verdict

Per ADR-0070: claims are per direction and ADR-0029's
no-generalisation-claim stands unless both directions
support zero-shot. They do not. Supported, exactly:
direction-A ranking transfer (weak, saturation-bounded)
with 1-labelled-day operating-point rescue; direction-B
nothing beyond a bound. The asymmetry is the finding:
prevalence/score saturation flips sign with direction
(alarm-none CSE->EXT, alarm-all EXT->CSE), cross-fit
alarm-rate thresholds fix neither (target scores sit
entirely below the CSE OOF 10% quantile in A; external
OOF thresholds are themselves saturated in B), and
fine-tuning moves ranking and operating point on different
schedules. Deployment on a new network still requires
labelled local data (ADR-0029/0069 stand), now with the
curve quantified in both directions and its caps stated:
k<=1 measurable CSE->EXT, k<=5 measurable EXT->CSE with
no supported operating point. What would tighten the
bounds: external days with substantial benign periods
(direction A identification + k>=2), a CSE eval set with
high-intensity days held out (direction B surface), and a
pre-registered adaptation variant (target normalisation /
threshold-only adaptation) if B is ever reopened — not
tried here, per protocol.

Incidents: first full run SIGTERM-killed during Monte Carlo
bootstrap assembly and the /tmp score cache was cleared;
diagnosed as assembly cost (10,000-draw bootstrap over up
to 7 days x ~40 metric cells), fixed with exact day-count
composition enumeration (same bootstrap distribution), and
rerun arm-by-arm via the resumable cache to completion.
Direction-A numbers reproduce W3 A1/C1 exactly, confirming
the rerun is the same computation. No test data loaded,
no promotion, champion unchanged.
