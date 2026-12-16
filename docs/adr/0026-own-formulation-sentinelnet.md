# ADR-0026: Own formulation — SentinelNet dual-stream delta-attention

Date: 2026-12-16
Status: Accepted (findings; no promotion/swap, owner decides champion)

Method: `scripts/programme_gru_host_own.py C`, report
`reports/own_formulation.json`. Locked protocol, aggregate+host 30s×10,
5 seeds, val FPR≤5% thresholds, 57,480 parameters.

## Formulation

Input window X ∈ R^(10×49), split aggregate A ∈ R^(10×24) and host
H ∈ R^(10×25). Each stream is delta-augmented, Δx_t = x_t − x_{t−1}
(Δx_1 = 0), projected to d=48, encoded by a GRU (hidden 64):
U = GRU(W_a[A, ΔA]), V = GRU(W_h[H, ΔH]). Fused steps Z_t = [U_t; V_t]
are pooled by learned-query attention,
α_t = softmax(q·Z_t/√128), z = Σ_t α_t Z_t, then an MLP fusion and
separate risk/intensity heads per horizon (30/60/120/300s). Loss is
class-weighted BCE + 2·L1 intensity, with onset weighting
w = 1 + 4·1[last state benign ∧ horizon target attack] per horizon.
Designed against ADR-0020/0023 failures: delta channels expose change
that volume aggregates drown, dual streams stop host signal being
swamped by aggregate scale, attention replaces last-step readout,
onset weighting counters sustained-window dominance.

## Results (5-seed ensembles; seed F1 mean±sd in report)

| Variant | Ens F1 | ROC | PR | Val ROC | Quiet h1 | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|---|
| SentinelNet full | 0.700 | 0.839 | 0.832 | 0.616 | 0.203 | 0.149 | 17 | 0/5 |
| − delta | 0.681 | 0.834 | 0.829 | 0.629 | 0.100 | 0.142 | 14 | 0/5 |
| − attention | **0.708** | 0.819 | 0.819 | 0.590 | 0.204 | 0.140 | 38 | 0/5 |
| − onset weight | 0.707 | 0.832 | 0.833 | 0.597 | 0.213 | 0.143 | 16 | 0/5 |
| single stream | 0.671 | **0.846** | **0.840** | 0.610 | **0.268** | **0.098** | 39 | 0/5 |

Seed-level F1 remains unstable for every variant (sd 0.19–0.28);
ensembling is mandatory, as with GRU+host. Per-day h1 full model:
28 Feb 0.221, 1 Mar 0.184, 2 Mar 0.962.

## Component verdicts

- **Delta channels: keep.** Removing them halves quiet F1 (0.203→0.100).
- **Attention: keep for operations.** Removing it gains +0.008 F1 but
  doubles alert episodes (17→38); attention is an episode-control
  mechanism, not an accuracy one.
- **Onset weighting: drop.** No onset gain (0/5, trajectory still jumps
  only after onset), slightly worse F1/quiet than without. Onset
  failure is representational/coverage, not loss weighting — consistent
  with ADR-0023/0024.
- **Dual stream: keep for operating point.** Single stream ranks best
  (ROC 0.846, quiet 0.268, ECE 0.098) but F1 0.671 with 39 episodes;
  dual stream trades ranking for threshold transfer.

## Decision matrix (programme end, ensembles unless noted)

| Model | F1 | ROC | Val ROC | Quiet | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|
| GRU aggregate ens | 0.669 | 0.796 | 0.457 | 0.000 | 0.037 | 5 | 0/5 |
| GRU +host ens | 0.687 | 0.816 | 0.569 | 0.221 | 0.149 | 40 | 0/5 |
| LSTM-30 ens (ADR-0022) | 0.661 | 0.838 | 0.551 | 0.000 | 0.091 | 1 | 0/5 |
| TCN-10 (ADR-0022) | 0.660 | 0.789 | 0.478 | 0.075 | 0.091 | 41 | 0/5 |
| GNN subset ens | 0.161 | 0.709 | 0.535 | 0.265 | 0.254 | 38 | 0/5 |
| SentinelNet full ens | **0.700** | 0.839 | **0.616** | 0.203 | 0.149 | 17 | 0/5 |
| SentinelNet −onset-w ens | 0.707 | 0.832 | 0.597 | 0.213 | 0.143 | 16 | 0/5 |

## Recommendation

SentinelNet (full, or −onset-weight variant) is the strongest
operating-point candidate: best F1, best validation ranking, quiet
signal retained, episodes controlled. It does not solve onsets or
calibration (ECE 0.14–0.15, host-arm disease), and it depends on PCAP
subset host features with coverage caveats. Champion decision is the
owner's; no swap made. Remaining before a best-model claim:
cross-dataset validation (R5), full-coverage host/GNN streaming,
predeclared coverage-feature ablation retest (ADR-0025), calibration
regime work. Early-warning language remains unsupported.
