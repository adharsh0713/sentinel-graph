# ADR-0018: Temporal GNN subset benchmark — gate verdict

Date: 2026-12-15
Status: Accepted (negative result; champion unchanged)

## Setup
Host-graph dataset from ADR-0017: 32 nodes (31 internal hosts + external
supernode), 18 node features/state, directed edges/state, 10-state
sequences. Model: GraphSAGE-style manual message passing per state,
sum+max pooling, GRU over states, 4 horizon heads. Train 14/15/16 Feb,
validation 22/23 Feb (thresholds under 5% FPR cap), test 28 Feb/1/2 Mar.
Champion LSTM scored on identical test windows (4,263).

## Result (reports/gnn_challenger.json)
GNN test F1 0.219/0.277/0.291/0.268 (30/60/120/300s), ROC-AUC
0.58–0.63, PR-AUC 0.40–0.50, FPR ~1–3%, onsets caught 0/5.
Champion on same windows: F1 0.697–0.714, ROC-AUC ~0.90, PR-AUC 0.82–0.84.

## Reading
- The subset graph does not earn promotion or a graph UI. Host coverage
  (~23 capture hosts/day of ~440) misses most attack participants on
  validation/test days; family-disjoint splits compound this.
- Signal exists in the subset (aggregate packet volume alone has
  label AUC 0.82–0.99 per day), so the representation is not empty;
  the model/coverage combination is insufficient.
- Full-coverage benchmark needs ~340 GiB compressed for the 8 selected
  days (~450 GiB for all 10 incl. RAR Tuesday), plus the state-ordering
  fix flagged in ADR-0017 before any retrain comparison is meaningful.

## Decision
Champion LSTM-10 remains production. GNN stays research/shadow.
Next step options for owner: (a) fix 12-hour state ordering + retrain
champion/challengers, (b) fund full-coverage PCAP extraction,
(c) own-formulation challenger on aggregate features.
