# ADR-0019: 12-hour timestamp ordering fix + full retrain

Date: 2026-12-16
Status: Accepted (owner approved option (a) 2026-12-16)

## The flaw, verified
Every processed-CSV day file contains only hours 01–12, never 13–23.
Capture ran ~08:00–19:59 AST; the CSVs record afternoon/evening on a
12-hour clock, so 01:00–07:59 is really 13:00–19:59 and 08:00–12:59 is
morning/noon (PCAP epoch alignment, ADR-0017). The old state grid ordered
afternoon before morning, with false empty 06:00–07:59 bins between them.

Fix: `correct_cic_12h_timestamps` in the canonical pipeline shifts hours
01–07 by +12h (config `timestamp_12h_correction: true`, unit-tested).
Applied to state building, family-label bins (cache invalidated), and
host-graph alignment (PCAP epoch→AST now matches the corrected grid
directly, no wrap). Legacy `src/cleaning|dataset|windowing` scripts are
not on any canonical path and were left as historical record.
Old checkpoint/metrics/samples backed up outside the repo before overwrite.

## Dataset deltas (same 5/2/3 splits, same protocol)
- Sequences 13,822 → 10,381 (false empty bins gone; most days now span
  ~08:20–17:45, Tuesday-20 the full 08:00–19:59).
- Test h1 prevalence 0.291 → 0.386; test onsets unchanged at 5.
- Split audit passes; every day in exactly one split.

## Corrected champion LSTM-10 (identical hyperparams/seed/threshold rule)
Aggregate test F1 **0.238 / 0.258 / 0.203 / 0.311** (30/60/120/300s),
FPR 0.5–1.1%, ROC-AUC ~0.81, PR-AUC 0.76–0.79, intensity MAE ~0.175.
Old (scrambled) headline was F1 0.709/0.714/0.711/0.697 — that number is
retired; it was measured on a mis-ordered grid with ~3,400 extra
empty-bin benign windows. Per-day F1 (30/60/120/300s): 28 Feb
0.015/0.007/0.015/0.015, 1 Mar infiltration 0.006/0.000/0.000/0.000,
2 Mar botnet 0.395/0.427/0.341/0.503. Persistence baseline on corrected
test: F1 0.996/0.992/0.984/0.960. Onsets caught 0/5; risk at onsets
~0.25–0.37, below the 0.57 threshold.

Reading: validation (web-attack days) is near-random for this model
(val ROC-AUC ~0.47–0.50 old and new), so the FPR-capped threshold lands
at 0.56–0.66 and recall collapses. Ranking signal exists (test ROC
0.81, botnet ROC 0.97) but the threshold rule + validation regime do
not transfer. This is a threshold/calibration failure, exposed — not
caused — by the ordering fix.

## Challengers on corrected data (mean test F1)
LSTM 5/10/20/30 = 0.442/**0.253**/0.631/0.652;
GRU 5/10/20/30 = 0.667/**0.670**/0.666/0.671.
GRU is stable across lengths and now beats every LSTM; LSTM training is
unstable at short lengths under this protocol. Per-day, even GRU-10
scores F1 0.000 on 28 Feb and 1 Mar at 60s (botnet 0.965) — aggregate
is one loud day. **No promotion without owner approval**: GRU-10 is the
evidence-backed candidate; corrected LSTM-10 remains the shipped
checkpoint until the owner decides.

## Calibration + lead time (corrected champion)
Raw test ECE 0.114–0.143, Brier 0.172–0.188 (was ECE 0.033–0.069).
Temperature scaling from validation is mixed (helps 60/300s, hurts
30/120s) — still not shipped. Lead time still **0/5 onsets**; alert
episodes 21, false 3 (was 55/20). Sustained-risk language stands.

## Family classifier / MITRE
Retrained on corrected bins: infiltration and botnet precision/recall
still 0.0 on test (family-disjoint chronological split). MITRE
assignment stays off; candidate + abstention only (ADR-0014 stands).

## Host graph / GNN (corrected alignment, same subset coverage)
Alignment correlation per day is now 0.45–0.55 where subset hosts carry
the volume signal, ~0.00 on 23 Feb/2 Mar where attack volume sits on
hosts outside the subset. The old 0.93–0.97 was inflated by ~240 shared
empty bins; shift search confirms offset 0 is correct. Temporal GNN
subset test F1 0.207/0.190/0.193/0.184, ROC 0.74–0.75, PR-AUC
0.66–0.70, onsets 0/5 — gate still not passed (ADR-0018 stands),
though ranking improved vs the scrambled run (ROC 0.58–0.63).

## Full-coverage PCAP without 340 GiB of disk
Extract-process-discard streaming (`scripts/pcap_stream_aggregate.py`):
range-fetch one entry → decompress to temp → build per-state aggregates
→ delete raw → keep aggregates only. Proven on Wednesday-21 entries
(new downloads ~82 MB, cap was 5 GiB): median-size entry 70 MiB
compressed, 200,794 packets, 19.8 s end-to-end (3.5 MiB/s, ~10k pkt/s),
raw deleted, 0.2 MB aggregates retained; 6 smallest entries likewise.
Peak disk = largest single entry uncompressed (max 17.0 GiB in the
inventory) + aggregates — fits the ~139 GiB free disk with room to
spare. Full 8-day coverage (~340 GiB compressed) extrapolates to
~27 hours single-stream at the measured rate; parallel entry streams
cut wall time, bandwidth is the floor. Sampled-host tier (ADR-0017)
remains the fallback. The 340 GiB was NOT downloaded in this run.

## Decisions needed from owner
1. Promote GRU-10 to champion, or first investigate LSTM instability /
   threshold rule (validation regime is the deeper problem)?
2. Close issues #1/#7 as done-with-findings or keep open?
3. Fund the ~27h streaming full-coverage PCAP run, or stay subset?
