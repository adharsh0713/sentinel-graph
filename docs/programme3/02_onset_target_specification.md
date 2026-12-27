# Programme 3 Phase 1 — frozen primary onset target (R1-B)

## Decision

Primary definition = precursor-style episode onset, the only historical
definition isolating genuinely new episodes (postmortem label audit §3).
Chosen on ground-truth semantics, not model favourability: flow labels
give sharp episode starts (first attack flow inside onset bin, ADR-0065)
but no precursor annotation, so a clean benign run-up is required to
call an event "new". Implementation: `src/pipeline/onset.py`
(`detect_onsets`, `onset_in_horizon`), tested in
`tests/test_label_integrity.py`.

## Precise algorithm

1. Event: an attack episode within one capture day. Presence
   `a_t = 1[>=1 attack-labelled flow starts in 30 s bin B_t]`
   (left-closed bins, corrected clock, canonical UTC).
2. Onset bin t: `a_t=1` and previous 20 bins (10 min) all observed benign.
3. Merge/separation: gaps <20 benign bins merge into the same episode;
   a new onset requires 20 consecutive observed benign bins after the
   previous episode.
4. Simultaneous families: one network-level event; family set recorded
   as metadata. Family-specific onsets are secondary/sensitivity only.
5. Identity: source/destination association is not in the state contract;
   onset is network-scoped. Host-scoped onset is UNKNOWN/untestable now.
6. Binning: flow-start timestamp into 30 s bins; onset timing resolution
   is ±1 bin. Lead-time claims finer than 30 s are unsupported.
7. Missing observations: unobserved bins are neither benign nor attack;
   they reset the benign run and break onset eligibility. Empty bins in
   existing CSE artifacts are assumed zero-traffic (disclosed assumption;
   capture-alive is UNKNOWN for empty-heavy days).
8. Horizon labelling: onset-in-horizon for anchor t, horizon k bins:
   an onset bin in `(t, t+k]`, with inactive precondition satisfied at
   the onset by construction. Overlapping anchors share events; scoring
   is event-level, not per-anchor.
9. Day boundaries: no cross-day episodes; onset ineligible without 20
   prior observed benign bins that day.
10. Lead-time eligibility: prediction issued strictly before onset bin,
    from history with no attack in the inactive run-up; alert at/after
    onset is detection, not warning. Report event recall, lead-time
    distribution, false alarms per benign hour, placebo control.

## Distinct targets (never conflated)

- Sustained presence: `y_k = a_{t+k}` (point bin). Continuation-dominated.
- Future onset: frozen event definition above. Separate headline.
- Sensitivity only: next-bin `a_{t+1}(1-a_t)`, onset-vs-current
  `a_{t+k}(1-a_t)`, ProbGRU head definition, "caught at or before".

## Defensibility bound

Defensible as an event definition from flow labels (STRONGLY SUPPORTED).
Not defensible as attacker-action ground truth: labels name tool/family,
pre-onset benign-labelled recon/staging cannot be distinguished, first
packet time is unretained (UNKNOWN). Train+val yield 17 episodes;
event-level inference at that n is underpowered and placebo-gated.
