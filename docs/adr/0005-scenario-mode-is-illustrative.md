# ADR-0005: Scenario Mode is illustrative; Live Mode is real inference only

Date: 2026-11-13 (recorded retroactively 2026-12-15)
Status: Superseded by ADR-0010 (2026-12-15)

## Context
The dashboard has two modes. Scenario Mode replays four predefined stories
(botnet, web, SSH, benign) with hardcoded risk values, MITRE labels, and
topology. Live Backend mode uploads a prepared 10x24 state CSV and runs the
real checkpoint.

## Decision
The two modes must never blur. Scenario Mode is labelled illustrative and is
never evidence of model performance. Live Mode shows only what the model
actually computed: per-horizon risk vs its real threshold, intensity,
gradient-times-input attributions, latest-state summary. No invented
topology, duplicate model scores, or fixed attribution percentages in Live
Mode (these were removed in the 2026-11-13 dashboard correction).

## Alternatives considered
- Presenting scenarios as model output: rejected outright.
- Dropping Scenario Mode: kept for teaching/demo narrative, clearly fenced.

## Consequences
Any frontend redo (ADR-0008) must preserve this fence in the UI itself, not
just in docs. Demo samples must be real prepared-state CSVs with known
expected outputs.
