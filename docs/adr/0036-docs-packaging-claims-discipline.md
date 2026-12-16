# ADR-0036: Documentation, packaging, and claims discipline (Phase 6)

Date: 2026-12-16
Status: Accepted (docs complete; nothing published or deployed)

## Decision
User documentation lives in-repo under `docs/` with an index
(`docs/README.md`): quickstart, operator/analyst/admin guides, API
reference with examples executed against the running server, OpenAPI
3.0.3 spec (30 paths, YAML-validated), model card, demo walkthrough,
release checklist, changelog, support/incident guide, pricing draft,
and sales one-pager.

Claims discipline is a release gate, not a style preference:
- Sustained-risk forecasting only. Onsets 0/5; no early-warning or
  lead-time claim anywhere in docs or sales material. The legacy API
  field name `early_warning` is documented as alert status derived
  from the 30s horizon, not as an early-warning capability.
- No generalisation claim: cross-dataset operating point does not
  transfer (ADR-0029); new networks need local labelled data.
- MITRE is candidate + abstention (ADR-0014), never a ticketed label.
- Degraded mode is labelled, never silent (ADR-0031).
- FPR≤5% is a validation alert-budget policy, not a guarantee
  (ADR-0020). Calibration is per-regime (ADR-0028).
- Pricing is a labelled draft with placeholder tiers; no market
  claims. Publishing, pricing, and go-live are owner decisions.

## Consequences
Every release runs the claims grep in the release checklist. Docs
examples must be re-executed when the API changes; the OpenAPI spec
is hand-maintained against `src/api/server.py` until generated.
