# Pricing and Packaging — DRAFT

> **DRAFT — owner decision required. Do not send to customers.**
> Every price, limit, and term below is a blank or an explicitly labelled
> placeholder for the owner to decide. Nothing here is a market claim, a
> quote, or a commitment. No competitor or market research backs any number
> in this draft, because none has been done yet.

## What would actually be sold (decide first)

The repository is MIT-licensed. The owner must decide what a paid offer
consists of, since the code itself is open:

- [ ] Hosted/managed deployment (we run it; customer sends features)
- [ ] Supported self-hosted deployment (customer runs it; we support it)
- [ ] Calibration/onboarding service (shadow pilot, local labelled data,
      threshold/calibration setting under a declared protocol)
- [ ] Support contract (hours, response targets — see support guide)
- [ ] Training / evaluation-discipline consulting
- [ ] Nothing yet — release is non-commercial / portfolio / research

Note the product truth that shapes packaging: zero-shot deployment does not
transfer (ADR-0029). Any tier that implies "switch it on and alerts are
meaningful on your network" without a local-data calibration period would
mis-sell the model. The pilot/calibration step is part of the product, not
an optional extra.

## Proposed tier structure (limits and prices are blanks)

Tiering axes proposed: number of tenants, monitored hosts (or capture
points), forecast volume, deployment model, support level. Owner to pick
which axes are metered and how they are measured (the app already enforces
per-tenant rate limits and daily forecast quotas).

| | Pilot | Team | Enterprise / Managed |
|---|---|---|---|
| Purpose | Shadow-mode evaluation + local calibration | Operational use, one organisation | Multi-tenant / managed operation |
| Tenants | ____ | ____ | ____ |
| Monitored hosts / capture points | ____ | ____ | ____ |
| Forecast quota | ____ /day | ____ /day | ____ /day |
| Deployment | ____ (self-hosted / hosted) | ____ | ____ |
| Host stream required | Recommended; degraded mode labelled | ____ | ____ |
| Calibration onboarding | Included: ____ labelled days, threshold setting | ____ | ____ |
| Model updates | ____ | ____ (shadow + gated promotion) | ____ |
| Support | ____ (channel, hours) | ____ | ____ |
| Audit-log retention | ____ | ____ | ____ |
| Price | ____ per ____ | ____ per ____ | ____ per ____ |
| Billing currency / taxes | ____ | ____ | ____ |

Illustrative placeholders only (not researched, not to be quoted): if the
owner wants a starting point for discussion, pencil in ranges such as
Pilot "free / nominal", Team "____–____ per month", Enterprise "custom" —
then replace with decided numbers before any external use.

## Included / excluded (draft, owner to confirm)

Included in every paid tier (proposed):
- Champion model as documented in `docs/model-card.md`, with registry,
  shadow evaluation, and audited rollback for updates.
- Honest limits documentation and a claims-audited description of what the
  model does (sustained-risk forecasting; no early-warning claim).
- Security baseline: tenancy, RBAC, TLS, per-tenant audit logs.

Explicitly excluded unless separately agreed:
- Detection/prevention guarantees; SentinelGraph sits beside the customer's
  IDS/SIEM and does not replace it.
- Attack-family/MITRE attribution beyond candidate-plus-abstention.
- Capture infrastructure on the customer network (mirror ports, sensors,
  privileges) and the customer's IDS/SIEM licensing.
- 24×7 staffed response, unless a support tier explicitly staffs it.
- Retraining on customer data beyond the agreed calibration scope, and any
  use of customer data for other customers.

## Cost drivers to price against (internal)

- Compute: ~200 ms median CPU per forecast (5-member ensemble with
  attributions); quota × latency sets instance size. Hosting cost per tier:
  ____.
- Onboarding labour: shadow pilot, label collection support, threshold/
  calibration protocol, go-live checklist. Estimated hours: ____.
- Support labour: incident handling per `docs/support-incident-guide.md`.
  Expected tickets/month at each tier: ____ (unknown until piloted).
- Model maintenance: challenger evaluation through the registry gate,
  claims audit per release. Cadence: ____.

## Decisions the owner must make

1. Commercial or not, and what exactly is sold given the MIT licence.
2. Currency, price points, billing period, taxes, payment method.
3. Metering axes and tier limits (tenants / hosts / forecast quota).
4. Pilot terms: duration, success criteria agreed with the customer in
   advance (e.g. alert budget on local labels), conversion path.
5. Support hours, response targets, and who staffs them.
6. Data terms: what traffic-derived data leaves the customer network,
   retention, deletion, and whether customer data may be used for model
   improvement.
7. Contract basics: liability limits (especially: no detection guarantee),
   termination, refund/cancellation, governing law/jurisdiction.
8. Discounts (education/research), if any, and who approves them.

## Guardrails for any future pricing page

- No invented market claims, customer counts, savings figures, or
  comparisons with named competitors without sourced evidence.
- Limitations (onsets 0/5, quiet-day performance, local calibration
  requirement) visible wherever performance is mentioned — see
  `docs/sales-one-pager.md` for the approved framing.
- Prices shown only once decided; "contact us" is preferable to a
  placeholder number.
