# SentinelGraph documentation

Sustained attack-risk forecasting beside your IDS/SIEM. Onsets caught
0/5 in test: this is not proven early warning, and the operating point
does not generalise zero-shot to a new network (see model card).

## Start here
- [Quickstart](quickstart.md) — demo in ~5 minutes, no dataset download
- [Demo walkthrough](demo-walkthrough.md) — samples with expected outputs
- [Model card](model-card.md) — champion, metrics, limitations, intended use

## Guides by role
- [Operator guide](operator-guide.md) — tenants, keys, roles, live ingestion (packet/Zeek/CIC), host-scope CIDRs, TLS
- [Analyst guide](analyst-guide.md) — reading forecasts, degraded mode, MITRE abstention, alert episodes, calibration caveats
- [Admin guide](admin-guide.md) — registry, shadow, promotion gate, rollback, backup/restore, monitoring, upgrade
- [Deployment](deployment.md) — Docker/compose/systemd runbook, go-live decisions
- [Support & incident guide](support-incident-guide.md)

## Reference
- [API reference](api-reference.md) — every endpoint, auth/role, verified examples
- [OpenAPI spec](openapi.yaml) — OpenAPI 3.0.3, 30 paths
- [Architecture decisions](adr/README.md) — ADR-0001…0036
- [Application plan](application-plan.md) · [Frontend spec](frontend-spec.md)

## Release & packaging
- [Release checklist](release-checklist.md) · [Changelog](../CHANGELOG.md)
- [Pricing/packaging draft](pricing-packaging-draft.md) — DRAFT, owner decision
- [Sales one-pager](sales-one-pager.md) — honest positioning, limitations visible
