# Support and Incident Guide — SentinelGraph

For whoever operates a SentinelGraph deployment. Mechanics live in
`docs/deployment.md`; model behaviour and limits in `docs/model-card.md`.
Fill in the contact placeholders before go-live (release checklist item);
until then this guide describes process, not a staffed service. No response
times are promised here — support hours and SLAs are owner decisions
(see `docs/pricing-packaging-draft.md`).

## Contacts (fill in before go-live)

| Role | Name | Contact | Backup |
|---|---|---|---|
| Owner / approver | __________ | __________ | __________ |
| Operator on call | __________ | __________ | __________ |
| Customer contact | __________ | __________ | __________ |
| Hosting / domain provider | __________ | __________ | __________ |

## Severity guide

| Severity | Meaning | Examples |
|---|---|---|
| SEV-1 | Service down or unsafe | Readiness red, 5xx storm, auth bypass suspected, wrong tenant data visible |
| SEV-2 | Degraded or untrustworthy output | Degraded rate >50% (host stream missing), alert-rate drift, shadow disagreement, champion integrity failure |
| SEV-3 | Localised issue | One tenant key failing, console glitch, single false alert under investigation |
| SEV-4 | Question / request | Threshold explanation, report request, feature ask |

A model-quality complaint (false positive/negative) is normally SEV-3/4
unless it indicates drift or a broken stream (SEV-2). SentinelGraph is a
forecasting layer beside the customer's IDS/SIEM; its outage must never be
treated as loss of detection — say so to the customer, and make sure their
IDS/SIEM path does not depend on it.

## First checks (any incident)

1. `GET /health/live` (process up?), `GET /health/ready` (model loaded,
   auth mode, TLS), `GET /ops/metrics` (request counts by
   endpoint/status/tenant, latency, alert/degraded rates, 30 s risk
   distribution, shadow agreement, live-session lag, model version, uptime).
2. Structured JSON logs on stderr; per-tenant audit JSONL under
   `logs/<tenant_id>/`.
3. Confirm which champion is serving and that it is the expected version;
   `python scripts/model_registry.py verify` for artifact integrity.
4. Note the time window, tenant(s), and model version before changing
   anything — you will need them for the post-incident note.

Alert rules already defined (ADR-0035): page on 5xx error rate >5%
(n≥20) and readiness red; ticket on degraded rate >50% (n≥20 forecasts),
alert-rate drift >0.25 vs the 0.20 reference (n≥50), shadow alert
agreement <80% (n≥20).

## Playbooks

### Readiness red / service down (SEV-1)
- Read JSON startup/config errors first; production mode is fail-closed, so
  a missing tenant store or TLS config refuses to start by design — fix the
  config, do not downgrade to demo mode to "get it up".
- Verify champion integrity (`scripts/model_registry.py verify`); if a
  member hash mismatches, restore from backup, do not serve the artifact.
- Roll back the deployment (previous image tag) or, for a model-only
  problem, registry rollback / `SENTINEL_MODEL=lstm`. Announce before and
  after; record versions.

### Degraded-rate spike (SEV-2)
- Means forecasts are running aggregate-only: host stream missing or
  imputed. Check live-session status/lag in `/ops/metrics`, then the
  packet/Zeek/CIC adapter and capture access (privileges, mirror port).
- Tell affected tenants output is degraded and quiet-attack signal is
  weaker until the host stream returns. Do not quote full-model metrics
  for degraded periods.

### Alert-rate drift / alert flood (SEV-2)
- Treat as possible regime shift, not a tuning opportunity. The
  alert-budget thresholds do not transfer across regimes (zero-shot FPR
  reached 27% cross-dataset, ADR-0029).
- Check: traffic change on the network, capture/coverage change, new
  tenant or host range, recent model/threshold change, shadow agreement.
- Do **not** retune thresholds on live labels ad hoc. Any threshold or
  calibration change needs labelled local data and a declared protocol,
  owner-approved, recorded as an ADR/manifest change.
- If operators are flooded, agree a temporary operational mitigation with
  the customer (e.g. raise the notification bar in their SIEM, pause
  paging on SentinelGraph alerts) while keeping forecasts and audit logs
  running for evidence.

### Suspected missed attack / false negative (SEV-3, or SEV-2 if systemic)
- Collect: timestamp, tenant, model version, degraded or full mode, the
  input sequence if available, forecast output, and what the IDS/SIEM saw.
- Check the known limits first (model card): quiet attacks (quiet-day h1
  F1 0.213) and onsets (0/5) are expected weak spots, not malfunctions.
  Say this plainly; do not promise a fix that evidence does not support.
- If scores look wrong for the input (e.g. stream misalignment, coverage
  mask stuck at 0, stale live session), treat as SEV-2 pipeline bug.

### Auth failures / key problems (SEV-3; SEV-1 if bypass suspected)
- Keys are shown once and stored hashed; a lost key is revoked and
  reissued via the admin API/CLI, never recovered.
- Check role (viewer/operator/admin), tenant quota/rate limit, and clock/
  TLS issues before assuming compromise.
- Suspected compromise: revoke the key immediately, review that tenant's
  audit log, rotate related keys, inform the owner and customer contact.

### Shadow disagreement (SEV-2 ticket)
- Shadow never affects forecasts or alerts; disagreement <80% agreement is
  a signal to investigate the challenger or regime change before any
  promotion discussion. Promotion stays gated and owner-decided.

### Backup / restore
```bash
python scripts/backup_restore.py backup
python scripts/backup_restore.py verify <archive>
python scripts/backup_restore.py restore <archive> --target DIR [--force]
```
Covers tenants, registry, champion, logs, reports; excludes raw data and
TLS keys (restore keys from the secret store). Retention: 7 daily +
4 weekly, one copy off-host; restore drill quarterly and after registry
format changes.

## Handling customer data in support

- Ask for the minimum needed: timestamps, tenant, model version, forecast
  output, and (only if necessary) the aggregate/host feature sequence.
  Raw packet captures stay on the customer network unless the owner
  explicitly agrees otherwise in writing.
- Audit logs may reveal network behaviour; treat them as customer-confidential,
  share only with the named customer contact, and follow the retention terms
  agreed at go-live.

## Communication templates

**Initial acknowledgement**
> We are investigating [symptom] affecting [tenant/service] since
> [time, timezone]. Current status: [down / degraded / under investigation].
> Your IDS/SIEM detection is unaffected; SentinelGraph forecasts are
> [paused / running degraded / running normally]. Next update by [time].

**Resolution**
> [Symptom] is resolved as of [time]. Cause: [plain-language cause].
> Impact window: [start–end]; forecasts in that window were
> [absent / degraded / unaffected]. Follow-ups: [actions, owners, dates].

Do not include claims beyond the model card in customer communication
(no early-warning or generalisation language, even when apologising).

## Post-incident note (within ____ business days — owner to set)

- Timeline, detection source (alert rule, customer, operator), impact
  window and tenants, root cause, mitigation, rollback if any.
- Whether model limits (quiet/onset/calibration/transfer) were a factor,
  stated against the model card numbers.
- Actions with owners and dates; ADR if a model/threshold/process decision
  changed; CHANGELOG entry if behaviour changed.
