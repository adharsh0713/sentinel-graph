# Release Checklist — SentinelGraph

Use for every release candidate and for first go-live. Nothing ships on a
partial pass: unchecked boxes are either completed, or explicitly waived in
writing by the owner with the risk recorded. Model claims are governed by
`docs/model-card.md`; deployment mechanics by `docs/deployment.md`.

Release: ____________  Date: ____________  Owner approver: ____________
Commit / image tag: ____________  Champion version: ____________

## 1. Claims audit (do this first, on the exact release text)

- [ ] README, console copy, model card, sales one-pager, demo script, and
      any announcement reviewed against `docs/model-card.md`.
- [ ] No early-warning / lead-time / "predicts attacks before they happen"
      language anywhere. Supported claim only: sustained-risk forecasting
      over the next 30–300 s; onsets 0/5 stated wherever onset performance
      could be inferred.
- [ ] No generalisation claim: cross-dataset failure (ADR-0029, FPR 17–27%
      zero-shot) and "new network needs labelled local data" stated
      wherever deployment on a customer's network is described.
- [ ] Every metric traceable to `models/champion/manifest.json` or a cited
      ADR; per-day and quiet-day numbers present next to any headline F1;
      no pre-ADR-0019 (scrambled-timestamp) numbers anywhere.
- [ ] Calibration described as raw scores with per-regime ECE (~0.14), not
      as calibrated probabilities.
- [ ] Degraded (aggregate-only) mode labelled in UI/API and in docs; no
      full-model performance implied for degraded output.
- [ ] MITRE output described as candidate-plus-abstention only; no
      attack-family prediction claimed.
- [ ] Pricing material, if any leaves the building, is the owner-approved
      version — `docs/pricing-packaging-draft.md` is a draft with blanks
      and must not be sent as-is.
- [ ] Grep pass over shipped docs/UI strings for banned phrasing, e.g.
      `early.warning|before (the|an) attack|prevents|stops attacks|guarantee`
      and each hit manually cleared.

## 2. Code and tests

- [ ] Full test suite green: `python -m pytest tests -q`
      (record count and duration; investigate any skip).
- [ ] Frontend builds clean: `npm --prefix frontend install && npm --prefix frontend run build`.
- [ ] Champion serving tested in both modes (full aggregate+host, degraded
      aggregate-only) and rollback tested (`SENTINEL_MODEL=lstm` and/or
      registry rollback) on the release build.
- [ ] Registry integrity verified: `python scripts/model_registry.py verify`;
      champion manifest hashes match shipped artifacts.
- [ ] No secrets in repo or image (`.env`, tenant keys, TLS keys, tokens);
      `deploy/.env.example` contains placeholders only.
- [ ] Dependencies pinned (`requirements-lock.txt`); image is the non-root
      pinned build from `docs/deployment.md`.
- [ ] CHANGELOG.md updated for this release; version/tag decided by owner.

## 3. Live-ingestion parity (ADR-0032)

- [ ] Parity proof re-run or confirmed still valid for this build: flow
      path exact, host path exact in combined/scoped deployment,
      packet-only aggregate parity coverage-bound and labelled as such.
- [ ] Capture privileges / mirror-port requirements confirmed for the
      target network; degraded indicator visible when host stream absent.
- [ ] Live session lifecycle exercised end to end (start, ingest, replay,
      stop, status, forecast) against recorded data.

## 4. Security and tenancy (ADR-0034)

- [ ] Production mode fail-closed verified: `SENTINEL_ENV=production`
      refuses to start without tenant keys and TLS (in-process cert/key or
      `SENTINEL_BEHIND_TLS_PROXY=1`); legacy token refused in production.
- [ ] Demo mode unreachable in production (no unauthenticated surface);
      demo remains localhost-only and labelled.
- [ ] Tenants and per-tenant API keys provisioned; keys shown once, stored
      hashed; roles (viewer/operator/admin) assigned least-privilege.
- [ ] Rate limits and daily forecast quotas set per tenant; audit logs
      writing per tenant under `logs/<tenant_id>/`.
- [ ] TLS certificate valid for the go-live domain (or reverse-proxy TLS
      with HSTS); plain HTTP not exposed beyond localhost.

## 5. Monitoring and operations (ADR-0035)

- [ ] `/health/live`, `/health/ready`, `/ops/metrics` responding; readiness
      reflects model loaded, auth mode, TLS.
- [ ] Alert rules wired to a human: page on 5xx error rate >5% and
      readiness red; ticket on degraded rate >50%, alert-rate drift >0.25
      vs 0.20 reference, shadow agreement <80% (thresholds in
      `docs/deployment.md`).
- [ ] Structured JSON logs collected; log retention decided.
- [ ] `docs/support-incident-guide.md` escalation contacts filled in
      (owner, backup, customer contact) — no blanks at go-live.

## 6. Backup and restore

- [ ] Pre-release backup taken: `python scripts/backup_restore.py backup`
      and verified: `python scripts/backup_restore.py verify <archive>`.
- [ ] Restore drill performed on a scratch target for this release
      (tenants, registry, champion, logs, reports); TLS keys backed up via
      the secret store, not the archive.
- [ ] Retention in place: 7 daily + 4 weekly, one copy off-host.
- [ ] Rollback plan written down: previous image tag, plus model-only
      rollback path; who can execute it.

## 7. Data and model readiness for the target network

- [ ] Customer told, in writing, that thresholds/calibration from
      CSE-CIC-IDS2018 do not transfer zero-shot (ADR-0029) and a
      labelled-local-data period (shadow mode) precedes operational alerts.
- [ ] Plan agreed for collecting local labels and re-setting thresholds
      under a declared protocol (never retro-selected from live outcomes).
- [ ] Shadow challenger configured if a model change is part of this
      release; promotion gate criteria recorded before evaluation.

## 8. Go-live owner decisions (all must be answered, none assumed)

- [ ] Target host / environment chosen and provisioned.
- [ ] Domain and certificate chosen.
- [ ] First tenant(s), admin key holder, and roles decided.
- [ ] Pricing/packaging approved (draft blanks filled by owner) or release
      explicitly non-commercial.
- [ ] Support hours, response expectations, and incident contacts agreed
      (see support guide placeholders).
- [ ] Data-retention and privacy terms for customer traffic/audit logs
      agreed; what leaves the customer network, if anything.
- [ ] Licence position confirmed (repo is MIT; what is sold is
      hosting/support/calibration, if anything).
- [ ] Go / no-go recorded with date and approver; known limitations
      (model card) acknowledged by the approver.

## 9. Post-release (first 48 hours)

- [ ] Watch `/ops/metrics`: alert rate, degraded rate, latency, shadow
      agreement; compare against expectations from shadow period.
- [ ] Confirm audit logs and backups are being produced on schedule.
- [ ] Record any threshold/calibration observations; do not retune on live
      labels without a declared protocol.
- [ ] File follow-ups as issues; update CHANGELOG "Unreleased" as work lands.
