# SentinelGraph quickstart (5-minute demo)

SentinelGraph forecasts **sustained attack risk** 30–300 seconds ahead from
the last ten 30-second network states. It sits beside your IDS/SIEM; it does
not replace detection.

> **Claims discipline, up front.** On the held-out test split the champion
> caught **0 of 5 attack onsets** at threshold: this is sustained-risk
> forecasting, **not proven early warning**. Thresholds were chosen on
> validation under an alert-budget policy (validation FPR ≤ 5%); that is a
> selection rule, not a guaranteed false-positive rate on your network. The
> operating point did not transfer cross-dataset (ADR-0029), so a new network
> needs local labelled data before the numbers mean anything there.

This demo needs no dataset download. It runs in explicitly labelled
**demo mode** (auth disabled) — keep it on your own machine and do not
expose the port. For real use see the [operator guide](operator-guide.md).

## Prerequisites

- Python 3 with `venv` (the repo does not pin a Python version)
- Node.js + npm (to build the console; versions not pinned in the repo)
- Network access for the one-time package installs (install time is the
  only part of the "5 minutes" that depends on your connection)

## 1. Install and build

From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
npm --prefix frontend install && npm --prefix frontend run build
```

CPU torch is installed separately on purpose; `requirements-lock.txt`
pins everything else.

## 2. Start the server

```bash
python src/api/server.py 8080
```

Expected startup output includes the champion being served
(`sentinelnet-ens5-v1`) and a `LOCAL DEMO MODE` warning, because no
tenants or token are configured. That warning is correct for the demo.

## 3. Check health

In a second terminal:

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/health/ready
```

`/health` reports the model version, `auth_mode: "demo"` with the demo
warning, and whether TLS is on. `/health/ready` returns 200 once the model
is loaded.

## 4. See a forecast in the console

Open <http://localhost:8080/app/> and upload
`samples/dashboard_attack_true_positive.csv`. The other files in
`samples/` are a benign true negative, a benign false positive, and an
attack false negative, with `samples/dashboard_demo_manifest.json`
recording their source days and labels.

Note: the manifest's predicted risks and thresholds were recorded under
the earlier model that selected the samples. The current champion
(SentinelNet ensemble, ADR-0031) will produce its own numbers, so treat
the sample labels as ground truth about the traffic, not as a promise of
what the champion outputs.

## 5. Or call the API directly

`POST /forecast` takes `{"sequence": [[24 numbers] × 10]}` — ten
consecutive 30-second states, 24 aggregate features each, oldest first.
This converts the sample CSV (header + 10 rows) and posts it:

```bash
python3 - <<'PY'
import csv, json, urllib.request

with open("samples/dashboard_attack_true_positive.csv") as fh:
    rows = list(csv.reader(fh))[1:]          # drop the header
sequence = [[float(v) for v in row] for row in rows]
assert len(sequence) == 10 and all(len(r) == 24 for r in sequence)

req = urllib.request.Request(
    "http://localhost:8080/forecast",
    data=json.dumps({"sequence": sequence}).encode(),
    headers={"Content-Type": "application/json"})
print(json.dumps(json.load(urllib.request.urlopen(req)), indent=2))
PY
```

In the response, check:

- `forecast_horizons` — risk at 30/60/120/300s, each against
  `thresholds_by_horizon`.
- `model.degraded: true` — expected here. The sample carries only the
  aggregate stream, so the host stream is train-mean imputed and the
  response is labelled degraded, never silently. A full request also
  sends `host_features` (10×24); live ingestion produces both streams
  (operator guide).
- `mitre_attack.status: "abstained"` — always, for now. You may see a
  family candidate with confidence and evidence, but no technique is
  assigned (see the [analyst guide](analyst-guide.md)).

## Where to next

- [Operator guide](operator-guide.md) — tenants, keys, roles, live
  ingestion (packet / Zeek / CIC), host scope, TLS.
- [Analyst guide](analyst-guide.md) — reading forecasts, thresholds,
  intensity, attributions, degraded mode, MITRE abstention, calibration.
- [Admin guide](admin-guide.md) — model registry, shadow scoring,
  promotion gate, rollback, backup/restore, monitoring, incidents.
- [Deployment runbook](deployment.md) and [ADRs](adr/README.md) — the
  production package and the evidence behind every claim above.
