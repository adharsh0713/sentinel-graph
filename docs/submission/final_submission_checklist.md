# SentinelGraph final submission index and checklist

SIH Problem Statement 26153: AI-based network attack forecasting
from network traffic data. Stage 8 submission freeze, 2026-12-27.
Documentation, demonstration and verification only; no model,
protocol or champion change in this stage.

## Submission index

- **Source code:** https://github.com/adharsh0713/sentinel-graph
- **Release content commit:**
  `1ae67a0b7076e548c2977bbad97835d4a7cb5d30`
  (README, architecture document, deck, demo video, build scripts).
  This index is committed immediately after it; the annotated tag
  `sih-submission-freeze` points at the index commit, so the tagged
  tree is the exact submission package.
- **README:** [`README.md`](../../README.md)
- **Architecture document (max 2 pages):**
  [`docs/architecture-document.md`](../architecture-document.md)
- **Presentation (max 5 slides):**
  [`docs/sentinelgraph-deck.pptx`](../sentinelgraph-deck.pptx),
  rebuilt by `scripts/build_deck.py`
- **Demo video (max 2 minutes):**
  [`docs/sentinelgraph-demo.mp4`](../sentinelgraph-demo.mp4),
  72.7 seconds, silent captioned walkthrough;
  [`docs/demo-video-script.md`](../demo-video-script.md) holds the
  narration text and rebuild command
- **Model artifacts:** champion ensemble in `models/champion/`
  (5 member checkpoints + `manifest.json`), registry with hashes in
  `models/registry.json`, integrity verified at freeze. Research
  challenger artifacts remain under `models/probabilistic_gru/` and
  related experiment directories; none is the default.
- **Setup:** README "Quick start (demo, no dataset download)":
  create `.venv`, install CPU torch and `requirements-lock.txt`,
  build the frontend, run `python src/api/server.py 8080`. Offline
  CLI needs no server or network. Retraining commands are in README
  "Retrain from scratch" and were not rerun in this freeze.

## Final findings, as stated in every deliverable

- SentinelNet `sentinelnet-ens5-v1` remains champion and default.
- Ridge-anchored residual dynamics: fresh-data dynamics PASS,
  +8.0%, day-clustered CI [+6.4%, +8.8%]. CIDDS-001 validates the
  model form in a second emulated environment with an adapted
  schema, not zero-shot weight transfer or the CSE serving contract.
- Generated-state attack-risk improvement: FAIL.
- Packet-value: FAIL for tested representations; packet-block
  features are not serving inputs.
- Reliability: PASS. No champion promotion.
- No demonstrated early warning, no validated MITRE stage accuracy,
  no calibrated-probability claim, no enterprise deployment claim.

## Checklist

| Deliverable | Status | Verification at freeze |
|---|---|---|
| README | PASS | Architecture diagram, champion-default explicit, research candidates labelled not serving, links checked programmatically, CLI commands executed |
| Architecture document | PASS | 813 words (2-page limit), champion/research/offline/live distinguished, packet features excluded from architecture, CIDDS-001 disclosure present |
| Presentation | PASS | Exactly 5 slides extracted and checked, real numbers, negative gates visible, light background, no long dashes |
| Demo video | PASS with stated limitation | 72.7 s by ffprobe, real CLI output captured at build time (attack risk30 0.837 flagged, benign 0.058 not flagged, challenger explicit-only), frame visually inspected; silent captioned because TTS service was unreachable, stated on title frame and in script |
| Submission index | PASS | This file; release content commit above, tag `sih-submission-freeze` on index commit |
| Scientific accuracy | PASS | All five deliverables state the same findings and limits listed above |
| Regression | PASS | Full suite 219/219 passed; registry verify ok; SentinelNet confirmed default in CLI help and output |

No deliverable is missing or unverified. The one limitation is the
silent (captioned) video; narration text and a one-command rebuild
that adds TTS when reachable are provided.
