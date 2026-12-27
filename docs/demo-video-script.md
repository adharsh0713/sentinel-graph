# Demo video script and shot list

File: `docs/sentinelgraph-demo.mp4`, 72.7 seconds, silent captioned
walkthrough (synthesised narration was attempted at build time and
the TTS service was unreachable from the build environment; the video
states this on its title frame). Rebuild with
`.venv/bin/python scripts/build_demo_video.py`, which captures real
offline CLI output at build time and adds TTS narration automatically
if the service is reachable. No prediction in the video is hardcoded:
attack, benign and challenger frames show actual CLI output from the
commands below.

## Scenes and narration text (captions in the video)

1. **Title.** "SentinelGraph forecasts sustained attack risk thirty
   to three hundred seconds ahead, with evidence attached."
2. **Architecture.** "Traffic becomes thirty second states. Ten
   states feed SentinelNet, the serving champion. Research
   candidates never run by default."
3. **Attack sample (real output).**
   `PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py samples/dashboard_attack_true_positive.csv --format text`
   Champion risk30 0.837, flagged, top driver rst_rate_mean.
   Narration: "Real champion output on the attack sample: risk zero
   point eight three seven at thirty seconds, window flagged, top
   driver shown."
4. **Benign sample (real output).**
   `PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py samples/dashboard_benign_true_negative.csv --format text`
   Champion risk30 0.058, not flagged.
5. **Challenger, separately (real output).**
   `PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py samples/dashboard_attack_true_positive.csv --format text --model probabilistic_gru_transition`
   Explicit selection only, verdict INCONCLUSIVE, not promoted.
6. **Results and gates.** Champion F1 0.707, ROC 0.832, ECE 0.143,
   onsets 0/5; residual dynamics +8.0% fresh PASS, generated-state
   risk FAIL, packet value FAIL bound, reliability PASS, no
   promotion.
7. **Limits and close.** Sustained-risk only, no MITRE stage
   accuracy, scores not calibrated probabilities, no enterprise
   deployment claim. Repository URL and 85 ADRs.

## To record a narrated version

Read the narration text above over the same frames, or rerun the
build script where edge-tts can reach its service. Keep total
duration at or under 120 seconds and keep the model identity and
limitations frames unchanged.
