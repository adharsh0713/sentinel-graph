# Demo video script and shot list (2 minutes)

Produced file: `docs/sentinelgraph-demo.mp4` (5 slides, 24 s each,
silent slideshow render). For a narrated recording, read the script
below over the same shots, or screen-record the console following the
shot list. Total spoken words about 260, roughly 2 minutes at a calm pace.

## Script

0:00 Slide 1. "SentinelGraph forecasts network attack risk from traffic
state, thirty to three hundred seconds ahead. Static classifiers label
flows in isolation. We model how network state evolves. The honest scope
is sustained-risk forecasting: onset early warning was tested and not
demonstrated."

0:24 Slide 2. "Data is CSE-CIC-IDS2018, ten days, split chronologically
so test attack families are unseen. State is thirty-second windows with
flow-aggregate and PCAP host features. We found and fixed a twelve-hour
timestamp flaw in the published data before trusting any result. A
packet-level block over 353 gigabytes of captures is a documented
negative result."

0:48 Slide 3. "The champion is SentinelNet, a dual-stream GRU ensemble.
Challengers include LSTM, GRU, a temporal graph network, logistic
regression, and RSSM world models that learn latent transition dynamics
and roll out future states. Everything is judged under one locked
protocol with persistence, quiet-day and onset reporting."

1:12 Slide 4. "Results, plainly. GRU plus host reaches F1 0.757,
SentinelNet 0.739, the champion 0.707. The graph network fails at 0.134
and logistic regression at the alert-budget rule is 0.012. Onsets are at
best one of five and chance-level, so we do not claim early warning."

1:36 Slide 5. "Limits are part of the deliverable. Unseen DDoS transfer
is unresolved on two days. Calibration needs local labelled data.
Explanations are gradient-times-input attribution, MITRE output abstains
when evidence is weak, and the system ships with an offline CLI,
registry, shadow scoring and rollback."

## Shot list for a live recording

1. Console forecast view, upload samples/dashboard_attack_true_positive.csv.
2. Risk by horizon, flagged status, stage progression, top features.
3. Rollout-change attribution panel, 30 s to 300 s drivers.
4. Evaluation view: decision matrix, operating curve, stage monotonicity.
5. Terminal: offline CLI on the same sample, then on a PCAP if available.
6. Models view: registry, shadow status, promotion gate. End on limits.
