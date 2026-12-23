# Demo video script and shot list (2 minutes)

Produced file: `docs/sentinelgraph-demo.mp4` (5 slides, 24 s each,
silent slideshow render). For a narrated recording, read the script
below over the same shots, or screen-record the console following the
shot list. Total spoken words about 260, roughly 2 minutes at a calm pace.

## Script

0:00 Slide 1. "SentinelGraph forecasts network attack risk from traffic
state, thirty to three hundred seconds ahead. Static classifiers label
flows in isolation. We model how network state evolves. The honest scope
is sustained-risk forecasting: early warning was tested, including a
precursor existence test, and not demonstrated."

0:24 Slide 2. "Data is CSE-CIC-IDS2018, ten days, split chronologically
so test attack families are unseen. State is thirty-second windows with
flow-aggregate and PCAP host features. We found and fixed a twelve-hour
timestamp flaw in the published data before trusting any result. A
packet-level block over 353 gigabytes of captures is a documented
negative result."

0:48 Slide 3. "Transfer was tested, not assumed. A stage-progression
head scored 0.181 against 0.894 for persistence, so progression is a
consistency diagnostic only. On external DDoS data, ranking transfers
weakly, ROC 0.660, but the zero-shot operating point is dead: F1 zero.
One labelled local day rescues it only partly, to 0.265."

1:12 Slide 4. "Results, plainly. GRU plus host reaches F1 0.757,
SentinelNet 0.739, the champion 0.707 in the final locked test run,
with ROC 0.832 and ECE 0.143. The graph network fails at 0.134.
Champion onsets are zero of five, so we do not claim early warning."

1:36 Slide 5. "Limits are part of the deliverable. Cross-dataset
transfer is asymmetric and adaptive calibration failed its
pre-registered rule, so a new network needs labelled local data.
Explanations are gradient-times-input attribution, MITRE output
abstains, and the system ships with an offline CLI, registry, shadow
scoring and rollback. Champion unchanged; no promotion."

## Shot list for a live recording

1. Console forecast view, upload samples/dashboard_attack_true_positive.csv.
2. Risk by horizon, flagged status, stage progression, top features.
3. Rollout-change attribution panel, 30 s to 300 s drivers.
4. Evaluation view: decision matrix, operating curve, stage monotonicity.
5. Terminal: offline CLI on the same sample, then on a PCAP if available.
6. Models view: registry, shadow status, promotion gate. End on limits.
