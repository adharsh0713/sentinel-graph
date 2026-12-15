# Milestone 1 — Canonical Data Pipeline Audit

## Configuration

- Dataset: CIC-IDS2018
- State aggregation: 30 seconds
- History length: 10 states (300 seconds)
- Forecast horizons (steps): 1, 2, 4, 10
- Feature count: 24
- Empty-window policy: `zero_traffic`

## Cleaning audit

| source_file                                        |   input_rows |   repeated_header_rows |   invalid_timestamp_rows |   invalid_label_rows |   out_of_range_timestamp_rows |   output_rows |   attack_flows |   benign_flows |   distinct_labels |
|:---------------------------------------------------|-------------:|-----------------------:|-------------------------:|---------------------:|------------------------------:|--------------:|---------------:|---------------:|------------------:|
| Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv |      1048575 |                      0 |                        0 |                    0 |                             5 |       1048570 |         380949 |         667621 |                 3 |
| Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv  |      1048575 |                      0 |                        0 |                    0 |                             0 |       1048575 |          52498 |         996077 |                 3 |
| Friday-16-02-2018_TrafficForML_CICFlowMeter.csv    |      1048575 |                      1 |                        0 |                    0 |                             0 |       1048574 |         601802 |         446772 |                 3 |
| Tuesday-20-02-2018_TrafficForML_CICFlowMeter.csv   |      7948748 |                      0 |                        0 |                    0 |                             0 |       7948748 |         576191 |        7372557 |                 2 |
| Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv |      1048575 |                      0 |                        0 |                    0 |                             0 |       1048575 |         687742 |         360833 |                 3 |
| Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv  |      1048575 |                      0 |                        0 |                    0 |                             9 |       1048566 |            362 |        1048204 |                 4 |
| Friday-23-02-2018_TrafficForML_CICFlowMeter.csv    |      1048575 |                      0 |                        0 |                    0 |                             0 |       1048575 |            566 |        1048009 |                 4 |
| Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv |       613104 |                     33 |                        0 |                    0 |                             0 |        613071 |          68871 |         544200 |                 2 |
| Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv  |       331125 |                     25 |                        0 |                    0 |                             0 |        331100 |          93063 |         238037 |                 2 |
| Friday-02-03-2018_TrafficForML_CICFlowMeter.csv    |      1048575 |                      0 |                        0 |                    0 |                             0 |       1048575 |         286191 |         762384 |                 2 |

## State and sequence summary

| day                                            |   flow_rows |   state_windows |   empty_windows |   attack_windows |   sequences |   h1_attack_targets |   h1_onsets |
|:-----------------------------------------------|------------:|----------------:|----------------:|-----------------:|------------:|--------------------:|------------:|
| Wednesday-14-02-2018_TrafficForML_CICFlowMeter |     1048570 |            1440 |             354 |              380 |        1421 |                 380 |           2 |
| Thursday-15-02-2018_TrafficForML_CICFlowMeter  |     1048575 |            1440 |             296 |              118 |        1421 |                 118 |           5 |
| Friday-16-02-2018_TrafficForML_CICFlowMeter    |     1048574 |            1436 |            1171 |              101 |        1417 |                 101 |           2 |
| Tuesday-20-02-2018_TrafficForML_CICFlowMeter   |     7948748 |            1440 |               0 |              151 |        1421 |                 151 |           9 |
| Wednesday-21-02-2018_TrafficForML_CICFlowMeter |     1048575 |            1056 |             748 |              115 |        1037 |                 106 |           2 |
| Thursday-22-02-2018_TrafficForML_CICFlowMeter  |     1048566 |            1440 |             343 |              129 |        1421 |                 129 |         103 |
| Friday-23-02-2018_TrafficForML_CICFlowMeter    |     1048575 |            1440 |             328 |              196 |        1421 |                 191 |          86 |
| Wednesday-28-02-2018_TrafficForML_CICFlowMeter |      613071 |            1440 |             302 |              266 |        1421 |                 266 |           2 |
| Thursday-01-03-2018_TrafficForML_CICFlowMeter  |      331100 |            1440 |             301 |              310 |        1421 |                 310 |           2 |
| Friday-02-03-2018_TrafficForML_CICFlowMeter    |     1048575 |            1440 |             392 |              684 |        1421 |                 665 |           1 |

## Day-level split assignment

- **Train:** Wednesday-14-02-2018_TrafficForML_CICFlowMeter, Thursday-15-02-2018_TrafficForML_CICFlowMeter, Friday-16-02-2018_TrafficForML_CICFlowMeter, Tuesday-20-02-2018_TrafficForML_CICFlowMeter, Wednesday-21-02-2018_TrafficForML_CICFlowMeter
- **Val:** Thursday-22-02-2018_TrafficForML_CICFlowMeter, Friday-23-02-2018_TrafficForML_CICFlowMeter
- **Test:** Wednesday-28-02-2018_TrafficForML_CICFlowMeter, Thursday-01-03-2018_TrafficForML_CICFlowMeter, Friday-02-03-2018_TrafficForML_CICFlowMeter

## Integrity rules

1. Each source day is processed independently; sequences never cross a day boundary.
2. Days belong to exactly one of train, validation or test.
3. Sequence inputs contain only historical states; labels are taken from future indices.
4. The maximum-horizon target index must exist before a sequence is emitted.
5. Missing values in populated flow windows are preserved for training-only imputation.
6. Empty bins between the first and last observed flow timestamps are encoded as zero-traffic states.
7. Imputers and scalers are fitted only on the training split by the benchmark runner.

## Interpretation caveat

A zero-flow bin is treated as an observed zero-traffic state. CIC-IDS2018 flow CSVs alone do not prove that packet capture was continuously available in every such bin. The assumption must be stated in reports and revisited if capture-health metadata becomes available.
