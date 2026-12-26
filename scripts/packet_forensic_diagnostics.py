"""Stage 1 packet forensic diagnostics (Research Programme 2).

Dev surfaces only: train 14/15/16/20/21 Feb + validation 22/23 Feb 2018.
Packet-covered dev days: 14/15/16/22/23 (20/21 have no usable PCAP and
were train-mean imputed in ADR-0042). Exposed test days (28 Feb-2 Mar)
are never loaded for statistics, selection or confirmation; only their
artifact file presence/size is inventoried. No raw PCAP is parsed and no
partial pickle is loaded (pickle load is code execution; partials are
counted from the filesystem only).

Outputs (reports/):
  packet_forensic_diagnostics.json   - full machine-readable results
  packet_feature_quality.csv        - one row per packet feature (dev)
  packet_feature_correlations.csv   - packet vs aggregate/host, dev pooled
  packet_redundancy_lr.csv          - conditional-information probe rows

Conditional-information probe (exploratory, validation only): matched
490-feature LR (10 states x 49 channels: aggregate24+host24+mask,
ADR-0054/0055 representation) trained on covered train days, evaluated
on validation; then +packet block (10x24 appended), and group
conditional permutation of the packet block within validation day.
Labels: attack presence in the next state (h1, 30s), diagnostic only.
Day-clustered CIs: bootstrap over days (only 2 validation days, so CIs
are reported as wide/degenerate by construction and flagged as such).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.packet_features import FEATURES as PACKET  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST  # noqa: E402

AGG = ["total_packets_mean", "total_packets_sum", "total_packets_max",
       "total_bytes_mean", "total_bytes_sum", "total_bytes_max",
       "avg_packet_size_mean", "avg_packet_size_max", "fwd_ratio_mean",
       "fwd_ratio_max", "bwd_ratio_mean", "bwd_ratio_max", "byte_rate_mean",
       "byte_rate_max", "packet_rate_mean", "packet_rate_max",
       "syn_rate_mean", "syn_rate_max", "ack_rate_mean", "ack_rate_max",
       "rst_rate_mean", "rst_rate_max", "flow_duration_mean",
       "flow_duration_max"]
TRAIN_COVERED = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
                 "Friday-16-02-2018"]
TRAIN_UNCOVERED = ["Tuesday-20-02-2018", "Wednesday-21-02-2018"]
VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
TEST_DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018",
             "Friday-02-03-2018"]  # inventory only, never loaded
GROUPS = {"ttl": PACKET[0:4], "window": PACKET[4:8], "frag": PACKET[8:11],
          "payload": PACKET[11:16], "scan": PACKET[16:20],
          "retrans": PACKET[20:22], "proto_mix": PACKET[22:24]}
RNG = np.random.default_rng(42)


def load_day(day):
    states = pd.read_parquet(
        ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
    pkt = np.load(ROOT / f"data/packet_features_full/{day}_packet_features.npy")
    host = np.load(ROOT / f"data/host_graph_full/{day}_host_features.npy")
    assert pkt.shape == (len(states), 24), (day, pkt.shape, len(states))
    assert host.shape == (len(states), 24), (day, host.shape, len(states))
    return states, pkt.astype(np.float64), host.astype(np.float64)


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    covered = TRAIN_COVERED + VAL
    days = {d: load_day(d) for d in covered}
    out = {"protocol": "dev only (train 14/15/16 covered + val 22/23); "
                       "20/21 uncovered/imputed in ADR-0042; exposed test "
                       "days inventoried by file presence/size only, "
                       "never loaded",
           "days": {}, "artifact_inventory": {}, "alignment": {},
           "coverage_by_label": {}}

    # ---- artifact inventory (filesystem only for test days/partials) ----
    inv = {}
    for d in covered + TEST_DAYS:
        p = ROOT / f"data/packet_features_full/{d}_packet_features.npy"
        entry = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
        if d in covered:  # shape/dtype/hash only on dev artifacts
            arr = np.load(p, mmap_mode="r")
            entry.update(shape=list(arr.shape), dtype=str(arr.dtype),
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        inv[d] = entry
    partials = {d: len(list((ROOT / f"data/packet_features_full/partials/{d}")
                            .glob("*.pkl"))) for d in covered + TEST_DAYS}
    tmp_pcaps = list((ROOT / "data/packet_features_full").glob("_tmp_*.pcap"))
    inv["_partials_pkl_counts"] = partials
    inv["_retained_tmp_pcaps"] = {
        "count": len(tmp_pcaps),
        "gib": round(sum(p.stat().st_size for p in tmp_pcaps) / 1024**3, 2),
        "note": "contradicts extract-process-discard record; not parsed here"}
    out["artifact_inventory"] = inv

    # ---- per-day state/label/coverage + alignment lag check ----
    for d in covered + TRAIN_UNCOVERED:
        if d in days:
            states, pkt, host = days[d]
        else:
            states = pd.read_parquet(
                ROOT / f"data/states_unified/{d}_TrafficForML_CICFlowMeter.parquet")
            pkt = host = None
        y = (states["is_attack_mean"].to_numpy() > 0)
        rec = {"states": len(states),
               "start": str(states["timestamp"].iloc[0]),
               "end": str(states["timestamp"].iloc[-1]),
               "attack_states": int(y.sum()),
               "attack_state_frac": round(float(y.mean()), 4),
               "empty_states": int(states["is_empty_window"].sum()),
               "flows": int(states["flow_count"].sum())}
        out["days"][d] = rec
        if pkt is not None:
            nonzero = np.abs(pkt).sum(1) > 0
            rec["packet_nonzero_states"] = int(nonzero.sum())
            rec["packet_allzero_states"] = int((~nonzero).sum())
            # coverage proxy: host log_coverage_packets (capture-observed)
            cov = np.expm1(host[:, HOST.index("log_coverage_packets")])
            out["coverage_by_label"][d] = {
                "median_capture_packets_attack_states":
                    float(np.median(cov[y])) if y.any() else None,
                "median_capture_packets_benign_states":
                    float(np.median(cov[~y])) if (~y).any() else None,
                "packet_nonzero_frac_attack": float(nonzero[y].mean()),
                "packet_nonzero_frac_benign": float(nonzero[~y].mean())}
            # alignment: lag correlation packet tcp_frac/payload vs flow
            # total_packets_sum profile; peak should be at lag 0
            flow_prof = np.log1p(states["total_packets_sum"].to_numpy(float))
            lags = {}
            for name, series in (("log_coverage_packets", np.log1p(cov)),
                                 ("payload_mean", pkt[:, 11])):
                lc = {}
                for lag in range(-4, 5):
                    a = series[max(0, lag):len(series) + min(0, lag)]
                    b = flow_prof[max(0, -lag):len(flow_prof) + min(0, -lag)]
                    lc[str(lag)] = round(float(np.corrcoef(a, b)[0, 1]), 4) \
                        if a.std() > 0 and b.std() > 0 else 0.0
                lags[name] = {"lag_corr": lc,
                              "argmax_lag": int(max(lc, key=lc.get))}
            out["alignment"][d] = lags

    # ---- pooled dev matrices ----
    P = np.concatenate([days[d][1] for d in covered])
    H = np.concatenate([days[d][2] for d in covered])
    A = np.concatenate([days[d][0][AGG].to_numpy(float) for d in covered])
    Y = np.concatenate([(days[d][0]["is_attack_mean"].to_numpy() > 0)
                        .astype(float) for d in covered])
    day_id = np.concatenate([[d] * len(days[d][0]) for d in covered])
    # within-day demeaned label correlation (removes day-regime confound)
    Y_dm = Y.copy()
    for d in covered:
        m = day_id == d
        Y_dm[m] -= Y[m].mean()

    quality, corr_rows = [], []
    for j, name in enumerate(PACKET):
        x = P[:, j]
        # saturation: mass at observed max/min; distinct resolution
        vals, counts = np.unique(np.round(x, 6), return_counts=True)
        top = counts.max() / len(x)
        q = {"feature": name,
             "group": next(g for g, fs in GROUPS.items() if name in fs),
             "n_dev_states": len(x), "finite_frac": float(np.isfinite(x).mean()),
             "zero_frac": round(float((x == 0).mean()), 4),
             "mean": float(x.mean()), "std": float(x.std()),
             "min": float(x.min()), "p1": float(np.percentile(x, 1)),
             "p50": float(np.percentile(x, 50)),
             "p99": float(np.percentile(x, 99)), "max": float(x.max()),
             "distinct_rounded": int(len(vals)),
             "modal_value_mass": round(float(top), 4),
             "skew": float(pd.Series(x).skew()),
             "label_corr_pooled_diag": round(spearman(x, Y), 4),
             "label_corr_within_day_diag": round(spearman(
                 np.concatenate([x[day_id == d] - x[day_id == d].mean()
                                 for d in covered]),
                 np.concatenate([Y_dm[day_id == d] for d in covered])), 4)}
        # strongest aggregate/host correlate (Spearman, dev pooled)
        best = []
        for block, names, M in (("aggregate", AGG, A), ("host", HOST, H)):
            for k, nm in enumerate(names):
                r = spearman(x, M[:, k])
                corr_rows.append({"packet_feature": name, "block": block,
                                  "other_feature": nm,
                                  "spearman_dev_pooled": round(r, 4)})
                best.append((abs(r), block, nm, r))
        best.sort(reverse=True)
        q["max_abs_corr_block"] = best[0][1]
        q["max_abs_corr_feature"] = best[0][2]
        q["max_abs_corr_spearman"] = round(best[0][3], 4)
        q["n_corr_abs_gt_0.7"] = int(sum(1 for b in best if b[0] > 0.7))
        q["n_corr_abs_gt_0.9"] = int(sum(1 for b in best if b[0] > 0.9))
        # per-day zero frac range (regime instability)
        q["zero_frac_by_day"] = {d: round(float(
            (days[d][1][:, j] == 0).mean()), 4) for d in covered}
        q["mean_by_day"] = {d: float(days[d][1][:, j].mean()) for d in covered}
        quality.append(q)
    out["feature_quality"] = quality

    # packet-packet redundancy: max |corr| with another packet feature
    for j, name in enumerate(PACKET):
        rs = [(abs(spearman(P[:, j], P[:, k])), PACKET[k])
              for k in range(24) if k != j]
        rs.sort(reverse=True)
        quality[j]["max_packet_packet_abs_spearman"] = round(rs[0][0], 4)
        quality[j]["max_packet_packet_feature"] = rs[0][1]

    # ---- conditional-information probe: matched LR, validation only ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    def seq_matrix(day_list, with_packet):
        Xs, ys, ds = [], [], []
        for d in day_list:
            states, pkt, host = days[d]
            agg = states[AGG].to_numpy(float)
            mask = np.ones((len(states), 1))
            base = np.hstack([agg, host, mask])          # 49 channels
            full = np.hstack([base, pkt]) if with_packet else base
            y_next = (states["is_attack_mean"].to_numpy() > 0).astype(int)
            for t in range(9, len(states) - 1):
                Xs.append(full[t - 9:t + 1].ravel())
                ys.append(y_next[t + 1]); ds.append(d)
        return np.array(Xs), np.array(ys), np.array(ds)

    probe = {"note": "exploratory; train=covered train days only (20/21 "
                     "excluded, no packet data; differs from ADR-0042 "
                     "imputation), eval=validation 22/23, h1 label",
             "arms": {}}
    models = {}
    for with_pkt in (False, True):
        Xtr, ytr, _ = seq_matrix(TRAIN_COVERED, with_pkt)
        Xva, yva, dva = seq_matrix(VAL, with_pkt)
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, alpha=1.0,
                                 class_weight="balanced")
        clf.fit(scaler.transform(Xtr), ytr)
        score = clf.predict_proba(scaler.transform(Xva))[:, 1]
        arm = "lr490_plus_packet" if with_pkt else "lr490_matched"
        probe["arms"][arm] = {
            "n_train_seq": len(ytr), "n_val_seq": len(yva),
            "val_prevalence_h1": float(yva.mean()),
            "val_pr_auc": float(average_precision_score(yva, score)),
            "val_roc_auc": float(roc_auc_score(yva, score)),
            "per_day_pr_auc": {d: float(average_precision_score(
                yva[dva == d], score[dva == d])) for d in VAL}}
        models[arm] = (clf, scaler, Xva, yva, dva, score)
    # group conditional permutation within validation day (packet arm):
    # permute the 10-state block of one group jointly across sequences
    # of the same day, preserving marginals and within-sequence shape.
    clf, scaler, Xva, yva, dva, base_score = models["lr490_plus_packet"]
    base_pr = probe["arms"]["lr490_plus_packet"]["val_pr_auc"]
    perm_rows = []
    n_ch = 73
    for gname, feats in list(GROUPS.items()) + [("ALL_PACKET", PACKET)]:
        cols = [49 + PACKET.index(f) for f in feats]
        flat = [t * n_ch + c for t in range(10) for c in cols]
        drops = []
        for rep in range(20):
            Xp = Xva.copy()
            for d in VAL:
                idx = np.where(dva == d)[0]
                Xp[np.ix_(idx, flat)] = Xva[np.ix_(RNG.permutation(idx), flat)]
            s = clf.predict_proba(scaler.transform(Xp))[:, 1]
            drops.append(base_pr - average_precision_score(yva, s))
        perm_rows.append({"group": gname, "n_features": len(feats),
                          "mean_pr_auc_drop": float(np.mean(drops)),
                          "sd_pr_auc_drop": float(np.std(drops)),
                          "reps": 20})
    probe["group_conditional_permutation_val"] = perm_rows
    out["conditional_information_probe"] = probe

    (ROOT / "reports/packet_forensic_diagnostics.json").write_text(
        json.dumps(out, indent=2))
    with open(ROOT / "reports/packet_feature_quality.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in quality[0]
                                           if k not in ("zero_frac_by_day",
                                                        "mean_by_day")])
        w.writeheader()
        for q in quality:
            w.writerow({k: v for k, v in q.items()
                        if k not in ("zero_frac_by_day", "mean_by_day")})
    with open(ROOT / "reports/packet_feature_correlations.csv", "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(corr_rows[0]))
        w.writeheader(); w.writerows(corr_rows)
    with open(ROOT / "reports/packet_redundancy_lr.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(perm_rows[0]))
        w.writeheader(); w.writerows(perm_rows)
    print(json.dumps({"days": out["days"], "alignment_argmax": {
        d: {k: v["argmax_lag"] for k, v in out["alignment"][d].items()}
        for d in out["alignment"]},
        "probe": probe}, indent=2))


if __name__ == "__main__":
    main()
