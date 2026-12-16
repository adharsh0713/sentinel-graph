"""R5 cross-dataset validation: CIC-IDS2017 (Engelen et al. corrected).

Zero-shot: models trained on CSE-CIC-IDS2018 only, evaluated on
CIC-IDS2017 30s states mapped to the 24-feature contract. Thresholds
from 2018 validation (FPR<=5%) carried over unchanged. In-domain
reference: GRU aggregate trained Mon-Wed 2017, val Thu, test Fri.
No test tuning. SentinelNet host block is unavailable cross-dataset
(no PCAP host features); evaluated with train-mean-imputed host block
and mask=0, labelled degraded.

Dataset: Engelen/Rimmer/Joosen WTMC2021 corrected CIC-IDS2017,
dataset.zip sha256 4d535da1... (319 MiB), publicly available for
researchers per UNB CIC. Timestamps carry explicit AM/PM (checked);
no 12h correction applied. Feature mapping documented in report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_challengers import FEATURES, choose_threshold, metrics  # noqa: E402
from scripts.benchmark_multiseed import alert_episodes  # noqa: E402
from scripts.programme_gru_host_own import (  # noqa: E402
    DAYS, HORIZON_SECONDS, SEEDS, ece, evaluate, host_block, load_data,
    make_factory, sequences, states_for, train_model, write_report)
from src.pipeline.data_pipeline import (  # noqa: E402
    aggregate_network_states, clean_flows, engineer_flow_features)
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402

RAW = ROOT / "data/raw/CIC-IDS2017"
DAYS17 = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
RENAME = {
    "Total Fwd Packet": "Tot Fwd Pkts",
    "Total Bwd packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packet": "TotLen Fwd Pkts",
    "Total Length of Bwd Packet": "TotLen Bwd Pkts",
    "Flow Bytes/s": "Flow Byts/s",
    "Flow Packets/s": "Flow Pkts/s",
    "SYN Flag Count": "SYN Flag Cnt",
    "ACK Flag Count": "ACK Flag Cnt",
    "RST Flag Count": "RST Flag Cnt",
    "FIN Flag Count": "FIN Flag Cnt",
    "Packet Length Mean": "Pkt Len Mean",
    "Packet Length Std": "Pkt Len Std",
}
USECOLS = list(RENAME) + ["Dst Port", "Protocol", "Timestamp",
                          "Flow Duration", "Flow IAT Mean",
                          "Flow IAT Std", "Label"]


def build_states17(day: str) -> tuple[pd.DataFrame, dict]:
    cache = ROOT / "data/states_cic2017" / f"{day}.parquet"
    audit_path = ROOT / "data/states_cic2017" / f"{day}_audit.json"
    if cache.exists() and audit_path.exists():
        return pd.read_parquet(cache), json.loads(audit_path.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    parts, labels, hours = [], {}, set()
    reader = pd.read_csv(RAW / f"{day}-WorkingHours.csv", low_memory=False,
                         encoding="utf-8-sig", chunksize=400_000,
                         usecols=USECOLS)
    for chunk in reader:
        chunk = chunk.rename(columns=RENAME)
        flows, _ = clean_flows(chunk, day, day_first=True, year_min=2017,
                               year_max=2017, correct_12h=False)
        for lab, n in flows["label"].value_counts().items():
            labels[str(lab)] = labels.get(str(lab), 0) + int(n)
        hours.update(flows["timestamp"].dt.hour.unique().tolist())
        flows = engineer_flow_features(flows)
        parts.append(aggregate_network_states(flows, window_seconds=30))
    all_states = pd.concat(parts, ignore_index=True)
    sum_cols = [c for c in all_states.columns if c.endswith("_sum")] + \
        ["flow_count", "attack_flow_count"]
    max_cols = [c for c in all_states.columns if c.endswith("_max")]
    mean_cols = [c for c in all_states.columns
                 if c.endswith("_mean") and c != "is_attack_mean"]
    grouped = all_states.groupby("timestamp", sort=True)
    merged = grouped[sum_cols].sum()
    for c in max_cols:
        merged[c] = grouped[c].max()
    weights = all_states["flow_count"].to_numpy(dtype=float)
    for c in mean_cols:
        weighted = all_states[c].fillna(0).to_numpy(dtype=float) * weights
        tmp = pd.DataFrame({"timestamp": all_states["timestamp"], "w": weighted})
        merged[c] = tmp.groupby("timestamp")["w"].sum() / \
            merged["flow_count"].replace(0, np.nan)
    merged = merged.reset_index()
    full = pd.date_range(merged["timestamp"].min(), merged["timestamp"].max(),
                         freq="30s", name="timestamp")
    merged = merged.set_index("timestamp").reindex(full).reset_index()
    empty = merged["flow_count"].isna() | merged["flow_count"].eq(0)
    feature_cols = [c for c in merged.columns if c not in
                    ("timestamp", "flow_count", "attack_flow_count",
                     "is_empty_window", "is_attack_mean")]
    merged.loc[empty, feature_cols] = 0.0
    merged["flow_count"] = merged["flow_count"].fillna(0).astype("int64")
    merged["attack_flow_count"] = merged["attack_flow_count"].fillna(0).astype("int64")
    merged["is_attack_mean"] = np.where(
        merged["flow_count"] > 0,
        merged["attack_flow_count"] / merged["flow_count"], 0.0)
    merged["is_empty_window"] = empty.to_numpy(dtype=bool)
    merged.to_parquet(cache, index=False)
    audit = {"day": day, "states": int(len(merged)),
             "empty_states": int(empty.sum()),
             "flows": int(merged["flow_count"].sum()),
             "attack_flows": int(merged["attack_flow_count"].sum()),
             "labels": labels, "hours_present": sorted(int(h) for h in hours),
             "timestamp_min": str(merged["timestamp"].min()),
             "timestamp_max": str(merged["timestamp"].max())}
    audit_path.write_text(json.dumps(audit, indent=2))
    print("built 2017 states", day, audit["states"], audit["labels"], flush=True)
    return merged, audit


def seq17(day: str, augmented_host_mean=None):
    states, audit = build_states17(day)
    frame = states.copy()
    names = list(FEATURES)
    if augmented_host_mean is not None:
        for j, name in enumerate(HOST_FEATURES):
            frame[f"host_{name}"] = augmented_host_mean[j]
        frame["host_coverage_mask"] = 0.0
        names += [f"host_{n}" for n in HOST_FEATURES] + ["host_coverage_mask"]
    seq = sequences(frame, names, 10, 30)
    seq["days"] = np.array([day] * len(seq["X"]))
    return seq, audit


def predict(model, X, mean, std):
    xn = np.nan_to_num((X - mean) / std).astype(np.float32)
    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(model(torch.tensor(xn[i:i + 1024]))[0]).numpy()
            for i in range(0, len(xn), 1024)])


def eval17(p, seq, thresholds):
    out = {"horizons": {}}
    for i, sec in enumerate(HORIZON_SECONDS):
        out["horizons"][f"{sec}s"] = {
            **metrics(seq["y"][:, i], p[:, i], thresholds[i]),
            "ece": ece(seq["y"][:, i], p[:, i]),
            "per_day_f1": {}}
    for day in DAYS17:
        m = seq["days"] == day
        if m.sum() == 0:
            continue
        from sklearn.metrics import f1_score
        out["horizons"]["30s"]["per_day_f1"][day] = float(f1_score(
            seq["y"][m, 0], p[m, 0] >= thresholds[0], zero_division=0))
    out["mean_f1"] = float(np.mean([v["f1"] for v in out["horizons"].values()]))
    out["mean_fpr"] = float(np.mean([v["fpr"] for v in out["horizons"].values()]))
    out["mean_roc"] = float(np.mean([v["roc_auc"] for v in out["horizons"].values()]))
    out["mean_pr"] = float(np.mean([v["pr_auc"] for v in out["horizons"].values()]))
    out["mean_ece"] = float(np.mean([v["ece"] for v in out["horizons"].values()]))
    # persistence baseline h1
    from sklearn.metrics import f1_score
    out["persistence_f1_h1"] = float(f1_score(
        seq["y"][:, 0], seq["last_attack"], zero_division=0))
    onsets = np.where(seq["onset"] == 1)[0]
    out["onsets"] = {"total": int(len(onsets)),
                     "caught": int((p[onsets, 0] >= thresholds[0]).sum()) if len(onsets) else 0}
    eps = fep = 0
    for day in DAYS17:
        m = seq["days"] == day
        e, f = alert_episodes(p[m, 0] >= thresholds[0], seq["y"][m, 0])
        eps += e; fep += f
    out["episodes_h1"] = int(eps); out["false_episodes_h1"] = int(fep)
    out["prevalence_h1"] = float(seq["y"][:, 0].mean())
    out["windows"] = int(len(seq["y"]))
    return out


def _train_predict(args):
    spec, data18, seqs17, seed = args
    torch.set_num_threads(1)
    pv, pt, model, mean, std = train_model(
        make_factory(spec), data18, seed, onset_weight=0.0, return_model=True)
    return pv, predict(model, seqs17["X"], mean, std)


def main():
    import multiprocessing as mp
    report = {"dataset": {
        "name": "CIC-IDS2017 (Engelen et al. corrected, WTMC2021)",
        "archive_sha256": "4d535da19795d85376ae1397d161329e3b06fc47d9a5a68cd9be2cd7ecee0f2a",
        "archive_mib": 319, "licence": "publicly available for researchers (UNB CIC)",
        "feature_mapping": RENAME,
        "mismatches": [
            "2017 flow features from older CICFlowMeter; same semantics, renamed columns",
            "timestamps explicit AM/PM, day-first; no 12h correction (hours audited)",
            "no PCAP host features: SentinelNet host block mean-imputed, mask=0 (degraded)",
            "attack families differ (port scan, heartbleed present; no 2018-style botnet day)",
            "capture hours ~08:00-17:00 vs 2018 ~08:00-20:00 AST"]},
        "audits": {}}
    seqs = {}
    for day in DAYS17:
        seqs[day], report["audits"][day] = seq17(day)
    all17 = {k: np.concatenate([seqs[d][k] for d in DAYS17]) for k in seqs["Monday"]}
    attack17 = {k: np.concatenate([seqs[d][k] for d in DAYS17[1:]]) for k in seqs["Monday"]}

    # host mean for SentinelNet degraded arm
    means = []
    for d in DAYS["train"]:
        h, m = host_block(d, states_for(d, 30))
        if m.max() > 0:
            means.append(h)
    host_mean = np.concatenate(means).mean(0)
    seqs_aug = {}
    for day in DAYS17:
        seqs_aug[day], _ = seq17(day, augmented_host_mean=host_mean)
    all17_aug = {k: np.concatenate([seqs_aug[d][k] for d in DAYS17])
                 for k in seqs_aug["Monday"]}

    arms = {
        "gru_aggregate_zeroshot": ({"kind": "gru", "hidden": 64, "dropout": 0.2},
                                   load_data(10, 30, augmented=False), all17),
        "sentinelnet_host_imputed_zeroshot": ({"kind": "sentinelnet", "kwargs": {}},
                                              load_data(10, 30, augmented=True), all17_aug),
    }
    for name, (spec, data18, target) in arms.items():
        with mp.get_context("fork").Pool(4) as pool:
            results = pool.map(_train_predict,
                               [(spec, data18, target, s) for s in SEEDS])
        pv = np.mean([r[0] for r in results], 0)
        p17 = np.mean([r[1] for r in results], 0)
        thresholds = [choose_threshold(data18[1]["y"][:, i], pv[:, i])[0]
                      for i in range(4)]
        report[name] = {"thresholds_from_2018_val": thresholds,
                        "all_days": eval17(p17, target, thresholds),
                        "attack_days_only": eval17(
                            p17[np.isin(target["days"], DAYS17[1:])],
                            {k: v[np.isin(target["days"], DAYS17[1:])]
                             for k, v in target.items()}, thresholds)}
        print(name, "F1", round(report[name]["all_days"]["mean_f1"], 4),
              "ROC", round(report[name]["all_days"]["mean_roc"], 4),
              "FPR", round(report[name]["all_days"]["mean_fpr"], 4),
              "onsets", report[name]["all_days"]["onsets"], flush=True)

    # in-domain reference: train Mon-Wed, val Thu, test Fri (2017 only)
    def cat(days):
        return {k: np.concatenate([seqs[d][k] for d in days]) for k in seqs["Monday"]}
    data17 = (cat(DAYS17[:3]), cat([DAYS17[3]]), cat([DAYS17[4]]))
    # evaluate() expects 2018 test day names; do manual threshold eval
    with mp.get_context("fork").Pool(4) as pool:
        results = pool.map(_train_predict,
                           [({"kind": "gru", "hidden": 64, "dropout": 0.2},
                             data17, data17[2], s) for s in SEEDS])
    pv = np.mean([r[0] for r in results], 0)
    p_fri = np.mean([r[1] for r in results], 0)
    thresholds = [choose_threshold(data17[1]["y"][:, i], pv[:, i])[0] for i in range(4)]
    report["gru_aggregate_indomain_2017"] = {
        "split": "train Mon-Wed, val Thu, test Fri",
        "thresholds_from_2017_val": thresholds,
        "friday": eval17(p_fri, data17[2], thresholds)}
    print("indomain Fri F1", round(report["gru_aggregate_indomain_2017"]["friday"]["mean_f1"], 4),
          "ROC", round(report["gru_aggregate_indomain_2017"]["friday"]["mean_roc"], 4), flush=True)
    report["decision_rows"] = [
        {"model": k, "f1": v["all_days"]["mean_f1"], "roc": v["all_days"]["mean_roc"],
         "val_roc": 0, "quiet": 0,
         "onsets": f"{v['all_days']['onsets']['caught']}/{v['all_days']['onsets']['total']}",
         "ece": v["all_days"]["mean_ece"], "episodes": v["all_days"]["episodes_h1"]}
        for k, v in report.items() if isinstance(v, dict) and "all_days" in v]
    write_report("cross_dataset_r5.json", report)


if __name__ == "__main__":
    main()
