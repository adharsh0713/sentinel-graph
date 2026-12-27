"""Programme 3 additional investigation: flow expansion + packet
complementarity. Frozen preregistration:
docs/programme3/flow_packet_complementarity_preregistration.md
Exploratory only (no untouched confirmation surface). Dev days only;
exposed test never loaded. Existing packet/host artifacts reused;
expanded flow states computed from existing raw flow CSVs, cached
under data/programme3_cache/ (untracked)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.data_pipeline import correct_cic_12h_timestamps  # noqa: E402
from src.pipeline.host_packet_features import RARE_PORTS  # noqa: E402
from src.pipeline.m2_inference import FEATURES as F24  # noqa: E402

TRAIN = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
         "Tuesday-20-02-2018", "Wednesday-21-02-2018"]
VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
DAYS = TRAIN + VAL
HORIZONS = [1, 2, 4, 10]
CACHE = ROOT / "data/programme3_cache"
CACHE.mkdir(parents=True, exist_ok=True)

# raw column -> short name for expanded per-flow derivations
RAW = {
    "Timestamp": "ts", "Dst Port": "dst_port", "Protocol": "protocol",
    "Tot Fwd Pkts": "fwd_pkts", "Tot Bwd Pkts": "bwd_pkts",
    "TotLen Fwd Pkts": "fwd_bytes", "TotLen Bwd Pkts": "bwd_bytes",
    "FIN Flag Cnt": "fin", "PSH Flag Cnt": "psh", "URG Flag Cnt": "urg",
    "ECE Flag Cnt": "ece", "Flow IAT Mean": "iat_mean",
    "Flow IAT Std": "iat_std", "Flow IAT Max": "iat_max",
    "Fwd IAT Mean": "fwd_iat_mean", "Bwd IAT Mean": "bwd_iat_mean",
    "Fwd Pkt Len Mean": "fwd_len_mean", "Bwd Pkt Len Mean": "bwd_len_mean",
    "Pkt Len Std": "len_std", "Fwd Header Len": "fwd_hdr",
    "Bwd Header Len": "bwd_hdr", "Down/Up Ratio": "down_up",
    "Init Fwd Win Byts": "init_fwd_win", "Init Bwd Win Byts": "init_bwd_win",
    "Active Mean": "active_mean", "Idle Mean": "idle_mean",
    "Fwd Pkts/s": "fwd_pps", "Bwd Pkts/s": "bwd_pps",
    "Subflow Fwd Pkts": "sub_fwd_pkts",
}
# per-flow derived: name -> (source cols, fn) ; aggregated mean/max
def _rate(col):
    return lambda d: d[col] / d["_tot"].where(d["_tot"].ne(0))
def _log(col):
    return lambda d: np.log1p(d[col].clip(lower=0))
DERIVED = {
    "fin_rate": _rate("fin"), "psh_rate": _rate("psh"),
    "urg_rate": _rate("urg"), "ece_rate": _rate("ece"),
    "log_iat_mean": _log("iat_mean"), "log_iat_std": _log("iat_std"),
    "log_iat_max": _log("iat_max"), "log_fwd_iat_mean": _log("fwd_iat_mean"),
    "log_bwd_iat_mean": _log("bwd_iat_mean"),
    "fwd_len_mean": lambda d: d["fwd_len_mean"],
    "bwd_len_mean": lambda d: d["bwd_len_mean"],
    "len_std": lambda d: d["len_std"],
    "fwd_hdr_ratio": lambda d: d["fwd_hdr"] / d["fwd_bytes"].where(d["fwd_bytes"].ne(0)),
    "bwd_hdr_ratio": lambda d: d["bwd_hdr"] / d["bwd_bytes"].where(d["bwd_bytes"].ne(0)),
    "log_down_up": _log("down_up"), "log_init_fwd_win": _log("init_fwd_win"),
    "log_init_bwd_win": _log("init_bwd_win"),
    "log_active_mean": _log("active_mean"), "log_idle_mean": _log("idle_mean"),
    "log_fwd_pps": _log("fwd_pps"), "log_bwd_pps": _log("bwd_pps"),
    "subflow_fwd_share": lambda d: d["sub_fwd_pkts"] / d["_tot"].where(d["_tot"].ne(0)),
}
EXP_NAMES = [f"{n}_{op}" for n in DERIVED for op in ("mean", "max")] + [
    "dst_port_entropy", "log_distinct_dst_ports", "rare_port_flow_frac",
    "tcp_flow_frac", "udp_flow_frac", "icmp_flow_frac", "log_flow_count"]


def expanded_states(day: str, states: pd.DataFrame) -> np.ndarray:
    cache = CACHE / f"{day}_expanded.npy"
    if cache.exists():
        arr = np.load(cache)
        assert arr.shape == (len(states), len(EXP_NAMES)), arr.shape
        return arr
    raw = ROOT / "data/raw/CIC-IDS2018" / f"{day}_TrafficForML_CICFlowMeter.csv"
    # sufficient statistics per bin: sum, count(non-nan), max per derived
    n = len(states)
    t0 = states["timestamp"].iloc[0]
    sums = {k: np.zeros(n) for k in DERIVED}
    cnts = {k: np.zeros(n) for k in DERIVED}
    maxs = {k: np.full(n, -np.inf) for k in DERIVED}
    port_counts: list[Counter] = [Counter() for _ in range(n)]
    proto_counts = np.zeros((n, 3))  # tcp udp icmp
    flow_counts = np.zeros(n)
    rare_counts = np.zeros(n)
    for chunk in pd.read_csv(raw, usecols=list(RAW), chunksize=400_000,
                             low_memory=False, encoding="utf-8-sig"):
        chunk = chunk.rename(columns=RAW)
        chunk = chunk[chunk["ts"].astype(str).str.strip().str.casefold() != "timestamp"]
        ts = pd.to_datetime(chunk["ts"].astype(str).str.strip(),
                            errors="coerce", dayfirst=True)
        ts = correct_cic_12h_timestamps(ts)
        ok = ts.notna().to_numpy()
        chunk, ts = chunk[ok], ts[ok]
        bins = ((ts - t0).dt.total_seconds() // 30).to_numpy(dtype=int)
        keep = (bins >= 0) & (bins < n)
        chunk, bins = chunk[keep], bins[keep]
        for c in chunk.columns:
            if c != "ts":
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan)
        chunk["_tot"] = chunk["fwd_pkts"] + chunk["bwd_pkts"]
        for name, fn in DERIVED.items():
            v = fn(chunk).to_numpy(dtype=float)
            good = np.isfinite(v)
            np.add.at(sums[name], bins[good], v[good])
            np.add.at(cnts[name], bins[good], 1.0)
            np.maximum.at(maxs[name], bins[good], v[good])
        ports = chunk["dst_port"].to_numpy()
        protos = chunk["protocol"].to_numpy()
        np.add.at(flow_counts, bins, 1.0)
        for i, pv in enumerate((6, 17, 1)):
            np.add.at(proto_counts[:, i], bins[protos == pv], 1.0)
        okp = np.isfinite(ports)
        rare = okp & np.isin(ports, list(RARE_PORTS))
        np.add.at(rare_counts, bins[rare], 1.0)
        grp = pd.DataFrame({"b": bins[okp],
                            "p": ports[okp].astype(int)}).value_counts()
        for (b, p), c in grp.items():
            port_counts[b][p] += int(c)
    cols = []
    for name in DERIVED:
        mean = np.where(cnts[name] > 0, sums[name] / np.maximum(cnts[name], 1), np.nan)
        mx = np.where(np.isfinite(maxs[name]), maxs[name], np.nan)
        cols += [mean, mx]
    ent = np.zeros(n); distinct = np.zeros(n)
    for i, c in enumerate(port_counts):
        if c:
            p = np.array(list(c.values()), dtype=float)
            p /= p.sum()
            ent[i] = -(p * np.log(p)).sum()
            distinct[i] = len(c)
    fc = np.maximum(flow_counts, 1)
    cols += [ent, np.log1p(distinct), rare_counts / fc,
             proto_counts[:, 0] / fc, proto_counts[:, 1] / fc,
             proto_counts[:, 2] / fc, np.log1p(flow_counts)]
    arr = np.column_stack(cols).astype(np.float32)
    empty = states["flow_count"].to_numpy() == 0
    arr[empty] = 0.0
    np.save(cache, arr)
    return arr


def load_day(day: str) -> dict:
    states = pd.read_parquet(
        ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
    f24 = states[F24].to_numpy(dtype=np.float32)
    exp = expanded_states(day, states)
    host_path = ROOT / "data/host_packet_features" / f"{day}_v2.npy"
    if not host_path.exists():
        host_path = ROOT / "data/host_packet_features" / f"{day}.npy"
    if host_path.exists():
        host = np.load(host_path).astype(np.float32)
        mask = np.ones((len(states), 1), np.float32)
    else:
        host = np.full((len(states), 24), np.nan, np.float32)
        mask = np.zeros((len(states), 1), np.float32)
    pkt_path = ROOT / "data/packet_features_full" / f"{day}_packet_features.npy"
    if pkt_path.exists():
        pkt = np.load(pkt_path).astype(np.float32)
        pmask = np.ones((len(states), 1), np.float32)
    else:
        pkt = np.full((len(states), 24), np.nan, np.float32)
        pmask = np.zeros((len(states), 1), np.float32)
    attack = (states["is_attack_mean"].to_numpy() > 0).astype(int)
    return {"f24": f24, "exp": exp, "host": host, "mask": mask,
            "pkt": pkt, "pmask": pmask, "attack": attack,
            "flow_count": states["flow_count"].to_numpy()}


ARMS = {
    "F24+H": ["f24", "host", "mask"],
    "Fexp+H": ["f24", "exp", "host", "mask"],
    "F24+H+P": ["f24", "host", "mask", "pkt", "pmask"],
    "Fexp+H+P": ["f24", "exp", "host", "mask", "pkt", "pmask"],
    "Fexp+P": ["f24", "exp", "pkt", "pmask"],
}


def sequences(days_data: dict, days: list[str], arm: str):
    Xs, ys, ds = [], [], []
    for day in days:
        d = days_data[day]
        X = np.concatenate([d[k] for k in ARMS[arm]], axis=1)
        n = len(X) - 10 - 10 + 1
        idx = np.arange(n)[:, None] + np.arange(10)[None, :]
        Xs.append(X[idx].reshape(n, -1))
        ys.append(np.column_stack(
            [d["attack"][9 + h:9 + h + n] for h in HORIZONS]))
        ds += [day] * n
    return (np.concatenate(Xs).astype(np.float64),
            np.concatenate(ys), np.array(ds))


def impute_scale(Xtr, Xev):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xev = np.where(np.isfinite(Xev), Xev, med)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xev)


def fit_lr(Xtr, ytr, Xev):
    out = np.zeros((len(Xev), 4))
    for j in range(4):
        clf = LogisticRegression(solver="lbfgs", class_weight="balanced",
                                 max_iter=1000, random_state=42)
        clf.fit(Xtr, ytr[:, j])
        out[:, j] = clf.predict_proba(Xev)[:, 1]
    return out


def fit_elastic(Xtr, ytr, dtr, Xev):
    # alpha by leave-one-train-day-out, mean PR-AUC over horizons
    best, best_score = None, -1
    for alpha in (1e-5, 1e-4, 1e-3):
        scores = []
        for hold in sorted(set(dtr)):
            mtr, mho = dtr != hold, dtr == hold
            a, b = impute_scale(Xtr[mtr], Xtr[mho])
            for j in range(4):
                if ytr[mho, j].sum() == 0:
                    continue
                clf = SGDClassifier(loss="log_loss", penalty="elasticnet",
                                    l1_ratio=0.5, alpha=alpha, max_iter=200,
                                    class_weight="balanced", random_state=42)
                clf.fit(a, ytr[mtr, j])
                scores.append(average_precision_score(
                    ytr[mho, j], clf.predict_proba(b)[:, 1]))
        if np.mean(scores) > best_score:
            best, best_score = alpha, float(np.mean(scores))
    a, b = impute_scale(Xtr, Xev)
    out = np.zeros((len(Xev), 4))
    for j in range(4):
        clf = SGDClassifier(loss="log_loss", penalty="elasticnet",
                            l1_ratio=0.5, alpha=best, max_iter=200,
                            class_weight="balanced", random_state=42)
        clf.fit(a, ytr[:, j])
        out[:, j] = clf.predict_proba(b)[:, 1]
    return out, best


def pr_mean(y, p):
    return float(np.mean([average_precision_score(y[:, j], p[:, j])
                          for j in range(4)]))


def main():
    days_data = {d: load_day(d) for d in DAYS}
    report = {"protocol": "preregistration 2026-12-27, exploratory dev only",
              "expanded_channels": len(EXP_NAMES), "arms": {}}
    # correlation diagnostics on train states: expanded vs f24/host/pkt max |rho|
    tr = TRAIN[:3]  # covered days for host/pkt
    exp_all = np.concatenate([days_data[d]["exp"] for d in tr])
    corr = {}
    for name, key in [("f24", "f24"), ("host", "host"), ("pkt", "pkt")]:
        ref = np.concatenate([days_data[d][key] for d in tr])
        vals = []
        for j in range(exp_all.shape[1]):
            a = exp_all[:, j]
            ok = np.isfinite(a)
            if ok.sum() < 100 or np.nanstd(a) == 0:
                vals.append(np.nan); continue
            cs = []
            for k in range(ref.shape[1]):
                b = ref[:, k]
                m = ok & np.isfinite(b)
                if m.sum() > 100 and np.std(b[m]) > 0:
                    cs.append(abs(np.corrcoef(a[m], b[m])[0, 1]))
            vals.append(max(cs) if cs else np.nan)
        corr[name] = {EXP_NAMES[j]: (None if not np.isfinite(vals[j])
                                     else round(float(vals[j]), 3))
                      for j in range(len(EXP_NAMES))}
    report["expanded_max_abs_corr_train_covered_days"] = corr

    for arm in ARMS:
        Xtr, ytr, dtr = sequences(days_data, TRAIN, arm)
        Xva, yva, dva = sequences(days_data, VAL, arm)
        a, b = impute_scale(Xtr, Xva)
        p_lr = fit_lr(a, ytr, b)
        p_el, alpha = fit_elastic(Xtr, ytr, dtr, Xva)
        entry = {"n_features_flat": int(Xtr.shape[1]),
                 "elastic_alpha": alpha,
                 "val_pr_auc_lr": pr_mean(yva, p_lr),
                 "val_pr_auc_elastic": pr_mean(yva, p_el),
                 "val_pr_per_horizon_lr": [
                     float(average_precision_score(yva[:, j], p_lr[:, j]))
                     for j in range(4)],
                 "val_roc_lr": float(np.mean([
                     roc_auc_score(yva[:, j], p_lr[:, j]) for j in range(4)])),
                 "per_day_val_pr_lr": {
                     d: pr_mean(yva[dva == d], p_lr[dva == d]) for d in VAL}}
        # false alarms per benign hour, h1, threshold 0.5: benign windows
        benign = yva[:, 0] == 0
        entry["val_false_alarms_per_benign_hour_h1_lr"] = float(
            (p_lr[benign, 0] >= 0.5).mean() * 120)
        # LODO over 7 dev days, LR only (elastic budget stated in report)
        lodo = {}
        for hold in DAYS:
            rest = [d for d in DAYS if d != hold]
            Xa, ya, _ = sequences(days_data, rest, arm)
            Xb, yb, _ = sequences(days_data, [hold], arm)
            if yb.sum() == 0:
                continue
            aa, bb = impute_scale(Xa, Xb)
            lodo[hold] = pr_mean(yb, fit_lr(aa, ya, bb))
        entry["lodo_pr_lr"] = lodo
        entry["lodo_mean_pr_lr"] = float(np.mean(list(lodo.values())))
        report["arms"][arm] = entry
        print(arm, entry["n_features_flat"],
              "valLR", round(entry["val_pr_auc_lr"], 4),
              "valEl", round(entry["val_pr_auc_elastic"], 4),
              "lodo", round(entry["lodo_mean_pr_lr"], 4), flush=True)

    # persistence on val: last observed attack as score
    pers = []
    for d in VAL:
        atk = days_data[d]["attack"]
        n = len(atk) - 19
        pers.append(np.tile(atk[9:9 + n][:, None], (1, 4)))
    _, yva, _ = sequences(days_data, VAL, "F24+H")
    report["persistence_val_pr"] = pr_mean(yva, np.concatenate(pers).astype(float))

    def delta(a, b, key="val_pr_auc_lr"):
        return report["arms"][a][key] - report["arms"][b][key]
    report["deltas"] = {
        "expanded_flow_val_lr": delta("Fexp+H", "F24+H"),
        "packet_given_F24H_val_lr": delta("F24+H+P", "F24+H"),
        "packet_given_FexpH_central_val_lr": delta("Fexp+H+P", "Fexp+H"),
        "interaction_val_lr": delta("Fexp+H+P", "Fexp+H") - delta("F24+H+P", "F24+H"),
        "expanded_flow_val_elastic": delta("Fexp+H", "F24+H", "val_pr_auc_elastic"),
        "packet_given_FexpH_central_val_elastic": delta(
            "Fexp+H+P", "Fexp+H", "val_pr_auc_elastic"),
        "expanded_flow_lodo_lr": delta("Fexp+H", "F24+H", "lodo_mean_pr_lr"),
        "packet_given_FexpH_central_lodo_lr": delta(
            "Fexp+H+P", "Fexp+H", "lodo_mean_pr_lr"),
    }
    # day-clustered bootstrap of central LODO delta (7 days, exploratory)
    rng = np.random.default_rng(42)
    days_lodo = sorted(report["arms"]["Fexp+H"]["lodo_pr_lr"])
    dvec = np.array([report["arms"]["Fexp+H+P"]["lodo_pr_lr"][d]
                     - report["arms"]["Fexp+H"]["lodo_pr_lr"][d]
                     for d in days_lodo])
    boots = [dvec[rng.integers(0, len(dvec), len(dvec))].mean()
             for _ in range(10000)]
    report["central_lodo_day_deltas"] = dict(zip(days_lodo, dvec.tolist()))
    report["central_lodo_bootstrap_ci95"] = [
        float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out = ROOT / "reports/programme3_flow_complementarity.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["deltas"], indent=2))
    print("central LODO CI", report["central_lodo_bootstrap_ci95"])
    print("persistence val PR", report["persistence_val_pr"])


if __name__ == "__main__":
    main()
