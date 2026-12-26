"""Stage 2 packet ablations (Research Programme 2, ADR-0079 predeclared).

Dev only: primary train=covered 14/15/16 Feb, val=22/23 Feb; sensitivity
full 5-day train with 20/21 host+packet imputed (ADR-0042 handling), LR+GRU
arms A/B. Exposed test days never loaded. Champion untouched, no promotion.
Outputs reports/packet_stage2_ablations.json (+ score cache npz, gitignored
data dir). Exploratory: 2 validation days, per-day values primary.
"""
from __future__ import annotations

import json
import sys
import time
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
TRAIN_COV = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
             "Friday-16-02-2018"]
TRAIN_UNCOV = ["Tuesday-20-02-2018", "Wednesday-21-02-2018"]
VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
HORIZONS = [1, 2, 4, 10]           # steps of 30s = 30/60/120/300s
HSEC = [30, 60, 120, 300]
SEEDS = (42, 1, 7, 123, 2024)
GROUPS = {"ttl": PACKET[0:4], "window": PACKET[4:8], "frag": PACKET[8:11],
          "payload": PACKET[11:16], "scan": PACKET[16:20],
          "retrans": PACKET[20:22], "proto_mix": PACKET[22:24]}
ARMS = {  # blocks per state; mask appended where listed
    "A_flow_host": ["flow", "host", "mask"],
    "B_flow_host_packet": ["flow", "host", "mask", "packet"],
    "E_packet_only": ["packet"],
    "F_flow_packet": ["flow", "mask", "packet"],
    "G_flow_only": ["flow", "mask"],
}
RNG = np.random.default_rng(42)


def load_blocks(day, impute=None):
    states = pd.read_parquet(
        ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
    flow = states[AGG].to_numpy(np.float64)
    if impute is None:
        host = np.load(ROOT / f"data/host_graph_full/{day}_host_features.npy")
        pkt = np.load(ROOT / f"data/packet_features_full/{day}_packet_features.npy")
        mask = np.ones((len(states), 1))
    else:
        host = np.tile(impute["host"], (len(states), 1))
        pkt = np.tile(impute["packet"], (len(states), 1))
        mask = np.zeros((len(states), 1))
    assert host.shape == (len(states), 24) and pkt.shape == (len(states), 24)
    attack = (states["is_attack_mean"].to_numpy() > 0).astype(int)
    return {"flow": flow, "host": host.astype(np.float64),
            "packet": pkt.astype(np.float64), "mask": mask,
            "attack": attack, "states": states}


def sequences(blocks_by_day, days, arm_blocks, packet_override=None):
    Xs, ys, lasts, day_arr = [], [], [], []
    for d in days:
        b = blocks_by_day[d]
        parts = []
        for blk in arm_blocks:
            if blk == "packet" and packet_override is not None:
                parts.append(packet_override[d])
            else:
                parts.append(b[blk])
        M = np.hstack(parts)
        atk = b["attack"]
        n = len(M) - 10 - max(HORIZONS) + 1
        win = np.lib.stride_tricks.sliding_window_view(M, (10, M.shape[1]))[:, 0]
        Xs.append(np.ascontiguousarray(win[:n]))
        end = np.arange(n) + 9
        ys.append(np.column_stack([atk[end + h] for h in HORIZONS]))
        lasts.append(atk[end])
        day_arr += [d] * n
    return (np.concatenate(Xs), np.concatenate(ys).astype(float),
            np.concatenate(lasts), np.array(day_arr))


# ---------------------------------------------------------------- metrics --
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402


def ece(y, s, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        m = (s >= edges[i]) & (s < edges[i + 1] if i < bins - 1 else s <= 1)
        if m.sum():
            out += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(out)


def metrics(y, s, days):
    """y,s: (n,4). Per-horizon + mean + per-day primary PR-AUC."""
    per_h, prs = {}, []
    for j, sec in enumerate(HSEC):
        yj, sj = y[:, j], s[:, j]
        pr = float(average_precision_score(yj, sj))
        prs.append(pr)
        fp = int(((sj >= 0.5) & (yj == 0)).sum())
        n_ben = int((yj == 0).sum())
        per_h[f"{sec}s"] = {
            "pr_auc": pr, "prevalence": float(yj.mean()),
            "roc_auc": float(roc_auc_score(yj, sj)),
            "brier": float(np.mean((sj - yj) ** 2)), "ece": ece(yj, sj),
            "fpr_at_0p5": float(fp / max(n_ben, 1)),
            "false_alarms_per_benign_hour_at_0p5":
                float(fp / max(n_ben * 30 / 3600, 1e-9)),
            "alarm_rate_at_0p5": float((sj >= 0.5).mean())}
    per_day = {}
    for d in sorted(set(days)):
        m = days == d
        per_day[d] = float(np.mean([
            average_precision_score(y[m, j], s[m, j]) for j in range(4)]))
    return {"pr_auc_mean_horizons": float(np.mean(prs)),
            "pr_auc_per_day_mean_horizons": per_day,
            "per_horizon": per_h,
            "brier_mean": float(np.mean([per_h[f"{s}s"]["brier"] for s in HSEC])),
            "ece_mean": float(np.mean([per_h[f"{s}s"]["ece"] for s in HSEC]))}


def day_cluster_ci(y, s, days, reps=2000):
    """Degenerate with 2 days by construction; reported to show that."""
    uniq = sorted(set(days))
    vals = []
    for _ in range(reps):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(days == d)[0] for d in pick])
        vals.append(np.mean([average_precision_score(y[idx, j], s[idx, j])
                             for j in range(4)]))
    return {"ci95_day_cluster_bootstrap": [float(np.percentile(vals, 2.5)),
                                           float(np.percentile(vals, 97.5))],
            "note": "2 validation days: degenerate, per-day values primary"}


# ----------------------------------------------------------------- models --
def fit_tabular(kind, Xtr, ytr, Xva):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n, T, C = Xtr.shape
    Ftr, Fva = Xtr.reshape(n, -1), Xva.reshape(len(Xva), -1)
    scores = np.zeros((len(Xva), 4))
    models = []
    scaler = StandardScaler().fit(Ftr) if kind == "lr" else None
    for j in range(4):
        yj = ytr[:, j].astype(int)
        if kind == "lr":
            clf = LogisticRegression(max_iter=2000, alpha=1.0,
                                     class_weight="balanced")
            clf.fit(scaler.transform(Ftr), yj)
            scores[:, j] = clf.predict_proba(scaler.transform(Fva))[:, 1]
        elif kind == "rf":
            clf = RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, n_jobs=2,
                class_weight="balanced_subsample", random_state=42)
            clf.fit(Ftr, yj)
            scores[:, j] = clf.predict_proba(Fva)[:, 1]
        elif kind == "xgb":
            from xgboost import XGBClassifier
            spw = (yj == 0).sum() / max((yj == 1).sum(), 1)
            clf = XGBClassifier(n_estimators=400, max_depth=4,
                                learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=spw,
                                eval_metric="logloss", n_jobs=2,
                                random_state=42)
            clf.fit(Ftr, yj)
            scores[:, j] = clf.predict_proba(Fva)[:, 1]
        models.append(clf)
    return scores, models, scaler


def fit_gru(Xtr, ytr, Xva, seed):
    import torch
    from torch import nn
    torch.set_num_threads(2)  # 1.5-CPU VM: default threads thrash
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6
    Ztr = torch.tensor(((Xtr - mu) / sd).astype(np.float32))
    Zva = torch.tensor(((Xva - mu) / sd).astype(np.float32))
    Ytr = torch.tensor(ytr.astype(np.float32))

    class Net(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.proj = nn.Linear(c, 32)
            self.gru = nn.GRU(32, 64, num_layers=2, batch_first=True,
                              dropout=0.2)
            self.head = nn.Linear(64, 4)

        def forward(self, x):
            h, _ = self.gru(torch.relu(self.proj(x)))
            return self.head(h[:, -1])

    net = Net(Xtr.shape[2])
    n_params = sum(p.numel() for p in net.parameters())
    pos = Ytr.mean(0).clamp(0.01, 0.99)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(Ztr)
    for _ in range(25):
        perm = torch.randperm(n)
        net.train()
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(net(Ztr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        scores = torch.sigmoid(net(Zva)).numpy()
    return scores, net, (mu, sd), n_params


def gru_predict(net, norm, X):
    import torch
    mu, sd = norm
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(
            ((X - mu) / sd).astype(np.float32)))).numpy()


def main():
    t0 = time.time()
    blocks = {d: load_blocks(d) for d in TRAIN_COV + VAL}
    impute = {"host": np.concatenate([blocks[d]["host"] for d in TRAIN_COV]).mean(0),
              "packet": np.concatenate([blocks[d]["packet"] for d in TRAIN_COV]).mean(0)}
    for d in TRAIN_UNCOV:
        blocks[d] = load_blocks(d, impute=impute)

    out = {"protocol": "ADR-0079 predeclared; dev only; primary train "
                       "14/15/16 covered, val 22/23; test never loaded; "
                       "exploratory",
           "arms": {}, "probes": {}, "sensitivity_full_train": {}}
    cache = {}
    arm_data, arm_models = {}, {}
    ckpt_path = ROOT / "data/packet_stage2_checkpoint.json"
    scores_path = ROOT / "data/packet_stage2_scores_partial.npz"
    if ckpt_path.exists() and scores_path.exists():
        ck = json.loads(ckpt_path.read_text())
        out["arms"] = ck.get("arms", {})
        z = np.load(scores_path)
        cache = {k: z[k] for k in z.files}
        print("resumed checkpoint arms", list(out["arms"]), flush=True)
    def checkpoint():
        ckpt_path.write_text(json.dumps({"arms": out["arms"]}, indent=2))
        np.savez_compressed(scores_path, **cache)

    for arm, blks in ARMS.items():
        Xtr, ytr, _, dtr = sequences(blocks, TRAIN_COV, blks)
        Xva, yva, lastva, dva = sequences(blocks, VAL, blks)
        arm_data[arm] = (Xtr, ytr, Xva, yva, lastva, dva)
        if arm in out["arms"]:
            print(arm, "from checkpoint", flush=True)
            continue
        rec = {"channels": int(Xtr.shape[2]),
               "flattened_features": int(Xtr.shape[1] * Xtr.shape[2]),
               "n_train_seq": len(ytr), "n_val_seq": len(yva),
               "val_prevalence_per_horizon": yva.mean(0).tolist(),
               "models": {}}
        for kind in ("lr", "rf", "xgb"):
            s, models, scaler = fit_tabular(kind, Xtr, ytr, Xva)
            rec["models"][kind] = metrics(yva, s, dva)
            cache[f"{arm}_{kind}"] = s
            if arm == "B_flow_host_packet" and kind == "lr":
                arm_models["lr_B"] = (models, scaler)
            print(arm, kind, round(rec["models"][kind]["pr_auc_mean_horizons"], 4),
                  flush=True)
        seed_scores, nets, norms, npar = [], [], [], None
        for seed in SEEDS:
            s, net, norm, npar = fit_gru(Xtr, ytr, Xva, seed)
            seed_scores.append(s); nets.append(net); norms.append(norm)
        ens = np.mean(seed_scores, 0)
        per_seed = [metrics(yva, s, dva)["pr_auc_mean_horizons"]
                    for s in seed_scores]
        rec["models"]["gru_ens5"] = metrics(yva, ens, dva)
        rec["models"]["gru_ens5"].update(
            per_seed_pr_auc=per_seed,
            per_seed_mean=float(np.mean(per_seed)),
            per_seed_sd=float(np.std(per_seed)), n_params=int(npar))
        cache[f"{arm}_gru_ens5"] = ens
        if arm in ("A_flow_host", "B_flow_host_packet"):
            arm_models[f"gru_{arm[0]}"] = (nets, norms)
        rec["day_cluster"] = {
            k: day_cluster_ci(yva, cache[f"{arm}_{k}"], dva)
            for k in ("lr", "gru_ens5")}
        out["arms"][arm] = rec
        checkpoint()
        print(arm, "gru_ens5", round(rec["models"]["gru_ens5"]["pr_auc_mean_horizons"], 4),
              "per-seed sd", round(float(np.std(per_seed)), 4), flush=True)

    # paired per-day deltas B-A
    _, _, _, yva, lastva, dva = arm_data["A_flow_host"]
    out["paired_deltas_B_minus_A"] = {}
    for kind in ("lr", "rf", "xgb", "gru_ens5"):
        ma = out["arms"]["A_flow_host"]["models"][kind]
        mb = out["arms"]["B_flow_host_packet"]["models"][kind]
        out["paired_deltas_B_minus_A"][kind] = {
            "mean_horizons_delta": mb["pr_auc_mean_horizons"] - ma["pr_auc_mean_horizons"],
            "per_day_delta": {d: mb["pr_auc_per_day_mean_horizons"][d]
                              - ma["pr_auc_per_day_mean_horizons"][d] for d in VAL},
            "per_horizon_delta": {f"{s}s": mb["per_horizon"][f"{s}s"]["pr_auc"]
                                  - ma["per_horizon"][f"{s}s"]["pr_auc"] for s in HSEC}}

    # ---------------- probe 1: volume-residualised retrans (H2) ----------
    vol_host = ["log_coverage_packets", "log_distinct_src_all",
                "log_active_src_hosts", "log_edge_count"]
    def vol_matrix(day):
        b = blocks[day]
        cols = [b["host"][:, HOST.index(v)] for v in vol_host]
        cols.append(np.log1p(b["flow"][:, AGG.index("total_packets_sum")]))
        return np.column_stack(cols + [np.ones(len(b["attack"]))])
    from sklearn.linear_model import Ridge
    retrans_idx = [PACKET.index(f) for f in GROUPS["retrans"]]
    resid_pkt, raw_pkt = {}, {}
    Vtr = np.concatenate([vol_matrix(d) for d in TRAIN_COV])
    for d in TRAIN_COV + VAL:
        raw = np.zeros_like(blocks[d]["packet"])
        raw[:, retrans_idx] = blocks[d]["packet"][:, retrans_idx]
        raw_pkt[d] = raw[:, retrans_idx]
        res = np.zeros((len(blocks[d]["attack"]), len(retrans_idx)))
        for k, j in enumerate(retrans_idx):
            ytr_s = np.concatenate([blocks[t]["packet"][:, j] for t in TRAIN_COV])
            r = Ridge(alpha=1.0).fit(Vtr, ytr_s)
            res[:, k] = blocks[d]["packet"][:, j] - r.predict(vol_matrix(d))
        resid_pkt[d] = res
    probe1 = {}
    for name, override in (("A_plus_raw_retrans", raw_pkt),
                           ("A_plus_residualised_retrans", resid_pkt)):
        blks = ["flow", "host", "mask", "packet"]
        Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV, blks, override)
        Xva, yva2, _, dva2 = sequences(blocks, VAL, blks, override)
        s, _, _ = fit_tabular("lr", Xtr, ytr, Xva)
        probe1[name] = metrics(yva2, s, dva2)
        cache[f"probe1_{name}"] = s
        print("probe1", name, round(probe1[name]["pr_auc_mean_horizons"], 4), flush=True)
    probe1["A_reference_lr"] = out["arms"]["A_flow_host"]["models"]["lr"]
    out["probes"]["volume_residualised_retrans_H2"] = probe1

    # ---------------- probe 2: regularised / subset (H3) -----------------
    # mechanical subset rule on covered train only
    Ptr = np.concatenate([blocks[d]["packet"] for d in TRAIN_COV])
    Htr = np.concatenate([blocks[d]["host"] for d in TRAIN_COV])
    def spear(a, b):
        ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
        return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() and rb.std() else 0.0
    keep, dropped = [], {}
    for j, name in enumerate(PACKET):
        x = Ptr[:, j]
        zero_frac = float((x == 0).mean())
        vals, counts = np.unique(np.round(x, 6), return_counts=True)
        modal = float(counts.max() / len(x))
        max_host = max(abs(spear(x, Htr[:, k])) for k in range(24))
        reasons = []
        if zero_frac > 0.5: reasons.append(f"zero_frac={zero_frac:.2f}")
        if modal > 0.9: reasons.append(f"modal={modal:.2f}")
        if max_host > 0.85: reasons.append(f"max_host_spearman={max_host:.2f}")
        if reasons:
            dropped[name] = reasons
        else:
            keep.append(j)
    subset_pkt = {d: blocks[d]["packet"][:, keep] for d in TRAIN_COV + VAL}
    blks = ["flow", "host", "mask", "packet"]
    Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV, blks, subset_pkt)
    Xva, yva2, _, dva2 = sequences(blocks, VAL, blks, subset_pkt)
    s, _, _ = fit_tabular("lr", Xtr, ytr, Xva)
    subset_rec = {"kept_features": [PACKET[j] for j in keep],
                  "dropped": dropped, "lr": metrics(yva2, s, dva2)}
    print("probe2 subset kept", len(keep), round(subset_rec["lr"]["pr_auc_mean_horizons"], 4), flush=True)

    # elastic-net LR on B, C by leave-one-train-day-out CV (never val)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    XtrB, ytrB, XvaB, yvaB, _, dvaB = arm_data["B_flow_host_packet"]
    day_seqs = {}
    for d in TRAIN_COV:
        day_seqs[d] = sequences(blocks, [d], ARMS["B_flow_host_packet"])[:2]
    cv = {}
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        fold_pr = []
        for hold in TRAIN_COV:
            Xf = np.concatenate([day_seqs[d][0] for d in TRAIN_COV if d != hold])
            yf = np.concatenate([day_seqs[d][1] for d in TRAIN_COV if d != hold])
            Xh, yh = day_seqs[hold]
            sc = StandardScaler().fit(Xf.reshape(len(Xf), -1))
            prs = []
            for j in range(4):
                clf = LogisticRegression(solver="saga",
                                         l1_ratio=0.5, alpha=1.0/C, max_iter=1500,
                                         class_weight="balanced")
                clf.fit(sc.transform(Xf.reshape(len(Xf), -1)), yf[:, j].astype(int))
                sh = clf.predict_proba(sc.transform(Xh.reshape(len(Xh), -1)))[:, 1]
                prs.append(average_precision_score(yh[:, j], sh))
            fold_pr.append(float(np.mean(prs)))
        cv[str(C)] = {"lodo_pr_auc_per_fold": fold_pr,
                      "lodo_pr_auc_mean": float(np.mean(fold_pr))}
        print("probe2 elastic C", C, round(cv[str(C)]["lodo_pr_auc_mean"], 4), flush=True)
    best_C = max(cv, key=lambda c: cv[c]["lodo_pr_auc_mean"])
    sc = StandardScaler().fit(XtrB.reshape(len(XtrB), -1))
    s_el = np.zeros((len(XvaB), 4)); nnz = []
    for j in range(4):
        clf = LogisticRegression(solver="saga",
                                 l1_ratio=0.5, alpha=1.0/float(best_C), max_iter=1500,
                                 class_weight="balanced")
        clf.fit(sc.transform(XtrB.reshape(len(XtrB), -1)), ytrB[:, j].astype(int))
        s_el[:, j] = clf.predict_proba(sc.transform(XvaB.reshape(len(XvaB), -1)))[:, 1]
        nnz.append(int((np.abs(clf.coef_) > 1e-8).sum()))
    out["probes"]["regularised_subset_H3"] = {
        "subset_rule_lr": subset_rec,
        "elasticnet_lr_B": {"C_grid_lodo_cv": cv, "chosen_C": float(best_C),
                            "nonzero_coefs_per_horizon": nnz,
                            "val": metrics(yvaB, s_el, dvaB)},
        "A_reference_lr": out["arms"]["A_flow_host"]["models"]["lr"],
        "B_reference_lr": out["arms"]["B_flow_host_packet"]["models"]["lr"]}
    cache["probe2_elastic"] = s_el

    # ------------- group permutation + leave-one-group-out ----------------
    # channel offsets in B: flow24 host24 mask1 packet24 -> packet at 49
    perm = {"lr_B": {}, "gru_B_ens5": {}}
    base_lr = out["arms"]["B_flow_host_packet"]["models"]["lr"]["pr_auc_mean_horizons"]
    base_gru = out["arms"]["B_flow_host_packet"]["models"]["gru_ens5"]["pr_auc_mean_horizons"]
    if "lr_B" not in arm_models:
        _, models_lr, scaler_lr = fit_tabular(
            "lr", arm_data["B_flow_host_packet"][0],
            arm_data["B_flow_host_packet"][1],
            arm_data["B_flow_host_packet"][2])
        nets, norms = [], []
        for seed in SEEDS:
            _, net, norm, _ = fit_gru(arm_data["B_flow_host_packet"][0],
                                      arm_data["B_flow_host_packet"][1],
                                      arm_data["B_flow_host_packet"][2], seed)
            nets.append(net); norms.append(norm)
    else:
        models_lr, scaler_lr = arm_models["lr_B"]
        nets, norms = arm_models["gru_B"]
    for gname, feats in list(GROUPS.items()) + [("ALL_PACKET", PACKET)]:
        cols = [49 + PACKET.index(f) for f in feats]
        drops_lr, drops_gru = [], []
        for _ in range(20):
            Xp = XvaB.copy()
            for d in VAL:
                idx = np.where(dvaB == d)[0]
                Xp[np.ix_(idx, np.arange(10), cols)] = \
                    XvaB[np.ix_(RNG.permutation(idx), np.arange(10), cols)]
            Fp = scaler_lr.transform(Xp.reshape(len(Xp), -1))
            s_lr = np.column_stack([m.predict_proba(Fp)[:, 1] for m in models_lr])
            drops_lr.append(base_lr - metrics(yvaB, s_lr, dvaB)["pr_auc_mean_horizons"])
            s_gru = np.mean([gru_predict(n, nm, Xp) for n, nm in zip(nets, norms)], 0)
            drops_gru.append(base_gru - metrics(yvaB, s_gru, dvaB)["pr_auc_mean_horizons"])
        perm["lr_B"][gname] = {"mean_pr_auc_drop": float(np.mean(drops_lr)),
                               "sd": float(np.std(drops_lr)), "reps": 20}
        perm["gru_B_ens5"][gname] = {"mean_pr_auc_drop": float(np.mean(drops_gru)),
                                     "sd": float(np.std(drops_gru)), "reps": 20}
        print("perm", gname, round(perm["lr_B"][gname]["mean_pr_auc_drop"], 4),
              round(perm["gru_B_ens5"][gname]["mean_pr_auc_drop"], 4), flush=True)
    out["group_conditional_permutation_val"] = perm

    logo = {}
    for gname, feats in GROUPS.items():
        keep_idx = [j for j, f in enumerate(PACKET) if f not in feats]
        ov = {d: blocks[d]["packet"][:, keep_idx] for d in TRAIN_COV + VAL}
        Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV, blks, ov)
        Xva, yva2, _, dva2 = sequences(blocks, VAL, blks, ov)
        s, _, _ = fit_tabular("lr", Xtr, ytr, Xva)
        logo[gname] = metrics(yva2, s, dva2)
        print("logo", gname, round(logo[gname]["pr_auc_mean_horizons"], 4), flush=True)
    out["leave_one_group_out_lr"] = logo

    # ---------------- transition ablations (ADR-0079 weights) ------------
    weights = {"onset": 0.40, "sustained_attack": 0.30, "offset": 0.20,
               "sustained_benign": 0.10}
    def group_of(last, y1):
        return np.where((last == 0) & (y1 == 0), "sustained_benign",
               np.where((last == 0) & (y1 == 1), "onset",
               np.where((last == 1) & (y1 == 0), "offset",
                        "sustained_attack")))
    trans = {"weights_predeclared": weights, "models": {}}
    for kind in ("lr", "gru_ens5"):
        sA = cache[f"A_flow_host_{kind}"]; sB = cache[f"B_flow_host_packet_{kind}"]
        rec = {}
        for j, sec in enumerate(HSEC):
            g = group_of(lastva, yva[:, j].astype(int)) if j == 0 else \
                group_of(lastva, yva[:, 0].astype(int))
            # groups defined by +1 transition (ADR-0079); horizons scored within
            grows = {}
            for gname in weights:
                m = g == gname
                grows[gname] = {
                    "n": int(m.sum()), "prevalence_h": float(yva[m, j].mean()),
                    "mean_score_A": float(sA[m, j].mean()),
                    "mean_score_B": float(sB[m, j].mean()),
                    "brier_A_flow_host_error": float(np.mean((sA[m, j] - yva[m, j]) ** 2)),
                    "brier_B": float(np.mean((sB[m, j] - yva[m, j]) ** 2)),
                    "brier_delta_B_minus_A_packet_attributable":
                        float(np.mean((sB[m, j] - yva[m, j]) ** 2)
                              - np.mean((sA[m, j] - yva[m, j]) ** 2))}
            comp = {arm: float(sum(weights[g] * grows[g][f"brier_{arm}"]
                                    if arm == "B" else
                                    weights[g] * grows[g]["brier_A_flow_host_error"]
                                    for g in weights)) for arm in ("A", "B")}
            rec[f"{sec}s"] = {"groups": grows, "composite_weighted_brier": comp}
        trans["models"][kind] = rec
    out["transition_ablation"] = trans

    # ------------- sensitivity: full 5-day train, imputed 20/21 ----------
    for arm in ("A_flow_host", "B_flow_host_packet"):
        blks_arm = ARMS[arm]
        Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV + TRAIN_UNCOV, blks_arm)
        Xva, yva2, _, dva2 = sequences(blocks, VAL, blks_arm)
        s, _, _ = fit_tabular("lr", Xtr, ytr, Xva)
        seed_scores = [fit_gru(Xtr, ytr, Xva, seed)[0] for seed in SEEDS]
        ens = np.mean(seed_scores, 0)
        out["sensitivity_full_train"][arm] = {
            "n_train_seq": len(ytr), "lr": metrics(yva2, s, dva2),
            "gru_ens5": metrics(yva2, ens, dva2),
            "gru_per_seed_pr_auc": [metrics(yva2, x, dva2)["pr_auc_mean_horizons"]
                                    for x in seed_scores]}
        print("sensitivity", arm,
              round(out["sensitivity_full_train"][arm]["lr"]["pr_auc_mean_horizons"], 4),
              round(out["sensitivity_full_train"][arm]["gru_ens5"]["pr_auc_mean_horizons"], 4),
              flush=True)

    out["runtime_seconds"] = round(time.time() - t0, 1)
    (ROOT / "reports/packet_stage2_ablations.json").write_text(
        json.dumps(out, indent=2))
    np.savez_compressed(ROOT / "data/packet_stage2_scores.npz",
                        y_val=yva, last_attack=lastva, days=dva, **cache)
    print(json.dumps(out["paired_deltas_B_minus_A"], indent=2))
    print("done", out["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
