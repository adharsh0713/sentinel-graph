"""Stage 2 post-hoc controls (labelled exploratory, not predeclared).

Run after ADR-0079 primary results to check two confounds before Stage 3:
1. Elastic-net control on arm A (same LODO C-selection as probe 2 on B):
   elastic regularisation also shrinks flow/host coefficients, so B-elastic
   vs A-plain cannot attribute any gain to packet features.
2. A+C concat feasibility: state-pooled (mean+max over 6 subwindows) C
   summaries from the bounded sampled-host extraction appended to A,
   LR + GRU ens5. Coverage bound failed (~1% packets), so this is a
   feasibility signal only, never an incremental claim.
Dev only, test never loaded, champion untouched.
Output: reports/packet_stage2_controls.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.packet_stage2_ablations import (  # noqa: E402
    ARMS, TRAIN_COV, VAL, fit_gru, fit_tabular, load_blocks, metrics,
    sequences)

SEEDS = (42, 1, 7, 123, 2024)


def elastic_arm(blocks, arm):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    blks = ARMS[arm]
    day_seqs = {d: sequences(blocks, [d], blks)[:2] for d in TRAIN_COV}
    Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV, blks)
    Xva, yva, _, dva = sequences(blocks, VAL, blks)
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
                clf = LogisticRegression(solver="saga", l1_ratio=0.5,
                                         alpha=1.0 / C, max_iter=1500,
                                         class_weight="balanced")
                clf.fit(sc.transform(Xf.reshape(len(Xf), -1)), yf[:, j].astype(int))
                sh = clf.predict_proba(sc.transform(Xh.reshape(len(Xh), -1)))[:, 1]
                prs.append(average_precision_score(yh[:, j], sh))
            fold_pr.append(float(np.mean(prs)))
        cv[str(C)] = float(np.mean(fold_pr))
        print("elastic", arm, "C", C, round(cv[str(C)], 4), flush=True)
    best_C = max(cv, key=cv.get)
    sc = StandardScaler().fit(Xtr.reshape(len(Xtr), -1))
    s = np.zeros((len(Xva), 4)); nnz = []
    for j in range(4):
        clf = LogisticRegression(solver="saga", l1_ratio=0.5,
                                 alpha=1.0 / float(best_C), max_iter=1500,
                                 class_weight="balanced")
        clf.fit(sc.transform(Xtr.reshape(len(Xtr), -1)), ytr[:, j].astype(int))
        s[:, j] = clf.predict_proba(sc.transform(Xva.reshape(len(Xva), -1)))[:, 1]
        nnz.append(int((np.abs(clf.coef_) > 1e-8).sum()))
    return {"lodo_cv_mean_pr_auc": cv, "chosen_C": float(best_C),
            "nonzero_coefs_per_horizon": nnz, "val": metrics(yva, s, dva)}


def main():
    blocks = {d: load_blocks(d) for d in TRAIN_COV + VAL}
    out = {"protocol": "post-hoc exploratory controls; dev only; "
                       "not predeclared in ADR-0079; no selection claim"}
    out["elastic_A_control"] = elastic_arm(blocks, "A_flow_host")
    print("elastic A val", out["elastic_A_control"]["val"]["pr_auc_mean_horizons"],
          flush=True)

    # A + C pooled concat feasibility
    z = np.load(ROOT / "data/packet_stage2_cd.npz")
    c_pooled = {}
    for d in TRAIN_COV + VAL:
        C = z[f"C_{d}"]  # (states, 6, 24)
        c_pooled[d] = np.hstack([C.mean(1), C.max(1)])  # 48 channels
    blks = ["flow", "host", "mask", "packet"]  # packet slot = C pooled
    Xtr, ytr, _, _ = sequences(blocks, TRAIN_COV, blks, c_pooled)
    Xva, yva, _, dva = sequences(blocks, VAL, blks, c_pooled)
    s_lr, _, _ = fit_tabular("lr", Xtr, ytr, Xva)
    seed_scores = [fit_gru(Xtr, ytr, Xva, seed)[0] for seed in SEEDS]
    ens = np.mean(seed_scores, 0)
    out["A_plus_Cpooled_concat_feasibility"] = {
        "channels": int(Xtr.shape[2]),
        "note": "C from ~1% sampled-host coverage; feasibility only",
        "lr": metrics(yva, s_lr, dva),
        "gru_ens5": metrics(yva, ens, dva),
        "gru_per_seed_pr_auc": [metrics(yva, s, dva)["pr_auc_mean_horizons"]
                                for s in seed_scores]}
    print("A+C lr", out["A_plus_Cpooled_concat_feasibility"]["lr"]["pr_auc_mean_horizons"],
          "gru", out["A_plus_Cpooled_concat_feasibility"]["gru_ens5"]["pr_auc_mean_horizons"],
          flush=True)
    (ROOT / "reports/packet_stage2_controls.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:3000])


if __name__ == "__main__":
    main()
