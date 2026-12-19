"""Full-coverage retrain (ADR-0030 completion): GNN + SentinelNet/GRU+host.

Identical locked protocol to the subset runs, only the host/graph source
changes from the PCAP subset to full coverage (3,558/3,558 entries,
8 days; Tue-20/Wed-21 remain uncovered train days, host block
train-mean imputed + coverage mask, ADR-0023 handling):

- GRU+host and SentinelNet (champion recipe, onset_weight=0): same arms
  as reports/coverage_feature_retest.json (*_full), host features from
  data/host_graph_full/<day>_host_features.npy instead of the subset
  cache. 5 seeds, 20 epochs, thresholds on validation at FPR<=5%.
- Temporal GNN: same architecture/loop as programme gnn_multiseed
  (20 epochs, best-val-loss checkpoint, 3/2/3 days), graphs from
  data/host_graph_full/<day>_graph.npz. The forward pass is computed
  over involved nodes only (edge endpoints + nonzero-feature nodes);
  uninvolved nodes contribute their exact constant embedding to the
  sum/max pooling, so results are identical to the dense forward
  (verified in _check_sparse_equivalence before training).

No test tuning, no champion promotion/swap: challenger evidence only.
Writes reports/full_coverage_retrain.json with subset comparison.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.programme_gru_host_own import (  # noqa: E402
    DAYS, SEEDS, decision_row, evaluate, run_seeds, strip_private, summarise)
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402

FULL = ROOT / "data/host_graph_full"
TRAIN_GNN = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
             "Friday-16-02-2018"]


# ------------------------------------------------------------ host arms ----
def full_host_features(day: str, states) -> np.ndarray:
    arr = np.load(FULL / f"{day}_host_features.npy")
    assert arr.shape == (len(states), len(HOST_FEATURES)), (day, arr.shape)
    return arr


def host_arms() -> dict:
    prog.day_host_features = full_host_features
    data = prog.load_data(10, 30, augmented=True)
    out = {
        "gru_host_full_coverage": run_seeds(
            {"kind": "gru", "hidden": 64, "dropout": 0.2}, data,
            label="FC gru-host"),
        "sentinelnet_full_coverage": run_seeds(
            {"kind": "sentinelnet", "kwargs": {}}, data,
            label="FC sentinelnet", onset_weight=0.0),
    }
    return out


# ------------------------------------------------------------------ GNN ----
def load_graph_day(day: str) -> dict:
    """Precompute involved-node sparse representation per state."""
    with np.load(FULL / f"{day}_graph.npz") as d:
        nf = np.nan_to_num(np.log1p(d["node_features"]) / 5.0).astype(np.float32)
        es, ei = d["edge_state"], d["edge_index"].astype(np.int64)
        labels, intensity = d["labels"], d["intensity"]
    n_states, n_nodes, _ = nf.shape
    order = np.argsort(es, kind="stable")
    es, ei = es[order], ei[order]
    bounds = np.searchsorted(es, np.arange(n_states + 1))
    active = np.abs(nf).sum(2) > 0
    states = []
    for s in range(n_states):
        edges = ei[bounds[s]:bounds[s + 1]]
        involved = np.union1d(np.flatnonzero(active[s]),
                              np.unique(edges) if len(edges) else
                              np.empty(0, np.int64))
        remap = np.full(n_nodes, -1, np.int64)
        remap[involved] = np.arange(len(involved))
        states.append({
            "feats": nf[s, involved],
            "edges": remap[edges] if len(edges) else
                     np.empty((0, 2), np.int64),
            "n_involved": len(involved),
        })
    return {"states": states, "labels": labels, "intensity": intensity,
            "n_nodes": n_nodes, "node_features": nf}


def gnn_sequences(labels: np.ndarray):
    from scripts.benchmark_gnn import HORIZONS, SEQ
    n = len(labels)
    starts = np.arange(0, n - SEQ - max(HORIZONS) + 1)
    targets = np.stack([[labels[s + SEQ - 1 + h] for h in HORIZONS]
                        for s in starts])
    onset = np.array([1 if labels[s + SEQ - 1] == 0 and labels[s + SEQ] == 1
                      else 0 for s in starts])
    return starts, targets, onset


def sparse_forward(model, data, samples):
    """Exact-equivalent TemporalGNN forward over involved nodes only."""
    from scripts.benchmark_gnn import SEQ
    graphs = [data[day]["states"][s + t] for day, s in samples
              for t in range(SEQ)]
    n_nodes = data[samples[0][0]]["n_nodes"]
    feats = np.concatenate([g["feats"] for g in graphs]) \
        if graphs else np.empty((0, 18), np.float32)
    counts = np.array([g["n_involved"] for g in graphs])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    edge_parts = [g["edges"] + offsets[i] for i, g in enumerate(graphs)
                  if len(g["edges"])]
    x = torch.tensor(feats)
    h = torch.relu(model.lin1(x))
    if edge_parts:
        ei = torch.tensor(np.concatenate(edge_parts))
        agg = torch.zeros_like(h)
        agg.index_add_(0, ei[:, 1], h[ei[:, 0]])
        agg.index_add_(0, ei[:, 0], h[ei[:, 1]])
        deg = torch.zeros(h.size(0), 1)
        deg.index_add_(0, ei[:, 1], torch.ones(len(ei), 1))
        deg.index_add_(0, ei[:, 0], torch.ones(len(ei), 1))
        h = torch.relu(model.lin2(h + agg / deg.clamp(min=1)))
        inactive = torch.relu(model.lin2(torch.relu(
            model.lin1(torch.zeros(1, x.size(1))))))[0]
    else:
        inactive = torch.relu(model.lin1(torch.zeros(1, x.size(1))))[0]
    seg = torch.tensor(np.repeat(np.arange(len(graphs)), counts))
    pooled_sum = torch.zeros(len(graphs), h.size(1))
    pooled_sum.index_add_(0, seg, h)
    pooled_sum = pooled_sum + inactive * torch.tensor(
        (n_nodes - counts).astype(np.float32)).unsqueeze(1)
    pooled_max = inactive.repeat(len(graphs), 1).clone()
    pooled_max.index_reduce_(0, seg, h, "amax", include_self=True)
    pooled = torch.cat([pooled_sum / 10.0, pooled_max], dim=1)
    pooled = pooled.reshape(len(samples), SEQ, -1)
    out, _ = model.gru(pooled)
    return model.head(out[:, -1])


def _check_sparse_equivalence(data) -> float:
    from scripts.benchmark_gnn import TemporalGNN, batch, prepare
    torch.manual_seed(0)
    model = TemporalGNN(18)
    model.eval()
    # dense reference needs raw node_features/edges_by_state layout
    ref = {}
    for day in TRAIN_GNN[:1]:
        with np.load(FULL / f"{day}_graph.npz") as d:
            ref[day] = {k: np.asarray(d[k]) for k in d}
        edges = [np.empty((0, 2), dtype=np.int64)] * len(ref[day]["labels"])
        es, ei = ref[day]["edge_state"], ref[day]["edge_index"].astype(np.int64)
        order = np.argsort(es, kind="stable")
        es, ei = es[order], ei[order]
        bounds = np.searchsorted(es, np.arange(len(ref[day]["labels"]) + 1))
        ref[day]["edges_by_state"] = [ei[bounds[i]:bounds[i + 1]]
                                      for i in range(len(ref[day]["labels"]))]
    samples = [(TRAIN_GNN[0], s) for s in (0, 100, 500)]
    with torch.no_grad():
        feats, edges = batch(ref, samples, None, None)
        dense = model(feats, edges)
        sparse = sparse_forward(model, data, samples)
    diff = float((dense - sparse).abs().max())
    print("sparse-vs-dense max logit diff", diff, flush=True)
    assert diff < 1e-4, diff
    return diff


def _gnn_seed(args):
    seed, data, samples, targets = args
    # Per-seed prediction cache (gitignored): a timed-out keeper run
    # resumes from finished seeds instead of retraining all five.
    cache = FULL / f"gnn_seed_{seed}.npz"
    if cache.exists():
        with np.load(cache) as d:
            print("FC gnn seed", seed, "from cache", flush=True)
            return d["val"], d["test"]
    torch.set_num_threads(1)
    from scripts.benchmark_gnn import TemporalGNN
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalGNN(18)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y_train = torch.tensor(targets["train"].astype(np.float32))
    pos = y_train.mean(0).clamp(0.01, 0.99)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)

    def predict(split):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(samples[split]), 32):
                out.append(torch.sigmoid(sparse_forward(
                    model, data, samples[split][i:i + 32])).numpy())
        return np.concatenate(out)

    best_val, best_state = 1e9, None
    rng = np.random.default_rng(seed)
    for epoch in range(20):
        model.train()
        order = rng.permutation(len(samples["train"]))
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            loss = loss_fn(sparse_forward(
                model, data, [samples["train"][j] for j in idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_p = predict("val")
        val_loss = float(nn.BCELoss()(
            torch.tensor(val_p),
            torch.tensor(targets["val"].astype(np.float32))))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print("FC gnn seed", seed, "epoch", epoch,
              "val", round(val_loss, 4), flush=True)
    model.load_state_dict(best_state)
    val_p, test_p = predict("val"), predict("test")
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, val=val_p, test=test_p)
    tmp.rename(cache)
    return val_p, test_p


def gnn_full() -> dict:
    import multiprocessing as mp
    days = TRAIN_GNN + DAYS["val"] + DAYS["test"]
    data = {d: load_graph_day(d) for d in days}
    _check_sparse_equivalence(data)
    samples, targets, onsets, day_ids = {}, {}, {}, {}
    for split, split_days in (("train", TRAIN_GNN), ("val", DAYS["val"]),
                              ("test", DAYS["test"])):
        samples[split], tg, on, di = [], [], [], []
        for day in split_days:
            starts, t, o = gnn_sequences(data[day]["labels"])
            samples[split] += [(day, int(s)) for s in starts]
            tg.append(t)
            on.append(o)
            di += [day] * len(starts)
        targets[split] = np.concatenate(tg)
        onsets[split] = np.concatenate(on)
        day_ids[split] = np.array(di)
    for d in days:  # dense features no longer needed
        data[d].pop("node_features", None)
    t0 = time.time()
    # 2 workers: the VM shares ~1.5 CPUs, 4 workers only add contention
    # (measured 2026-12-19: 4 seeds reached epoch 16/20 in 55 min).
    with mp.get_context("fork").Pool(min(2, len(SEEDS))) as pool:
        results = pool.map(_gnn_seed,
                           [(s, data, samples, targets) for s in SEEDS])
    print("FC gnn wall", round(time.time() - t0), "s", flush=True)
    val_d = {"y": targets["val"].astype(np.float32)}
    test_d = {"y": targets["test"].astype(np.float32),
              "days": day_ids["test"], "onset": onsets["test"]}
    runs = [evaluate(pv, pt, val_d, test_d) for pv, pt in results]
    for seed, r in zip(SEEDS, runs):
        print("FC gnn seed", seed, "F1", round(r["mean_test_f1"], 4),
              "ROC", round(r["mean_test_roc_auc"], 4), flush=True)
    ensemble = evaluate(np.mean([r[0] for r in results], 0),
                        np.mean([r[1] for r in results], 0), val_d, test_d)
    return {"coverage": "full coverage 3558/3558 entries, 474 internal "
                        "hosts + EXTERNAL, 3/2/3 days (Tue-20/Wed-21 "
                        "uncovered), 30s graph grid, same windows as "
                        "subset GNN",
            "seeds": list(SEEDS), **summarise(runs), "ensemble": ensemble}


def subset_rows() -> dict:
    cov = json.loads((ROOT / "reports/coverage_feature_retest.json").read_text())
    host = json.loads((ROOT / "reports/host_programme.json").read_text())
    return {
        "gru_host_subset": decision_row("GRU+host subset ensemble",
                                        cov["gru_host_full"]),
        "sentinelnet_subset_champion_recipe": decision_row(
            "SentinelNet subset ensemble (champion recipe)",
            cov["sentinelnet_full"]),
        "gnn_subset": decision_row("Temporal GNN subset ensemble",
                                   host["b2_gnn"]),
    }


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    coverage = json.loads((ROOT / "reports/pcap_full_coverage.json").read_text())
    assert all(v["coverage_fraction"] == 1.0
               for v in coverage["days"].values()), coverage
    report = {"protocol": (
        "Full-coverage retrain on ADR-0030 completion. Locked protocol "
        "unchanged: chronological 5/2/3 day splits for GRU/SentinelNet "
        "(3/2/3 for GNN, Tue-20/Wed-21 have no PCAP), horizons "
        "30/60/120/300s, 20 epochs, 5 seeds (42,1,7,123,2024), "
        "per-horizon thresholds on validation at FPR<=5%, class-weighted "
        "BCE + 2*L1 intensity (GNN: BCE pos_weight only, as subset), "
        "train-only normalisation, host block for uncovered train days "
        "train-mean imputed + coverage mask. Only change vs subset arms: "
        "host features/graphs from full-coverage extraction "
        "(3558/3558 entries). No test tuning; no champion promotion."),
        "coverage_report": coverage}
    if which in ("all", "host"):
        report.update(host_arms())
    if which in ("all", "gnn"):
        report["gnn_full_coverage"] = gnn_full()
    report["subset_comparison"] = subset_rows()
    out = ROOT / "reports/full_coverage_retrain.json"
    if out.exists() and which != "all":
        prior = json.loads(out.read_text())
        for k, v in prior.items():
            report.setdefault(k, v)
    arms = [("GRU+host full-coverage ensemble", "gru_host_full_coverage"),
            ("SentinelNet full-coverage ensemble",
             "sentinelnet_full_coverage"),
            ("Temporal GNN full-coverage ensemble", "gnn_full_coverage")]
    report["decision_rows"] = [decision_row(name, report[key])
                               for name, key in arms if key in report]
    out.write_text(json.dumps(strip_private(report), indent=2))
    print("wrote", out)
    print(json.dumps(report["decision_rows"], indent=2))
    print(json.dumps(report["subset_comparison"], indent=2))


if __name__ == "__main__":
    main()
