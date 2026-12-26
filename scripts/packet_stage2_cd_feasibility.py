"""Stage 2 arms C/D: bounded re-extraction feasibility (ADR-0079).

Targeted extract-process-discard from the official CSE-CIC-IDS2018 bucket,
dev covered days only (14/15/16/22/23 Feb). Sample rule fixed before
extraction: per day, the entries nearest the 20/40/60/80th percentiles of
compressed entry size, each capped at 128 MiB compressed (nearest entry at
or below cap if the percentile entry exceeds it); total download cap
1.6 GiB. Raw temp deleted after each entry; only aggregates retained.
The 267 orphaned _tmp_*.pcap are NOT used (biased subset, owner decision
pending) and NOT deleted.

C: 5s subwindows within each 30s state (6 ordered summaries/state).
D: bounded packet-event sequence (<=64 evenly-spaced sampled events/state;
cap reduced from 128 after first run exceeded effort cap on 1.5-CPU VM).
Validity bound (predeclared in ADR-0079, operationalised here before
extraction): a matched-ablation claim would require >=10% of capture
packets and >=80% of states with >=500 sampled packets. Below that, C/D
are feasibility + temporal shuffle/reverse diagnostic only, no
incremental claim. Exposed test days never touched. Champion untouched.

Outputs: reports/packet_stage2_cd.json (manifest + coverage + feasibility
metrics), data/packet_stage2_cd.npz (aggregates, gitignored).
Resumable: per-entry aggregates cached in data/packet_stage2_cd_cache/.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pcap_inventory import inventory  # noqa: E402
from pcap_stream_aggregate import BUCKET, stream_entry  # noqa: E402
from src.pipeline.packet_features import iter_packets_packetlevel  # noqa: E402

DAYS_TRAIN = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
              "Friday-16-02-2018"]
DAYS_VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
DAYS = DAYS_TRAIN + DAYS_VAL
PCTS = (20, 40, 60, 80)
ENTRY_CAP = 128 * 1024 * 1024
TOTAL_CAP = int(1.6 * 1024**3)
CACHE = ROOT / "data/packet_stage2_cd_cache"
CACHE.mkdir(parents=True, exist_ok=True)
HORIZONS = [1, 2, 4, 10]
SEEDS = (42, 1, 7, 123, 2024)
RNG = np.random.default_rng(42)

# C subwindow summary features (per 5s bin)
C_FEATURES = ["log1p_count", "log1p_payload_bytes", "syn_frac",
              "synack_frac", "ack_frac", "psh_frac", "fin_frac", "rst_frac",
              "flag_transition_rate", "synack_per_syn", "iat_mean_log1p_ms",
              "iat_cv", "burst_max100ms_share", "log1p_distinct_dports",
              "log1p_distinct_srcs", "log1p_distinct_dsts", "ttl_mean",
              "win_log_mean", "payload_mean_log1p", "payload_zero_frac",
              "tcp_frac", "udp_frac", "internal_src_frac",
              "external_dst_frac"]
# D event features
D_FEATURES = ["iat_log1p_ms", "payload_log1p", "syn", "ack", "psh", "fin",
              "rst", "tcp", "ttl_norm", "win_log_norm", "internal_src",
              "external_dst", "dport_wellknown", "dport_ephemeral"]


def is_internal(ip):
    return ip.startswith("172.31.")


def select_entries(day):
    inv = inventory(day)
    files = sorted([f for f in inv["files"] if f["compressed"] > 0],
                   key=lambda f: f["compressed"])
    sizes = np.array([f["compressed"] for f in files], dtype=float)
    chosen, used = [], set()
    for pct in PCTS:
        target = np.percentile(sizes, pct)
        order = np.argsort(np.abs(sizes - target))
        for i in order:
            f = files[int(i)]
            if f["name"] in used or f["compressed"] > ENTRY_CAP:
                continue
            chosen.append({**f, "percentile": pct})
            used.add(f["name"])
            break
    return inv, chosen


def aggregate_entry(day, entry, n_states, grid_start_tod):
    """Return per-(state,subwindow) sufficient stats + capped events."""
    name = entry["name"].split("/")[-1]
    cache_file = CACHE / f"{day}__{name}.npz"
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        return {k: z[k] for k in z.files}, True
    url = BUCKET + urllib.parse.quote(
        f"Original Network Traffic and Log data/{day}/pcap.zip")
    tmp = CACHE / f"_tmp_{day}_{name}.pcap"
    try:
        info = stream_entry(url, entry, tmp)
        S = n_states * 6
        cnt = np.zeros(S); pay = np.zeros(S); syn = np.zeros(S)
        synack = np.zeros(S); ack = np.zeros(S); psh = np.zeros(S)
        fin = np.zeros(S); rst = np.zeros(S); trans = np.zeros(S)
        ttl_sum = np.zeros(S); win_sum = np.zeros(S); win_cnt = np.zeros(S)
        pay_zero = np.zeros(S); tcp = np.zeros(S); udp = np.zeros(S)
        int_src = np.zeros(S); ext_dst = np.zeros(S)
        iat_sum = np.zeros(S); iat_sq = np.zeros(S); iat_cnt = np.zeros(S)
        burst = np.zeros((S, 50), dtype=np.int32)  # 100ms bins in 5s
        dports = defaultdict(set); srcs = defaultdict(set)
        dsts = defaultdict(set)
        events = defaultdict(list)  # state -> list of (ts, features)
        prev_flag_cat = None; prev_ts = None; n_pkt = 0; n_in_grid = 0
        for (ts, src, dst, sport, dport, proto, flags, seq, ttl, mf,
             foff, window, payload) in iter_packets_packetlevel(tmp):
            n_pkt += 1
            tod = (ts - 4 * 3600) % 86400  # AST, ADR-0019 grid
            rel = tod - grid_start_tod
            if rel < 0 or rel >= n_states * 30:
                prev_flag_cat = None; prev_ts = ts
                continue
            n_in_grid += 1
            state = int(rel // 30); sub = int((rel % 30) // 5)
            k = state * 6 + sub
            cnt[k] += 1; pay[k] += payload
            is_syn = bool(flags & 0x02); is_ack = bool(flags & 0x10)
            if proto == 6:
                tcp[k] += 1
                if is_syn and not is_ack: syn[k] += 1
                if is_syn and is_ack: synack[k] += 1
                if is_ack and not is_syn: ack[k] += 1
                if flags & 0x08: psh[k] += 1
                if flags & 0x01: fin[k] += 1
                if flags & 0x04: rst[k] += 1
                win_sum[k] += np.log1p(window); win_cnt[k] += 1
                cat = (is_syn, is_ack, bool(flags & 0x08),
                       bool(flags & 0x01), bool(flags & 0x04))
            else:
                udp[k] += 1 if proto == 17 else 0
                cat = ("udp",) if proto == 17 else ("other",)
            if prev_flag_cat is not None and cat != prev_flag_cat:
                trans[k] += 1
            prev_flag_cat = cat
            if prev_ts is not None and 0 <= ts - prev_ts < 5:
                gap_ms = (ts - prev_ts) * 1000
                iat_sum[k] += gap_ms; iat_sq[k] += gap_ms ** 2
                iat_cnt[k] += 1
            prev_ts = ts
            burst[k, min(int((rel % 5) * 10), 49)] += 1
            ttl_sum[k] += ttl
            if payload == 0: pay_zero[k] += 1
            ins, exd = is_internal(src), not is_internal(dst)
            int_src[k] += ins; ext_dst[k] += exd
            if len(dports[k]) < 4096: dports[k].add(dport)
            if len(srcs[k]) < 4096: srcs[k].add(src)
            if len(dsts[k]) < 4096: dsts[k].add(dst)
            if len(events[state]) < 4096:  # cap storage; subsample later
                events[state].append((ts, payload, is_syn, is_ack,
                                      bool(flags & 0x08), bool(flags & 0x01),
                                      bool(flags & 0x04), proto == 6, ttl,
                                      window, ins, exd, dport))
        ev_state, ev_feat = [], []
        for state, evs in events.items():
            evs.sort(key=lambda e: e[0])
            if len(evs) > 128:
                idx = np.linspace(0, len(evs) - 1, 128).astype(int)
                evs = [evs[i] for i in idx]
            prev = None
            for e in evs:
                ts, payload, s_, a_, p_, f_, r_, is_tcp, ttl, window, ins, exd, dport = e
                iat = 0.0 if prev is None else max((ts - prev) * 1000, 0)
                prev = ts
                ev_state.append(state)
                ev_feat.append([np.log1p(iat), np.log1p(payload), s_, a_, p_,
                                f_, r_, is_tcp, ttl / 255.0,
                                np.log1p(window) / 11.09, ins, exd,
                                dport < 1024, dport >= 49152])
        out = {"cnt": cnt, "pay": pay, "syn": syn, "synack": synack,
               "ack": ack, "psh": psh, "fin": fin, "rst": rst,
               "trans": trans, "ttl_sum": ttl_sum, "win_sum": win_sum,
               "win_cnt": win_cnt, "pay_zero": pay_zero, "tcp": tcp,
               "udp": udp, "int_src": int_src, "ext_dst": ext_dst,
               "iat_sum": iat_sum, "iat_sq": iat_sq, "iat_cnt": iat_cnt,
               "burst_max": burst.max(1).astype(float),
               "n_dports": np.array([len(dports.get(k, ())) for k in range(S)], float),
               "n_srcs": np.array([len(srcs.get(k, ())) for k in range(S)], float),
               "n_dsts": np.array([len(dsts.get(k, ())) for k in range(S)], float),
               "ev_state": np.array(ev_state, dtype=int),
               "ev_feat": np.array(ev_feat, dtype=np.float32).reshape(-1, len(D_FEATURES)),
               "meta": np.array([n_pkt, n_in_grid, info["downloaded"]], dtype=float)}
        np.savez_compressed(cache_file, **out)
        return out, False
    finally:
        tmp.unlink(missing_ok=True)  # extract-process-discard


def c_matrix(agg, n_states):
    S = n_states * 6
    cnt = agg["cnt"]; safe = np.maximum(cnt, 1)
    iat_mean = agg["iat_sum"] / np.maximum(agg["iat_cnt"], 1)
    iat_var = np.maximum(agg["iat_sq"] / np.maximum(agg["iat_cnt"], 1)
                         - iat_mean ** 2, 0)
    cols = [np.log1p(cnt), np.log1p(agg["pay"]), agg["syn"] / safe,
            agg["synack"] / safe, agg["ack"] / safe, agg["psh"] / safe,
            agg["fin"] / safe, agg["rst"] / safe, agg["trans"] / safe,
            agg["synack"] / np.maximum(agg["syn"], 1),
            np.log1p(iat_mean),
            np.sqrt(iat_var) / np.maximum(iat_mean, 1e-9),
            agg["burst_max"] / safe, np.log1p(agg["n_dports"]),
            np.log1p(agg["n_srcs"]), np.log1p(agg["n_dsts"]),
            agg["ttl_sum"] / safe,
            agg["win_sum"] / np.maximum(agg["win_cnt"], 1),
            np.log1p(agg["pay"] / safe), agg["pay_zero"] / safe,
            agg["tcp"] / safe, agg["udp"] / safe, agg["int_src"] / safe,
            agg["ext_dst"] / safe]
    return np.column_stack(cols).reshape(n_states, 6, len(C_FEATURES))


def sequences_from_states(X_state, attack):
    """X_state (n_states, T_per_state, C) -> 10-state windows flattened T."""
    n = len(X_state) - 10 - max(HORIZONS) + 1
    win = np.lib.stride_tricks.sliding_window_view(
        X_state.reshape(len(X_state), -1),
        (10, X_state.reshape(len(X_state), -1).shape[1]))[:, 0]
    X = np.ascontiguousarray(win[:n]).reshape(
        n, 10 * X_state.shape[1], X_state.shape[2])
    end = np.arange(n) + 9
    y = np.column_stack([attack[end + h] for h in HORIZONS]).astype(float)
    return X, y


def gru_scores(Xtr, ytr, Xva, seed, epochs=20):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(seed); np.random.seed(seed)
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
    pos = Ytr.mean(0).clamp(0.01, 0.99)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(Ztr)); net.train()
        for i in range(0, len(Ztr), 128):
            idx = perm[i:i + 128]; opt.zero_grad()
            loss = loss_fn(net(Ztr[idx]), Ytr[idx])
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Zva)).numpy(), net, (mu, sd)


def pr_mean(y, s):
    from sklearn.metrics import average_precision_score
    return float(np.mean([average_precision_score(y[:, j], s[:, j])
                          for j in range(4)]))


def main():
    t0 = time.time()
    manifest, coverage = {}, {}
    day_c, day_attack, day_events = {}, {}, {}
    total_download = 0
    for day in DAYS:
        states = pd.read_parquet(
            ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
        n_states = len(states)
        t_first = states["timestamp"].iloc[0]
        grid_start = t_first.hour * 3600 + t_first.minute * 60 + t_first.second
        host = np.load(ROOT / f"data/host_graph_full/{day}_host_features.npy")
        from src.pipeline.host_packet_features import FEATURES as HOST
        full_pkts = float(np.expm1(host[:, HOST.index("log_coverage_packets")]).sum())
        inv, chosen = select_entries(day)
        agg = None; ev_states, ev_feats = [], []
        entries_rec = []
        for entry in chosen:
            if total_download + entry["compressed"] > TOTAL_CAP:
                entries_rec.append({"name": entry["name"],
                                    "skipped": "total cap"})
                continue
            a, cached = aggregate_entry(day, entry, n_states, grid_start)
            total_download += 0 if cached else entry["compressed"]
            entries_rec.append({
                "name": entry["name"], "percentile": entry["percentile"],
                "compressed_bytes": entry["compressed"],
                "uncompressed_bytes": entry["uncompressed"],
                "cached": cached, "packets_parsed": int(a["meta"][0]),
                "packets_in_grid": int(a["meta"][1])})
            print(day, entry["name"], entry["percentile"],
                  round(entry["compressed"] / 2**20, 1), "MiB cached", cached,
                  "pkts", int(a["meta"][0]), flush=True)
            if agg is None:
                agg = {k: v.copy() for k, v in a.items()
                       if k not in ("ev_state", "ev_feat", "meta")}
                # distinct-count sets cannot merge exactly across entries;
                # summed counts are an upper bound, labelled in report
            else:
                for k in agg:
                    agg[k] = agg[k] + a[k]
            ev_states.append(a["ev_state"]); ev_feats.append(a["ev_feat"])
        manifest[day] = {"zip_total_compressed": inv["total_compressed"],
                         "entries": entries_rec}
        sampled_state_pkts = agg["cnt"].reshape(n_states, 6).sum(1)
        coverage[day] = {
            "sampled_packets_in_grid": int(sampled_state_pkts.sum()),
            "full_capture_packets_host_block": full_pkts,
            "packet_coverage_frac": float(sampled_state_pkts.sum() / full_pkts),
            "compressed_byte_coverage_frac": float(
                sum(e["compressed_bytes"] for e in entries_rec
                    if "compressed_bytes" in e) / inv["total_compressed"]),
            "states_ge_500_sampled_packets_frac":
                float((sampled_state_pkts >= 500).mean()),
            "states_ge_100_sampled_packets_frac":
                float((sampled_state_pkts >= 100).mean()),
            "median_sampled_packets_per_state":
                float(np.median(sampled_state_pkts)),
            "subwindows_nonempty_frac": float((agg["cnt"] > 0).mean())}
        day_c[day] = c_matrix(agg, n_states)
        day_attack[day] = (states["is_attack_mean"].to_numpy() > 0).astype(int)
        day_events[day] = (np.concatenate(ev_states), np.concatenate(ev_feats))
        print(day, coverage[day], flush=True)

    bound_met = all(coverage[d]["packet_coverage_frac"] >= 0.10 and
                    coverage[d]["states_ge_500_sampled_packets_frac"] >= 0.80
                    for d in DAYS)

    # ---- C feasibility model: 60-step subwindow GRU, 5 seeds ----
    Xtr = np.concatenate([sequences_from_states(day_c[d], day_attack[d])[0]
                          for d in DAYS_TRAIN])
    ytr = np.concatenate([sequences_from_states(day_c[d], day_attack[d])[1]
                          for d in DAYS_TRAIN])
    Xva_parts = [sequences_from_states(day_c[d], day_attack[d]) for d in DAYS_VAL]
    Xva = np.concatenate([p[0] for p in Xva_parts])
    yva = np.concatenate([p[1] for p in Xva_parts])
    dva = np.concatenate([[d] * len(p[1]) for d, p in zip(DAYS_VAL, Xva_parts)])
    seed_scores, nets = [], []
    for seed in SEEDS:
        s, net, norm = gru_scores(Xtr, ytr, Xva, seed)
        seed_scores.append(s); nets.append((net, norm))
    ens = np.mean(seed_scores, 0)
    c_rec = {"pr_auc_mean_horizons_ens5": pr_mean(yva, ens),
             "per_seed": [pr_mean(yva, s) for s in seed_scores],
             "per_day": {d: pr_mean(yva[dva == d], ens[dva == d])
                         for d in DAYS_VAL}}
    # temporal shuffle / reverse diagnostic (eval-time, trained model)
    import torch
    def predict(X):
        outs = []
        for net, (mu, sd) in nets:
            net.eval()
            with torch.no_grad():
                outs.append(torch.sigmoid(net(torch.tensor(
                    ((X - mu) / sd).astype(np.float32)))).numpy())
        return np.mean(outs, 0)
    # Xva shape (n, 60, C): 10 states x 6 subwindows
    Xsh = Xva.reshape(len(Xva), 10, 6, -1).copy()
    for i in range(len(Xsh)):
        for st in range(10):
            Xsh[i, st] = Xsh[i, st][RNG.permutation(6)]
    Xrev = Xva.reshape(len(Xva), 10, 6, -1)[:, :, ::-1].reshape(Xva.shape)
    c_rec["shuffle_subwindows_pr_auc"] = pr_mean(
        yva, predict(Xsh.reshape(Xva.shape)))
    c_rec["reverse_subwindows_pr_auc"] = pr_mean(yva, predict(Xrev))
    print("C", c_rec, flush=True)

    # ---- D feasibility: per-state capped event GRU -> 10-state GRU ----
    def event_tensor(day):
        states_idx, feats = day_events[day]
        n_states = len(day_attack[day])
        E = np.zeros((n_states, 64, len(D_FEATURES)), dtype=np.float32)
        for st in range(n_states):
            f = feats[states_idx == st]
            if len(f) > 64:
                f = f[np.linspace(0, len(f) - 1, 64).astype(int)]
            E[st, :len(f)] = f
        return E
    d_rec = {}
    try:
        Etr = np.concatenate([event_tensor(d) for d in DAYS_TRAIN])
        # state sequences: reuse attack alignment via sequences_from_states
        # on event-mean placeholder to get window indices/y
        _, ytr_d = sequences_from_states(
            np.zeros((sum(len(day_attack[d]) for d in DAYS_TRAIN), 1, 1)),
            np.concatenate([day_attack[d] for d in DAYS_TRAIN])) \
            if False else (None, None)
        # build windows per day properly (no cross-day windows)
        def windows(E_by_day, days):
            Xs, ys = [], []
            for d in days:
                E = E_by_day[d]; atk = day_attack[d]
                n = len(E) - 10 - max(HORIZONS) + 1
                Xs.append(np.stack([E[i:i + 10] for i in range(n)]))
                end = np.arange(n) + 9
                ys.append(np.column_stack([atk[end + h] for h in HORIZONS]))
            return np.concatenate(Xs), np.concatenate(ys).astype(float)
        E_by_day = {d: event_tensor(d) for d in DAYS}
        Xtr_d, ytr_d = windows(E_by_day, DAYS_TRAIN)
        Xva_d, yva_d = windows(E_by_day, DAYS_VAL)
        d_scores = []
        for seed in SEEDS[:3]:
            torch.set_num_threads(2)
            torch.manual_seed(seed); np.random.seed(seed)
            from torch import nn
            mu = Xtr_d.reshape(-1, len(D_FEATURES)).mean(0)
            sd = Xtr_d.reshape(-1, len(D_FEATURES)).std(0) + 1e-6
            Ztr = torch.tensor(((Xtr_d - mu) / sd).astype(np.float32))
            Zva = torch.tensor(((Xva_d - mu) / sd).astype(np.float32))
            Ytr = torch.tensor(ytr_d.astype(np.float32))

            class DNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.ev = nn.GRU(len(D_FEATURES), 32, batch_first=True)
                    self.st = nn.GRU(32, 64, num_layers=2, batch_first=True,
                                     dropout=0.2)
                    self.head = nn.Linear(64, 4)

                def forward(self, x):  # (b,10,128,F)
                    b = x.shape[0]
                    h, _ = self.ev(x.reshape(b * 10, 64, -1))
                    h = h[:, -1].reshape(b, 10, 32)
                    h, _ = self.st(h)
                    return self.head(h[:, -1])

            net = DNet()
            pos = Ytr.mean(0).clamp(0.01, 0.99)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3,
                                   weight_decay=1e-4)
            for _ in range(8):
                perm = torch.randperm(len(Ztr)); net.train()
                for i in range(0, len(Ztr), 128):
                    idx = perm[i:i + 128]; opt.zero_grad()
                    loss = loss_fn(net(Ztr[idx]), Ytr[idx])
                    loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                d_scores.append(torch.sigmoid(net(Zva)).numpy())
        d_ens = np.mean(d_scores, 0)
        d_rec = {"pr_auc_mean_horizons_ens3": pr_mean(yva_d, d_ens),
                 "per_seed": [pr_mean(yva_d, s) for s in d_scores],
                 "events_per_state_cap": 64, "epochs": 8,
                 "note": "sampled hosts only; feasibility, not matched"}
    except Exception as err:  # preserve negative/feasibility failure
        d_rec = {"error": f"{type(err).__name__}: {err}"}
    print("D", d_rec, flush=True)

    out = {"protocol": "ADR-0079 C/D bounded re-extraction; dev only; "
                       "extract-process-discard; _tmp pcaps not used",
           "sample_rule": f"percentiles {PCTS}, entry cap {ENTRY_CAP}, "
                          f"total cap {TOTAL_CAP}",
           "total_downloaded_bytes_this_run": int(total_download),
           "manifest": manifest, "coverage": coverage,
           "validity_bound_met": bool(bound_met),
           "validity_bound": ">=10% capture packets and >=80% states "
                             ">=500 sampled packets, every dev day",
           "distinct_count_note": "distinct dport/src/dst counts summed "
                                  "across sampled entries (upper bound; "
                                  "sets do not merge exactly)",
           "C_subwindow_5s": {"features": C_FEATURES, **c_rec},
           "D_packet_event_sequence": {"features": D_FEATURES, **d_rec},
           "runtime_seconds": round(time.time() - t0, 1)}
    (ROOT / "reports/packet_stage2_cd.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(ROOT / "data/packet_stage2_cd.npz",
                        **{f"C_{d}": day_c[d] for d in DAYS})
    print(json.dumps({"coverage": coverage, "bound_met": bound_met,
                      "C": c_rec, "D": d_rec}, indent=2))


if __name__ == "__main__":
    main()
