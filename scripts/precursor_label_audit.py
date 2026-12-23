"""W0 label audit + 1 s resolution sweep (ADR-0064, one audit).

Reads raw flow CSVs (Timestamp/Label/Flow Duration only) for
train/validation days; test days sealed. Episodes/controls come from
reports/precursor_w0.json so both stages use identical windows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.precursor_w0 import (  # noqa: E402
    DAY_FAMILY, HORIZONS, auc_score, day_bootstrap_ci, family_aucs,
    load_all)


def read_raw_day(day: str):
    """Return (seconds_since_midnight corrected, is_attack, duration_us,
    label_counts). 12 h clock correction: hours 01-07 shift +12 h."""
    path = ROOT / f"data/raw/CIC-IDS2018/{day}_TrafficForML_CICFlowMeter.csv"
    secs, atk, dur = [], [], []
    label_counts: dict[str, int] = {}
    for chunk in pd.read_csv(path, usecols=["Timestamp", "Label",
                                             "Flow Duration"],
                             chunksize=500_000, low_memory=True):
        lab = chunk["Label"].astype(str).str.strip()
        ok = lab.str.casefold() != "label"
        chunk, lab = chunk[ok], lab[ok]
        for k, v in lab.value_counts().items():
            label_counts[k] = label_counts.get(k, 0) + int(v)
        ts = pd.to_datetime(chunk["Timestamp"].astype(str).str.strip(),
                            errors="coerce", dayfirst=True)
        ok = ts.notna()
        ts, lab = ts[ok], lab[ok]
        hour = ts.dt.hour.to_numpy()
        sec = (hour * 3600 + ts.dt.minute.to_numpy() * 60
               + ts.dt.second.to_numpy()).astype(float)
        sec = np.where((hour >= 1) & (hour <= 7), sec + 12 * 3600, sec)
        secs.append(sec)
        atk.append((lab.str.casefold() != "benign").to_numpy())
        dur.append(pd.to_numeric(chunk.loc[ok, "Flow Duration"],
                                 errors="coerce").to_numpy(dtype=float))
    return (np.concatenate(secs), np.concatenate(atk),
            np.concatenate(dur), label_counts)


def corrected_onset(day: dict, onset: int) -> int | None:
    benign = day["flow_count"][day["attack"] == 0]
    med = np.median(benign)
    mad = np.median(np.abs(benign - med))
    thr = med + 3 * mad
    fc = day["flow_count"]
    for s in range(max(0, onset - 20), onset - 1):
        if fc[s] > thr and fc[s + 1] > thr:
            return int(s)
    return None


def main():
    w0 = json.loads((ROOT / "reports/precursor_w0.json").read_text())
    episodes = w0["episodes"]
    days = load_all()
    per_second = {}
    audit_eps = []
    day_labels = {}
    for day_name in DAY_FAMILY:
        sec, atk, dur, label_counts = read_raw_day(day_name)
        day_labels[day_name] = label_counts
        counts = np.bincount(sec.astype(int), minlength=86400).astype(float)
        atk_counts = np.bincount(sec[atk].astype(int),
                                 minlength=86400).astype(float)
        per_second[day_name] = counts
        day = days[day_name]
        print(f"[audit] {day_name}: {len(sec)} flows, "
              f"{int(atk.sum())} attack, labels={label_counts}", flush=True)
        for ep in [e for e in episodes if e["day"] == day_name]:
            o = ep["onset"]
            t_o = pd.Timestamp(day["timestamps"][o])
            o_sec = t_o.hour * 3600 + t_o.minute * 60 + t_o.second
            near = atk & (sec >= o_sec - 600) & (sec < o_sec + 1800)
            first_atk = float(sec[near].min()) if near.any() else None
            bins = {}
            for name, a, b in (("m300_m60", -300, -60), ("m60_0", -60, 0),
                               ("0_30", 0, 30), ("30_60", 30, 60),
                               ("60_300", 60, 300)):
                lo, hi = max(0, o_sec + a), min(86400, o_sec + b)
                bins[name] = {"flows": float(counts[lo:hi].sum()),
                              "attack_flows": float(atk_counts[lo:hi].sum())}
            dur_near = dur[atk & (sec >= o_sec) & (sec < o_sec + 300)]
            corr = corrected_onset(day, o)
            audit_eps.append({
                "day": day_name, "family": ep["family"],
                "episode_index": ep["episode_index"], "onset": o,
                "onset_time": ep["onset_time"],
                "first_attack_flow_offset_s":
                    None if first_atk is None else first_atk - o_sec,
                "attack_flows_onset_state":
                    float(day["attack_flow_count"][o]),
                "intensity_onset_state": float(day["intensity"][o]),
                "intensity_next_state":
                    float(day["intensity"][o + 1]) if o + 1 < len(day["attack"]) else None,
                "bins": bins,
                "attack_flow_duration_median_s":
                    float(np.nanmedian(dur_near) / 1e6) if len(dur_near) else None,
                "corrected_onset": corr,
                "corrected_lead_s": None if corr is None else (o - corr) * 30,
            })

    leads = [e["corrected_lead_s"] for e in audit_eps
             if e["corrected_lead_s"] is not None]
    trigger = bool(leads) and \
        sum(1 for x in leads if x >= 60) >= 0.5 * len(audit_eps)
    offsets = [e["first_attack_flow_offset_s"] for e in audit_eps
               if e["first_attack_flow_offset_s"] is not None]
    print(f"[audit] episodes={len(audit_eps)} first-attack offset s: "
          f"min={min(offsets)} median={np.median(offsets)} max={max(offsets)}; "
          f"corrected leads={sorted(leads)} trigger={trigger}", flush=True)

    # ---- activity ramp vs matched controls (state level) ----
    ramp = {}
    for fam in sorted(set(e["family"] for e in episodes)):
        eps = [e for e in episodes if e["family"] == fam]
        bins_def = [("m300_m60", -10, -2), ("m60_0", -2, 0),
                    ("0_60", 0, 2), ("60_300", 2, 10)]
        row = {}
        for name, a, b in bins_def:
            p_vals, c_vals, p_host, c_host = [], [], [], []
            for ep in eps:
                day = days[ep["day"]]; o = ep["onset"]
                p_vals.append(day["flow_count"][o + a:o + b].mean())
                if "host" in day:
                    p_host.append(day["host"][o + a:o + b, 22].mean())
                for s in ep["controls"]["300"]["primary"]:
                    end = s + 10
                    c_vals.append(day["flow_count"][end + a:end + b].mean()
                                  if a < 0 else np.nan)
                    if "host" in day and a < 0:
                        c_host.append(day["host"][end + a:end + b, 22].mean())
            row[name] = {
                "preonset_flow_count_mean": float(np.nanmean(p_vals)),
                "control_flow_count_mean":
                    float(np.nanmean(c_vals)) if a < 0 else None,
                "preonset_log_coverage_packets":
                    float(np.nanmean(p_host)) if p_host else None,
                "control_log_coverage_packets":
                    float(np.nanmean(c_host)) if c_host else None}
        ramp[fam] = row

    # ---- 1 s sweep ----
    sweep = {}
    for H in (60, 120, 300):
        w30 = H // 30
        rows, y, dl, fl = [], [], [], []

        def feats(day_name, start_state):
            t0 = pd.Timestamp(days[day_name]["timestamps"][start_state])
            s0 = t0.hour * 3600 + t0.minute * 60 + t0.second
            seg = per_second[day_name][s0:s0 + H]
            half = len(seg) // 2
            return [seg.mean(), seg.max(), seg[-10:].mean(),
                    seg[half:].mean() - seg[:half].mean()]

        for ep in episodes:
            rows.append(feats(ep["day"], ep["onset"] - w30))
            y.append(1); dl.append(ep["day"]); fl.append(ep["family"])
            for s in ep["controls"][str(H)]["primary"]:
                rows.append(feats(ep["day"], s))
                y.append(0); dl.append(ep["day"]); fl.append(ep["family"])
        X, y, dl, fl = np.array(rows), np.array(y), np.array(dl), np.array(fl)
        point, lo, hi = day_bootstrap_ci(y, X, dl, fl)
        fam = family_aucs(y, X, fl)
        names = ["flowcount1s_mean", "flowcount1s_max",
                 "flowcount1s_last10s_mean", "flowcount1s_slope"]
        feat_rows = []
        for j, name in enumerate(names):
            fam_auc = {f: float(v[j]) for f, v in fam.items()}
            feat_rows.append({
                "feature": name, "auc": float(point[j]),
                "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                "ci_excludes_chance": bool(lo[j] > 0.5 or hi[j] < 0.5),
                "family_auc": fam_auc,
                "families_same_side": int(sum(
                    1 for v in fam_auc.values()
                    if (v - 0.5) * (point[j] - 0.5) > 0))})
        sweep[f"flow1s/H{H}"] = {"n_episodes": int(y.sum()),
                                 "features": feat_rows}
        print(f"[1s] H{H}: " + "; ".join(
            f"{r['feature']} AUC={r['auc']:.3f} "
            f"CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]" for r in feat_rows),
            flush=True)

    out = {"adr": "0064/0065", "test_sealed": True,
           "day_label_counts": day_labels, "episodes": audit_eps,
           "corrected_onset_trigger": trigger,
           "first_attack_offset_s_summary": {
               "min": float(min(offsets)), "median": float(np.median(offsets)),
               "max": float(max(offsets))},
           "activity_ramp_by_family": ramp, "sweep_1s": sweep,
           "first_packet_bound": "first packet timestamp not retained in "
           "merged 30s host/packet aggregates (extract-process-discard); "
           "bounded by log_coverage_packets ramp only"}
    (ROOT / "reports/precursor_label_audit.json").write_text(
        json.dumps(out, indent=1))
    print("wrote reports/precursor_label_audit.json", flush=True)


if __name__ == "__main__":
    main()
