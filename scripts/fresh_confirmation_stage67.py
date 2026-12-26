"""Stages 6+7 (ADR-0083 frozen): fresh confirmation on CIDDS-001.

Download (hash before parsing) -> build states (extract-process-
discard) -> train all arms on internal week1 -> evaluate ONCE on
internal week2. Run-once guard: refuses to overwrite the confirmation
report; checkpoints under data/fresh_cidds001_cache/ make an
interrupted-before-report rerun identical (disclosed in report).
Champion sentinelnet-ens5-v1 untouched; no promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.residual_transition_stage45 as s45  # noqa: E402
from scripts.dynamics_controls import ridge_predict  # noqa: E402
from src.pipeline.fresh_cidds001 import (  # noqa: E402
    BUILDER_REVISION, FAMILIES, build_states_streaming)

CACHE = ROOT / "data/fresh_cidds001_cache"
REPORT = ROOT / "reports/fresh_confirmation_stage67.json"
OFFICIAL_PAGE = "https://www.hs-coburg.de/cidds/"
SEEDS = (42, 1, 7, 123, 2024)
s45.CACHE = CACHE  # fresh checkpoints; never reuse CSE stage45 weights


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------- download --
def resolve_archive_url() -> str:
    req = urllib.request.Request(OFFICIAL_PAGE,
                                 headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=60).read().decode(
        "utf-8", "ignore")
    hrefs = re.findall(r'href=["\']([^"\']+\.zip[^"\']*)["\']', html,
                       flags=re.I)
    cands = [h for h in hrefs if "001" in h and "002" not in h]
    if not cands:
        raise RuntimeError(f"no CIDDS-001 zip href on official page: {hrefs}")
    url = cands[0]
    if url.startswith("/"):
        url = "https://www.hs-coburg.de" + url
    return url


def download_and_build() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path = CACHE / "manifest.json"
    states_path = CACHE / "states.npz"
    if manifest_path.exists() and states_path.exists():
        print("states checkpoint hit; raw already discarded", flush=True)
        return json.loads(manifest_path.read_text())
    archive = CACHE / "CIDDS-001.zip"
    if archive.exists():
        # Diagnose-fix resume (2026-12-26): first build OOM-killed at
        # 6 GiB before any statistic/report; archive + week1 CSV were
        # retained, hashes recomputed before parsing, builder made
        # memory-efficient. Protocol unchanged.
        url = ("https://www.hs-coburg.de/wp-content/uploads/2024/11/"
               "CIDDS-001.zip (resolved from official page on first "
               "download; retained archive reused after OOM)")
        print("reusing retained archive after OOM diagnose-fix",
              flush=True)
    else:
        url = resolve_archive_url()
        print(f"archive url: {url}", flush=True)
        req = urllib.request.Request(url,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, \
                archive.open("wb") as out:
            while block := resp.read(1 << 20):
                out.write(block)
    manifest = {"official_page": OFFICIAL_PAGE, "archive_url": url,
                "archive_bytes": archive.stat().st_size,
                "archive_sha256_before_parsing": sha256_file(archive),
                "builder_revision": BUILDER_REVISION,
                "members_extracted": {}, "raw_discarded": False}
    print(f"archive {manifest['archive_bytes']} bytes sha256 "
          f"{manifest['archive_sha256_before_parsing'][:16]}...", flush=True)
    days_all, build_stats = {}, {}
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        manifest["archive_member_count"] = len(names)
        for week in ("week1", "week2"):
            member = next(
                (n for n in names
                 if re.search(rf"internal[-_]{week}\.csv$", n, re.I)), None)
            if member is None:
                raise RuntimeError(f"internal {week} CSV not in archive; "
                                   f"members sample: {names[:20]}")
            csv_path = CACHE / Path(member).name
            if not csv_path.exists():
                with zf.open(member) as src, csv_path.open("wb") as out:
                    while block := src.read(1 << 20):
                        out.write(block)
            manifest["members_extracted"][week] = {
                "member": member, "bytes": csv_path.stat().st_size,
                "sha256_before_parsing": sha256_file(csv_path)}
            print(f"{week}: {member} hashed, building states...",
                  flush=True)
            t0 = time.time()
            week_npz = CACHE / f"{week}_states.npz"
            week_json = CACHE / f"{week}_build.json"
            if week_npz.exists() and week_json.exists():
                saved = json.loads(week_json.read_text())
                read_stats, stats = saved["read"], saved["build"]
                z = np.load(week_npz)
                days = {}
                for key in z.files:
                    date, field = key.split("|", 1)
                    days.setdefault(date, {})[field] = z[key]
                for day in days.values():
                    day["family_counts"] = {
                        f: day.pop(f"fam_{f}") for f in FAMILIES}
                print(f"{week}: checkpoint hit", flush=True)
            else:
                days, stats = build_states_streaming(csv_path)
                read_stats = {k: stats.pop(k) for k in (
                    "rows_in", "rows_dropped", "rows_used",
                    "duration_colon_format", "distinct_host_tokens")}
                arrays = {}
                for date, day in days.items():
                    arrays[f"{date}|X"] = day["X"]
                    arrays[f"{date}|attack"] = day["attack"]
                    arrays[f"{date}|intensity"] = day["intensity"]
                    arrays[f"{date}|flow_count"] = day["flow_count"]
                    arrays[f"{date}|attack_flow_count"] = \
                        day["attack_flow_count"]
                    for fam in FAMILIES:
                        arrays[f"{date}|fam_{fam}"] = \
                            day["family_counts"][fam]
                np.savez_compressed(week_npz, **arrays)
                week_json.write_text(json.dumps(
                    {"read": read_stats, "build": stats}, indent=1))
            print(f"{week}: {read_stats} included={stats['dates_included']} "
                  f"excluded={stats['dates_excluded_span_rule']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            build_stats[week] = {**read_stats, **stats}
            for date, day in days.items():
                days_all[f"{week}:{date}"] = day
            csv_path.unlink()
    archive.unlink()
    manifest["raw_discarded"] = True
    manifest["build"] = build_stats
    arrays = {}
    for key, day in days_all.items():
        arrays[f"{key}|X"] = day["X"]
        arrays[f"{key}|attack"] = day["attack"]
        arrays[f"{key}|intensity"] = day["intensity"]
        arrays[f"{key}|flow_count"] = day["flow_count"]
        arrays[f"{key}|attack_flow_count"] = day["attack_flow_count"]
        for fam in FAMILIES:
            arrays[f"{key}|fam_{fam}"] = day["family_counts"][fam]
    np.savez_compressed(states_path, **arrays)
    manifest["states_npz_sha256"] = sha256_file(states_path)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print("raw discarded; states + manifest checkpointed", flush=True)
    return manifest


def load_days() -> tuple[dict, dict]:
    manifest = json.loads((CACHE / "manifest.json").read_text())
    z = np.load(CACHE / "states.npz")
    train_days, eval_days = {}, {}
    for key in z.files:
        week_date, field = key.split("|", 1)
        week, date = week_date.split(":", 1)
        target = train_days if week == "week1" else eval_days
        target.setdefault(date, {})[field] = z[key]
    for days in (train_days, eval_days):
        for day in days.values():
            day["mask"] = np.ones(len(day["X"]), np.float32)
            day["family_counts"] = {f: day.pop(f"fam_{f}") for f in FAMILIES}
    return train_days, eval_days, manifest


def make_windows(days: dict, mean, std) -> dict:
    seqs, masks, dys, sustained, onset, family = [], [], [], [], [], []
    for date in sorted(days):
        a = days[date]
        n = len(a["X"]) - 20 + 1
        win = np.lib.stride_tricks.sliding_window_view(a["X"], (20, 48))[:, 0]
        seqs.append(np.ascontiguousarray(win[:n]))
        masks.append(np.ones((n, 20), np.float32))
        end = np.arange(n) + 9
        sustained.append(np.column_stack(
            [a["attack"][end + k] for k in s45.STEPS]))
        onset.append(np.column_stack(
            [(a["attack"][end + k] > 0) & (a["attack"][end] == 0)
             for k in s45.STEPS]).astype(np.float32))
        family.append(np.stack([
            np.column_stack([a["family_counts"][f][end + k] > 0
                             for k in s45.STEPS]) for f in FAMILIES], 2))
        dys += [date] * n
    seq = np.concatenate(seqs)
    return {"seq": seq, "seq_std": ((seq.astype(np.float64) - mean) / std)
            .astype(np.float32), "masks": np.concatenate(masks),
            "sustained": np.concatenate(sustained),
            "onset": np.concatenate(onset),
            "family_target": np.concatenate(family),
            "days": np.array(dys)}


# ------------------------------------------------------------------ risk --
def risk_block_safe(y, scores, days) -> dict:
    per_h = {f"{sec}s": s45.risk_row(y[:, j], scores[:, j])
             for j, sec in enumerate(s45.HSEC)}
    prs = [per_h[f"{s}s"]["pr_auc"] for s in s45.HSEC]
    per_day = {}
    for d in sorted(set(days)):
        m = days == d
        rows = {f"{sec}s": s45.risk_row(y[m, j], scores[m, j])
                for j, sec in enumerate(s45.HSEC)}
        day_prs = [r["pr_auc"] for r in rows.values() if r["pr_auc"] is not None]
        per_day[d] = {
            "pr_auc_mean_horizons": float(np.mean(day_prs)) if day_prs else None,
            "prevalence_mean_horizons": float(y[m].mean()),
            "per_horizon": rows}
    return {"pr_auc_mean_horizons": float(np.mean(
                [p for p in prs if p is not None])) if any(
                p is not None for p in prs) else None,
            "per_horizon": per_h, "per_day": per_day}


def day_cluster_ci_delta(day_deltas: dict, draws=10000, seed=42):
    days = sorted(day_deltas)
    vals = np.array([day_deltas[d] for d in days], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    boot = vals[idx].mean(1)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def elastic_a_scores_parallel(train, val, workers=2):
    """Stage 2/5 elastic-A recipe verbatim; only worker count differs
    (parallelism disclosed, results identical in kind)."""
    import multiprocessing as mp
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X, y, days = s45.flat490(train), train["sustained"], train["days"]
    uniq = sorted(set(days))
    cache_path = CACHE / "elastic_lodo.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    tasks = [(C, hold, j) for C in (0.01, 0.03, 0.1, 0.3, 1.0)
             for hold in uniq for j in range(4)
             if f"{C}|{hold}|{j}" not in cache]
    if tasks:
        print(f"elastic-A LODO: {len(tasks)} fits ({len(cache)} cached), "
              f"{workers} workers", flush=True)
        with mp.Pool(workers, initializer=s45._elastic_init,
                     initargs=(X, y, days)) as pool:
            for C, hold, j, pr, n_iter in pool.imap_unordered(
                    s45._elastic_task, tasks):
                cache[f"{C}|{hold}|{j}"] = {"pr_auc": pr, "n_iter": n_iter}
                cache_path.write_text(json.dumps(cache))
                print(f"  elastic C={C} hold={hold} h{j} pr={pr:.4f} "
                      f"({len(cache)}/{len(uniq) * 20})", flush=True)
    cv = {}
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        fold = [float(np.mean([cache[f"{C}|{hold}|{j}"]["pr_auc"]
                                for j in range(4)])) for hold in uniq]
        cv[str(C)] = {"lodo_pr_auc_per_fold": fold,
                      "lodo_pr_auc_mean": float(np.mean(fold))}
    best_C = float(max(cv, key=lambda c: cv[c]["lodo_pr_auc_mean"]))
    sc = StandardScaler().fit(X)
    scores, nnz = np.zeros((len(val["days"]), 4)), []
    for j in range(4):
        clf = LogisticRegression(solver="saga", l1_ratio=0.5,
                                 alpha=1.0 / best_C, max_iter=1500,
                                 class_weight="balanced", random_state=42)
        clf.fit(sc.transform(X), y[:, j].astype(int))
        scores[:, j] = clf.predict_proba(
            sc.transform(s45.flat490(val)))[:, 1]
        nnz.append(int((np.abs(clf.coef_) > 1e-8).sum()))
    return scores, {"lodo_cv": cv, "chosen_C": best_C,
                    "nnz_per_horizon": nnz, "workers": workers}


# ------------------------------------------------------------------- run --
def run_confirmation(smoke=False) -> dict:
    if REPORT.exists() and not smoke:
        raise RuntimeError(f"run-once guard: {REPORT} already exists; "
                           "refusing to rerun confirmation")
    t_start = time.time()
    train_days, eval_days, manifest = load_days()
    raw = np.concatenate([d["X"] for d in train_days.values()]
                         ).astype(np.float64)
    mean, std = raw.mean(0), raw.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    train = make_windows(train_days, mean, std)
    ev = make_windows(eval_days, mean, std)
    print(f"train days {sorted(train_days)} windows {len(train['days'])}; "
          f"eval days {sorted(eval_days)} windows {len(ev['days'])}",
          flush=True)
    direct, tau, sigma0 = s45.fit_anchors(train)
    anchor_w = direct[1]["full"]

    def baseline_preds(data):
        last = data["seq_std"][:, 9].astype(np.float64)
        return {"persistence": np.repeat(last[:, None, :], 10, 1),
                "ridge_direct": np.stack(
                    [s45.direct_pred(direct, data, s)
                     for s in range(1, 11)], 1),
                "ridge_iterated": s45.iterated_pred(anchor_w, data)}

    base_ev = baseline_preds(ev)
    report = {
        "protocol": "ADR-0083 frozen before first data load; CIDDS-001 "
                    "internal week1 train / week2 eval, run once; "
                    "champion untouched, no promotion",
        "manifest": manifest,
        "train_days": sorted(train_days), "eval_days": sorted(eval_days),
        "train_windows": int(len(train["days"])),
        "eval_windows": int(len(ev["days"])),
        "tau_train_q75": {str(k): v for k, v in tau.items()},
        "prevalence_eval_by_day": {
            d: float(eval_days[d]["attack"].mean()) for d in sorted(eval_days)},
        "prevalence_train_by_day": {
            d: float(train_days[d]["attack"].mean())
            for d in sorted(train_days)},
        "dynamics_eval": {k: s45.dyn_block(p, ev, tau)
                          for k, p in base_ev.items()},
    }
    # candidate V2, 5 seeds (smoke: 1 seed, 2 epochs, no report write)
    seeds = SEEDS[:1] if smoke else SEEDS
    epochs = 2 if smoke else s45.EPOCHS
    per_seed_ev, per_seed_tr = [], []
    gate_ev, gate_tr, resid_ev, resid_tr = [], [], [], []
    for seed in seeds:
        s45.train_variant("V2_det_rollout", seed, train, anchor_w, sigma0,
                          epochs)
        model = s45.load_model("V2_det_rollout", seed, sigma0, epochs)
        for data, acc, gacc, racc in ((ev, per_seed_ev, gate_ev, resid_ev),
                                      (train, per_seed_tr, gate_tr,
                                       resid_tr)):
            r = s45.rollout_np(model, data, anchor_w)
            acc.append(r["mean"])
            gacc.append(r["gate"])
            racc.append(np.linalg.norm(
                r["mean"] - s45.iterated_pred(anchor_w, data), axis=2)
                / np.sqrt(48))
    ens_ev, ens_tr = np.mean(per_seed_ev, 0), np.mean(per_seed_tr, 0)
    cand = s45.dyn_block(ens_ev, ev, tau)
    cand["per_seed_transition_compact_mae"] = [
        s45.dyn_block(p, ev, tau)["transition_compact_mae_mean_steps124"]
        for p in per_seed_ev]
    cand["per_day"] = {d: s45.dyn_block(ens_ev, ev, tau, ev["days"] == d)
                       for d in sorted(eval_days)}
    train_norm = np.linalg.norm(train["seq_std"].reshape(-1, 48), axis=1)
    thresh = float(np.quantile(train_norm, 0.999))
    cand["rollout_divergence_frac_step10_ensemble"] = float(
        (np.linalg.norm(ens_ev[:, 9], axis=1) > thresh).mean())
    cand["rollout_divergence_frac_step10_per_seed"] = [
        float((np.linalg.norm(p[:, 9], axis=1) > thresh).mean())
        for p in per_seed_ev]
    report["dynamics_eval"]["candidate_V2"] = cand
    for name in ("persistence", "ridge_direct", "ridge_iterated",
                 "candidate_V2"):
        blk = report["dynamics_eval"][name]
        print(name, "transition", round(
            blk["transition_compact_mae_mean_steps124"], 4), "quiet",
            round(blk["quiet_compact_mae_mean_steps124"], 4), "overall",
            round(blk["overall_compact_mae_mean_steps124"], 4), flush=True)

    # dynamics gate
    cand_mae = cand["transition_compact_mae_mean_steps124"]
    rels, per_day_pairs = {}, {}
    for name in ("persistence", "ridge_direct", "ridge_iterated"):
        base_mae = report["dynamics_eval"][name][
            "transition_compact_mae_mean_steps124"]
        rels[name] = float((base_mae - cand_mae) / base_mae)
        per_day_pairs[name] = {}
        for d in sorted(eval_days):
            b = s45.dyn_block(base_ev[name], ev, tau, ev["days"] == d)[
                "transition_compact_mae_mean_steps124"]
            m = cand["per_day"][d]["transition_compact_mae_mean_steps124"]
            per_day_pairs[name][d] = (b, m)
    binding = min(rels, key=rels.get)
    ci = s45.day_cluster_ci_rel(per_day_pairs[binding])
    trans_days_ok = sum(
        1 for d in sorted(eval_days)
        if cand["per_day"][d]["step1"]["transition_n"] > 0)
    if len(eval_days) < 5 or trans_days_ok < len(eval_days) / 2:
        dyn_verdict = "INCONCLUSIVE"
    elif min(rels.values()) >= 0.05 and ci[0] > 0:
        dyn_verdict = "PASS"
    elif min(rels.values()) >= 0.05:
        dyn_verdict = "INCONCLUSIVE"
    else:
        dyn_verdict = "FAIL"
    report["dynamics_gate"] = {
        "rel_improvement_vs": rels, "binding_baseline": binding,
        "day_cluster_ci95_rel_vs_binding": ci,
        "per_day_transition_mae_binding_vs_candidate": {
            d: [float(b), float(m)]
            for d, (b, m) in per_day_pairs[binding].items()},
        "per_day_rel_vs_binding": {
            d: float((b - m) / b)
            for d, (b, m) in per_day_pairs[binding].items()},
        "eval_days": len(eval_days),
        "eval_days_with_transition_windows_step1": trans_days_ok,
        "verdict": dyn_verdict}
    print("dynamics gate", dyn_verdict, rels, "CI", ci, flush=True)
    if smoke:
        print("SMOKE OK (no report written)", flush=True)
        return report

    # risk arms
    last_tr = train["seq_std"][:, 9].astype(np.float64)
    last_ev = ev["seq_std"][:, 9].astype(np.float64)
    gate_tr_m, gate_ev_m = np.mean(gate_tr, 0), np.mean(gate_ev, 0)
    resid_tr_m, resid_ev_m = np.mean(resid_tr, 0), np.mean(resid_ev, 0)
    traj_tr = s45.traj_features(ens_tr, gate_tr_m, resid_tr_m, last_tr)
    traj_ev = s45.traj_features(ens_ev, gate_ev_m, resid_ev_m, last_ev)
    scores = {"lr490": s45.lr490_scores(train, ev)}
    print("LR490 PR-AUC", round(risk_block_safe(
        ev["sustained"], scores["lr490"], ev["days"])
        ["pr_auc_mean_horizons"], 4), flush=True)
    scores["elastic_a"], elastic_sel = elastic_a_scores_parallel(train, ev)
    print("elastic-A PR-AUC", round(risk_block_safe(
        ev["sustained"], scores["elastic_a"], ev["days"])
        ["pr_auc_mean_horizons"], 4), "C", elastic_sel["chosen_C"],
        flush=True)
    scores["hybrid_baseline_plus_world_model"] = s45.hybrid_scores(
        train, ev, traj_tr, traj_ev)
    readout_scores = []
    for i, seed in enumerate(seeds):
        feats_tr = s45.readout_feats(per_seed_tr[i], gate_tr[i],
                                     resid_tr[i], last_tr)
        feats_ev = s45.readout_feats(per_seed_ev[i], gate_ev[i],
                                     resid_ev[i], last_ev)
        readout_scores.append(s45.train_readout(
            seed, feats_tr, train["sustained"], feats_ev, epochs=20))
    scores["standalone_generated_state"] = np.mean(readout_scores, 0)
    risk = {"elastic_a_selection": elastic_sel}
    for name, s in scores.items():
        risk[name] = risk_block_safe(ev["sustained"], s, ev["days"])
        print(name, "PR-AUC", round(risk[name]["pr_auc_mean_horizons"], 4),
              "per-day", {d: (round(v["pr_auc_mean_horizons"], 4)
                              if v["pr_auc_mean_horizons"] is not None
                              else None)
                          for d, v in risk[name]["per_day"].items()},
              flush=True)
    risk["standalone_per_seed_pr_auc"] = [
        risk_block_safe(ev["sustained"], s, ev["days"])
        ["pr_auc_mean_horizons"] for s in readout_scores]
    # per-family risk (benign-or-family target subset)
    risk["per_family_pr_auc_mean_horizons"] = {}
    for fi, fam in enumerate(FAMILIES):
        fam_risk = {}
        for name, s in scores.items():
            prs, ns = [], []
            for j in range(4):
                m = (ev["sustained"][:, j] == 0) | \
                    ev["family_target"][:, j, fi]
                row = s45.risk_row(
                    ev["family_target"][m, j, fi].astype(float), s[m, j])
                prs.append(row["pr_auc"])
                ns.append(int(ev["family_target"][:, j, fi].sum()))
            fam_risk[name] = {
                "pr_auc_mean_horizons": float(np.mean(
                    [p for p in prs if p is not None]))
                if any(p is not None for p in prs) else None,
                "positive_windows_per_horizon": ns}
        risk["per_family_pr_auc_mean_horizons"][fam] = fam_risk
    risk["onset_exploratory"] = {
        name: {f"{sec}s": s45.risk_row(ev["onset"][:, j], s[:, j])
               for j, sec in enumerate(s45.HSEC)}
        for name, s in scores.items()}
    report["risk_eval"] = risk

    # risk gate (hybrid vs strongest matched LR)
    base_pr = {n: risk[n]["pr_auc_mean_horizons"]
               for n in ("lr490", "elastic_a")}
    binding_risk = max(base_pr, key=base_pr.get)
    hybrid_pr = risk["hybrid_baseline_plus_world_model"][
        "pr_auc_mean_horizons"]
    delta = float(hybrid_pr - base_pr[binding_risk])
    per_day_delta = {}
    for d in sorted(eval_days):
        h = risk["hybrid_baseline_plus_world_model"]["per_day"][d][
            "pr_auc_mean_horizons"]
        b = risk[binding_risk]["per_day"][d]["pr_auc_mean_horizons"]
        if h is not None and b is not None:
            per_day_delta[d] = float(h - b)
    ci_risk = day_cluster_ci_delta(per_day_delta) if len(per_day_delta) >= 2 \
        else None
    if len(eval_days) < 5 or ci_risk is None:
        risk_verdict = "INCONCLUSIVE"
    elif delta >= 0.02 and ci_risk[0] > 0:
        risk_verdict = "PASS"
    elif delta >= 0.02:
        risk_verdict = "INCONCLUSIVE"
    else:
        risk_verdict = "FAIL"
    report["risk_gate"] = {
        "hybrid_pr_auc": hybrid_pr, "baseline_pr_auc": base_pr,
        "binding_baseline": binding_risk, "delta_vs_binding": delta,
        "standalone_delta_vs_binding": float(
            risk["standalone_generated_state"]["pr_auc_mean_horizons"]
            - base_pr[binding_risk]),
        "per_day_delta_vs_binding": per_day_delta,
        "day_cluster_ci95_delta": ci_risk, "verdict": risk_verdict}
    print("risk gate", risk_verdict, "delta", round(delta, 4),
          "CI", ci_risk, flush=True)

    # reliability gate
    per_seed = np.array(cand["per_seed_transition_compact_mae"])
    fa = {n: float(np.mean([risk[n]["per_horizon"][f"{s}s"]
                             ["false_alarms_per_benign_hour_at_0p5"]
                             for s in s45.HSEC]))
          for n in ("hybrid_baseline_plus_world_model", "lr490")}
    checks = {
        "zero_diverged_rollouts": bool(
            cand["rollout_divergence_frac_step10_ensemble"] == 0
            and all(f == 0 for f in
                    cand["rollout_divergence_frac_step10_per_seed"])),
        "step10_step1_mae_ratio_le_1p5": bool(
            cand["error_growth_step10_over_step1"] <= 1.5),
        "per_seed_transition_spread_le_5pct": bool(
            (per_seed.max() - per_seed.min()) / per_seed.mean() <= 0.05),
        "hybrid_false_alarms_le_1p5x_lr490": bool(
            fa["hybrid_baseline_plus_world_model"] <= 1.5 * fa["lr490"]),
    }
    report["reliability_gate"] = {
        "checks": checks,
        "error_growth_step10_over_step1":
            cand["error_growth_step10_over_step1"],
        "per_seed_transition_mae": per_seed.tolist(),
        "false_alarms_per_benign_hour_mean_horizons": fa,
        "verdict": "PASS" if all(checks.values()) else "FAIL"}
    report["packet_value_gate"] = {
        "verdict": "FAIL",
        "basis": "ADR-0080 bound; no PCAP in CIDDS-001, no fresh packet "
                 "test predeclared or feasible (ADR-0083)"}
    report["runtime_seconds"] = time.time() - t_start
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"wrote {REPORT} in {report['runtime_seconds']:.0f}s", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed/2 epochs dynamics only, no report write; "
                         "requires states already built")
    args = ap.parse_args()
    if args.download_build:
        download_and_build()
    if args.run or args.smoke:
        run_confirmation(smoke=args.smoke)


if __name__ == "__main__":
    main()
