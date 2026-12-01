#!/usr/bin/env python3
"""Reproduce the full-pool and audit-filtered estimates from completion-level records."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, kruskal, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis/scripts"))
from canonical_families import FAMILY, MODELS, NAME, PARAMS  # noqa: E402

OUTD = HERE
D = (1, 2, 3)
M = 16
EPS = 1e-9


def auc(c):
    return ((0.1 / 3.0) * (c[0] + 4 * c[1] + c[2])) / 0.3


def soft(y, a):
    ok = ~np.isnan(a)
    if not ok.any():
        return np.nan
    w = np.exp(a[ok] - a[ok].max())
    return float((w * y[ok]).sum() / w.sum())


def load_model(key):
    z = np.load(OUTD / "cells" / (key + ".npz"))
    g = defaultdict(list)
    for t, l, p, y, lp, nt in zip(z["task"], z["level"], z["pos"], z["passed"], z["lp_sum"], z["ntok"]):
        g[(int(t), int(l), int(p))].append((float(y), float(lp), int(nt)))
    cells = {}
    for k, v in g.items():
        y = np.array([x[0] for x in v])
        lp = np.array([x[1] for x in v])
        nt = np.array([max(x[2], 1) for x in v])
        has_lp = not np.isnan(lp).all()
        cells[k] = {"bin": float(y.mean()), "n": len(v),
                    "sum": soft(y, lp) if has_lp else np.nan,
                    "mean": soft(y, lp / nt) if has_lp else np.nan,
                    "conf": np.exp(lp / nt) if has_lp else None, "y": y}
    return cells


def keep_fn(subset):
    if subset == "all":
        return lambda task, level, position: True
    flags = json.loads((HERE / "audit_flags.json").read_text())
    return lambda task, level, position: flags[f"HE{task:03d}/0.{level}/{position:02d}"] == "NO"


def model_metrics(cells, keep, rng, reps):
    tasks = sorted({t for (t, l, p) in cells if l == 0})
    per = {}  # t -> {l: [variant cells]}
    for (t, l, p), c in cells.items():
        if l == 0 or not keep(t, l, p):
            continue
        per.setdefault(t, {}).setdefault(l, []).append(c)
    base = {t: cells[(t, 0, -1)] for t in tasks}
    paired = [t for t in tasks if t in per and all(l in per[t] for l in D)]
    out = {"n_tasks": len(tasks), "n_tasks_paired": len(paired),
           "n_variants_kept": sum(len(v) for t in per for v in per[t].values()),
           "pass_at_1": float(np.mean([base[t]["bin"] for t in tasks]))}

    def curve(score, order, tset, by_level_tasks=None):
        c = []
        for l in D:
            ts = tset if by_level_tasks is None else [t for t in tasks if t in per and l in per[t]]
            e = []
            for t in ts:
                b = base[t][score]
                vs = np.array([v[score] for v in per[t][l]])
                if np.isnan(b) or np.isnan(vs).any():
                    return None
                e.append(1 - abs(b - vs.mean()) if order == "pool" else float(np.mean(1 - np.abs(b - vs))))
            c.append(float(np.mean(e)) if e else np.nan)
        return c

    for name, score, order in (("pse_sum", "sum", "abs"), ("pse_mean", "mean", "abs"),
                               ("pselight", "bin", "pool"), ("bin_abs", "bin", "abs")):
        for mode, tset, blt in (("paired", paired, None), ("available", None, True)):
            c = curve(score, order, tset, blt)
            out["%s_%s" % (name, mode)] = None if c is None else {"curve": c, "auc_e": auc(c)}
    # 每级 Pass@1 变化(逐题先对变体取均值,再对题取均值);paired 与 available 两版
    for mode in ("paired", "available"):
        ch = {}
        for l in D:
            ts = paired if mode == "paired" else [t for t in tasks if t in per and l in per[t]]
            d = [np.mean([v["bin"] for v in per[t][l]]) - base[t]["bin"] for t in ts]
            ch["0.%d" % l] = {"mean": float(np.mean(d)) if d else None,
                              "median": float(np.median(d)) if d else None, "n_tasks": len(ts)}
        out["pass_change_" + mode] = ch
    # 同尺度 null(bin_abs,paired 题集,实际变体数)
    if paired and reps:
        b = np.array([base[t]["bin"] for t in paired])
        lv = np.array([[np.mean([v["bin"] for v in per[t][l]]) for l in D] for t in paired])
        nv = np.array([[len(per[t][l]) for l in D] for t in paired])
        th = {"pooled": np.clip(np.concatenate([b[:, None], lv], 1).mean(1), 0, 1),
              "baseline": np.clip(b, 0, 1), "variants": np.clip(lv.mean(1), 0, 1)}
        obs = out["bin_abs_paired"]["auc_e"]
        nulls = {}
        for k, theta in th.items():
            sims = []
            for _ in range(reps):
                bb = rng.binomial(M, theta) / M
                c = []
                for j in range(3):
                    e = [1 - np.mean(np.abs(rng.binomial(M, theta[i], nv[i, j]) / M - bb[i]))
                         for i in range(len(theta))]
                    c.append(np.mean(e))
                sims.append(auc(c))
            sims = np.array(sims)
            nulls[k] = {"mean": float(sims.mean()), "p2_5": float(np.percentile(sims, 2.5))}
        out["null"] = nulls
        out["sensitive"] = bool(all(obs < v["p2_5"] for v in nulls.values()))
        out["margin"] = float(min(v["mean"] for v in nulls.values()) - obs)
    # 置信与 ECE(有 logprob 时;几何平均概率,10 桶),在 paired 题集的保留变体上
    conf, ys = [], []
    for t in paired:
        for l in D:
            for v in per[t][l]:
                if v["conf"] is not None:
                    conf.extend(v["conf"]); ys.extend(v["y"])
    if conf:
        conf, ys = np.array(conf), np.array(ys)
        bins = np.clip((conf * 10).astype(int), 0, 9)
        ece = sum(abs(conf[bins == i].mean() - ys[bins == i].mean()) * (bins == i).mean()
                  for i in range(10) if (bins == i).any())
        out["calibration"] = {"n_samples": int(conf.size), "mean_conf": float(conf.mean()),
                              "accuracy": float(ys.mean()), "ece": float(ece)}
    return out


def perm_spearman(x, y, rng, n):
    r = spearmanr(x, y).correlation
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    boot = []
    idx = np.arange(len(x))
    for _ in range(2000):
        s = rng.choice(idx, len(idx))
        if len(set(np.asarray(x)[s])) > 2:
            boot.append(spearmanr(np.asarray(x)[s], np.asarray(y)[s]).correlation)
    return {"rho": float(r), "p_perm": float((np.abs(null) >= abs(r) - 1e-12).mean()),
            "ci95": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))], "n": len(x)}


def cross_model(res, metric, rng, perm):
    ks = [k for k in res if res[k].get(metric)]
    if len(ks) < 5:
        return None
    pa = np.array([res[k]["pass_at_1"] for k in ks])
    ae = np.array([res[k][metric]["auc_e"] for k in ks])
    out = {"pass_vs_auce": perm_spearman(pa, ae, rng, perm),
           "params_vs_auce": perm_spearman(np.array([PARAMS[k] for k in ks]), ae, rng, perm)}
    fam = defaultdict(list)
    for k, a in zip(ks, ae):
        fam[FAMILY[k]].append(a)
    groups = [v for v in fam.values() if len(v) > 1]
    h = kruskal(*groups)
    out["family_kw"] = {"H": float(h.statistic), "p": float(h.pvalue),
                        "n": sum(map(len, groups)), "k": len(groups)}
    mg = [k for k in ks if res[k].get("margin") is not None]
    if len(mg) >= 5:
        out["pass_vs_margin"] = perm_spearman(np.array([res[k]["pass_at_1"] for k in mg]),
                                              np.array([res[k]["margin"] for k in mg]), rng, perm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--perm", type=int, default=20000)
    ap.add_argument("--out", type=Path, default=Path("reproduced/uniform.json"))
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    models = list(json.loads((HERE / "expected.json").read_text())["all"]["models"])
    report = {"subsets": {}}
    cache = {k: load_model(k) for k in models}
    for subset in ("all", "old_spec_no"):
        rng = np.random.default_rng(a.seed)
        res = {k: model_metrics(cache[k], keep_fn(subset), rng, a.reps) for k in models}
        sub = {"models": res}
        for metric in ("pse_sum_paired", "pse_mean_paired", "pselight_paired", "bin_abs_paired"):
            sub["cross_" + metric] = cross_model(res, metric, rng, a.perm)
        if subset != "all" and "all" in report["subsets"]:
            ref = report["subsets"]["all"]["models"]
            for metric in ("pse_sum_paired", "pse_mean_paired", "pselight_paired"):
                ks = [k for k in res if res[k].get(metric) and ref[k].get(metric)]
                if len(ks) >= 5:
                    tau = kendalltau([ref[k][metric]["auc_e"] for k in ks], [res[k][metric]["auc_e"] for k in ks])
                    sub["rank_vs_all_" + metric] = {"kendall_tau": float(tau.statistic), "n": len(ks),
                                                    "max_abs_shift": float(max(abs(ref[k][metric]["auc_e"] - res[k][metric]["auc_e"]) for k in ks))}
        sub["n_sensitive"] = sum(bool(v.get("sensitive")) for v in res.values())
        report["subsets"][subset] = sub
        print(subset, "done; sensitive", sub["n_sensitive"], "/", len(models), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report["subsets"], indent=2) + "\n")
    print("written", a.out)


if __name__ == "__main__":
    main()
