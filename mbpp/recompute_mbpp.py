#!/usr/bin/env python3
"""Recompute the MBPP analysis (Section 5.6, response to R2#4) from completion-level outcomes.

Input: mbpp/cells/<model>.npz, one row per completion with task (index into the MBPP candidate
pool, 0-88 evaluated), level (0 = original prompt, 1-3 = d of 0.1-0.3), rec (rewrite record),
sample (completion index) and passed (0/1). The outcomes were obtained by executing the
archived completions against the MBPP assertions (derive/README.md).

As in the paper, scores use pass rates. For each task and level, the elasticity is
1 - mean over rewrites of |pass rate of the rewrite - pass rate of the original|. A task enters
when it has the original and rewrites at all three levels. A task is always failed when the
original and every rewrite have pass rate 0. The zero-sensitivity reference draws
Binomial(16, theta)/16 for the original and ten rewrites per level, with theta pooled over the
original and the three level means, 200 repetitions, seed 20260928.

Usage: python mbpp/recompute_mbpp.py --out reproduced/mbpp.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MODELS = {"mbpp_qwen7b": "Qwen2.5-Coder-7B", "mbpp_oc8b": "OpenCoder-8B", "mbpp_gran8b": "Granite-8B-Code",
          "mbpp_dsc67": "DS-Coder-6.7B", "mbpp_cl7b": "CodeLlama-7B"}
D = (1, 2, 3)
M, EPS, NVAR = 16, 1e-9, 10


def auc(c):
    return ((0.1 / 3.0) * (c[0] + 4.0 * c[1] + c[2])) / 0.3


def model(key):
    z = np.load(HERE / "cells" / f"{key}.npz")
    rate = defaultdict(list)
    for t, l, r, y in zip(z["task"].tolist(), z["level"].tolist(), z["rec"].tolist(), z["passed"].tolist()):
        rate[t, l, r].append(y)
    base, var = {}, defaultdict(list)
    for (t, l, r), ys in sorted(rate.items()):
        if l == 0:
            base[t] = float(np.mean(ys))
        else:
            var[t, l].append(float(np.mean(ys)))
    E, P0, tasks = [], [], []
    for t in sorted(base):
        if all(var.get((t, d)) for d in D):
            E.append([1.0 - float(np.mean(np.abs(np.array(var[t, d]) - base[t]))) for d in D])
            P0.append(base[t]); tasks.append(t)
    E, P0 = np.array(E), np.array(P0)
    degen = np.array([P0[i] <= EPS and all(max(var[t, d]) <= EPS for d in D) for i, t in enumerate(tasks)])
    slv = P0 > EPS
    a_all = auc(E.mean(0))
    a_nd = auc(E[~degen].mean(0))
    a_slv = auc(E[slv].mean(0))
    w = float(degen.mean())
    theta = np.array([np.mean([P0[i]] + [np.mean(var[t, d]) for d in D]) for i, t in enumerate(tasks)])
    n_var = sorted({len(var[t, d]) for t in tasks for d in D})
    return {"n_tasks": len(tasks), "tasks": [min(tasks), max(tasks)], "rewrites_per_level": n_var,
            "pass_at_1": float(P0.mean()), "auc_all": a_all, "auc_nondegen": a_nd, "auc_solvable": a_slv,
            "always_failed_share": w,
            "identity_residual": abs(a_all - (w * 2 / 3 + (1 - w) * a_nd)), "_theta": theta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260928)
    a = ap.parse_args()
    res = {k: model(k) for k in MODELS}
    p1 = np.array([res[k]["pass_at_1"] for k in MODELS])
    aa = np.array([res[k]["auc_all"] for k in MODELS])
    asv = np.array([res[k]["auc_solvable"] for k in MODELS])
    dg = np.array([res[k]["always_failed_share"] for k in MODELS])
    rng = np.random.default_rng(a.seed)
    ra, rs = [], []
    for _ in range(a.reps):
        na, ns = [], []
        for k in MODELS:
            th = res[k]["_theta"]; n = th.size
            b = rng.binomial(M, th) / M
            sl = b > EPS
            ca, cs = [], []
            for _d in D:
                v = rng.binomial(M, np.repeat(th, NVAR).reshape(n, NVAR)) / M
                e = 1.0 - np.abs(v - b[:, None]).mean(axis=1)
                ca.append(float(e.mean())); cs.append(float(e[sl].mean()) if sl.any() else np.nan)
            na.append(auc(ca)); ns.append(auc(cs))
        ra.append(spearmanr(p1, na)[0])
        ns = np.array(ns); m = ~np.isnan(ns)
        rs.append(spearmanr(p1[m], ns[m])[0])
    cross = {"pass_vs_always_failed": dict(zip(("rho", "p"), map(float, spearmanr(p1, dg)))),
             "pass_vs_auc_all": dict(zip(("rho", "p"), map(float, spearmanr(p1, aa)))),
             "pass_vs_auc_solved": dict(zip(("rho", "p"), map(float, spearmanr(p1, asv)))),
             "null_all": {"mean": float(np.mean(ra)), "ci": [float(np.percentile(ra, 2.5)), float(np.percentile(ra, 97.5))]},
             "null_solved": {"mean": float(np.mean(rs)), "ci": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]}}
    for k in res:
        res[k].pop("_theta")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"models": res, "cross_model": cross}, indent=2) + "\n")
    for k, v in res.items():
        print(f"{MODELS[k]:18s} tasks {v['n_tasks']} ({v['tasks'][0]}-{v['tasks'][1]}), rewrites/level {v['rewrites_per_level']}, "
              f"Pass@1 {v['pass_at_1']:.3f}, AUC-E {v['auc_all']:.4f}, always failed {v['always_failed_share']:.3f}, "
              f"identity residual {v['identity_residual']:.1e}")
    c = cross
    print(f"Pass@1 vs always-failed share: rho {c['pass_vs_always_failed']['rho']:+.3f} (p {c['pass_vs_always_failed']['p']:.3f})")
    print(f"Pass@1 vs AUC-E, all tasks: rho {c['pass_vs_auc_all']['rho']:+.3f}; pooled reference {c['null_all']['mean']:+.3f}")
    print(f"Pass@1 vs AUC-E, solved tasks: rho {c['pass_vs_auc_solved']['rho']:+.3f}; pooled reference {c['null_solved']['mean']:+.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
