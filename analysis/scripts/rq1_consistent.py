#!/usr/bin/env python3
"""Compute the cross-model Pass@1 and AUC-E association and its uncertainty."""

from __future__ import annotations

import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from canonical_families import corrected  # noqa: E402
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import find_summaries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    ap.add_argument("--summaries", default=None, help="逐模型 summary 目录(默认自动查找)")
    ap.add_argument("--perm", type=int, default=20000)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260928)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for d in sorted(glob.glob(os.path.join(find_summaries(args.root, args.summaries), "*"))):
        fs = glob.glob(os.path.join(d, "*summary.json"))
        if not fs:
            continue
        g = corrected(os.path.basename(d), json.load(open(fs[0], encoding="utf-8")).get("global_metrics", {}))
        p, a = g.get("pass_at_1"), g.get("pse_plus_auc_e")
        if p is None or a is None:
            continue
        rows.append((os.path.basename(d), float(p), float(a)))
    p1 = np.array([r[1] for r in rows])
    ae = np.array([r[2] for r in rows])
    n = len(rows)
    print("Model-level summaries (n = %d)\n" % n)

    rho, _ = spearmanr(p1, ae)
    rng = np.random.default_rng(args.seed)
    # 置换检验:打乱一列,双尾
    null = np.empty(args.perm)
    for i in range(args.perm):
        null[i] = spearmanr(p1, rng.permutation(ae))[0]
    pperm = float((np.abs(null) >= abs(rho)).mean())
    # bootstrap CI
    bs = []
    for _ in range(args.boot):
        idx = rng.integers(0, n, n)
        if len(set(idx)) < 3:
            continue
        r = spearmanr(p1[idx], ae[idx])[0]
        if r == r:
            bs.append(r)
    bs = np.sort(np.array(bs))
    lo, hi = float(bs[int(.025 * len(bs))]), float(bs[int(.975 * len(bs))])
    # 四象限(按各自中位数切)
    mp, ma = float(np.median(p1)), float(np.median(ae))
    q = {"HH": int(((p1 >= mp) & (ae >= ma)).sum()), "HL": int(((p1 >= mp) & (ae < ma)).sum()),
         "LH": int(((p1 < mp) & (ae >= ma)).sum()), "LL": int(((p1 < mp) & (ae < ma)).sum())}

    print("  Spearman ρ            %+.4f" % rho)
    print("  置换检验 p (%d 次)   %.4f" % (args.perm, pperm))
    print("  bootstrap 95%% CI      [%+.3f, %+.3f]  (宽 %.3f)" % (lo, hi, hi - lo))
    print("  四象限 HH/HL/LH/LL    %d/%d/%d/%d" % (q["HH"], q["HL"], q["LH"], q["LL"]))
    print("  Pass@1 范围           %.3f – %.3f" % (p1.min(), p1.max()))
    print("  AUC-E 范围            %.3f – %.3f" % (ae.min(), ae.max()))

    rep = {"n": n, "rho": float(rho), "p_permutation": pperm, "perm_draws": args.perm,
           "ci_bootstrap_95": [lo, hi], "ci_width": hi - lo, "quadrants": q,
           "pass_at_1_range": [float(p1.min()), float(p1.max())],
           "auc_e_range": [float(ae.min()), float(ae.max())],
           "note": "Pass@1 and AUC-E use the same model-level evaluation summaries.",
           "models": [{"key": k, "pass_at_1": p, "auc_e": a} for k, p, a in rows]}
    with open(os.path.join(args.out, "rq1_consistent.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print("写入 %s/rq1_consistent.json" % args.out)


if __name__ == "__main__":
    main()
