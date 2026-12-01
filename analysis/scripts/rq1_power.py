#!/usr/bin/env python3
"""Estimate permutation-test power for Spearman correlation by simulation."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr


def power_at(rho_true, n, reps, alpha=0.05, rng=None):
    """用 Gaussian copula 造真实相关为 rho_true 的数据,返回拒绝率。

    Spearman 与 Pearson 在高斯 copula 下的换算:rho_s = (6/pi) * arcsin(r/2)。
    反解得 r = 2 * sin(pi * rho_s / 6)。
    """
    rng = rng or np.random.default_rng(0)
    r = 2.0 * np.sin(np.pi * rho_true / 6.0)
    cov = np.array([[1.0, r], [r, 1.0]])
    L = np.linalg.cholesky(cov)
    rej = 0
    for _ in range(reps):
        z = rng.standard_normal((2, n))
        x, y = L @ z
        obs, _ = spearmanr(x, y)
        # 置换检验:比解析 p 值更贴近论文的做法
        null = np.empty(200)
        for i in range(200):
            null[i] = spearmanr(x, rng.permutation(y))[0]
        p = float((np.abs(null) >= abs(obs)).mean())
        rej += (p < alpha)
    return rej / reps


def mde(n, reps, rng, target=0.80):
    """最小可侦测效应:二分找到功效达 target 的 rho。"""
    lo, hi = 0.05, 0.95
    for _ in range(7):
        mid = (lo + hi) / 2
        if power_at(mid, n, reps, rng=rng) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261005)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rep = {"reps_per_cell": args.reps, "alpha": 0.05,
           "method": "Gaussian copula + permutation test (200 draws per sample)"}
    print("功效表(置换检验,alpha = 0.05,每格 %d 次重复)\n" % args.reps)
    print("  %-10s %s" % ("真实 rho", "".join("%10s" % ("n=%d" % n) for n in (14, 23, 28, 50, 100))))
    print("  " + "-" * 54)
    grid = {}
    for rho in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        row = []
        for n in (14, 23, 28, 50, 100):
            pw = power_at(rho, n, args.reps, rng=rng)
            row.append(pw)
            grid.setdefault(str(rho), {})[str(n)] = pw
        print("  %-10.1f %s" % (rho, "".join("%9.0f%%" % (100 * p) for p in row)))
    rep["power_grid"] = grid

    print("\n最小可侦测效应(功效 = 80%):")
    for n in (14, 23, 28):
        m = mde(n, max(200, args.reps // 3), rng)
        print("  n = %-4d  |rho| >= %.2f" % (n, m))
        rep.setdefault("mde_80", {})[str(n)] = m

    # 实测值在这张表里的位置
    # 2026-11-28:实测值直接读 rq1_consistent.json,不再硬编码(Python-Code-13B 更正后已变)
    _rq1 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "results", "rq1_consistent", "rq1_consistent.json")))
    obs, n_obs = round(_rq1["rho"], 4), _rq1["n"]
    pw_obs = power_at(abs(obs), n_obs, args.reps, rng=rng)
    rep["power_at_observed"] = {"observed_rho": obs, "n": n_obs, "power": pw_obs}
    print("\n实测 rho = %.3f(n = %d)处的功效:%.0f%%" % (obs, n_obs, 100 * pw_obs))
    print("  -> 若真实相关恰为实测值,这个样本量只有约 %.0f%% 的概率侦测到它。" % (100 * pw_obs))

    with open(os.path.join(args.out, "rq1_power.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print("\n写入 %s/rq1_power.json" % args.out)


if __name__ == "__main__":
    main()
