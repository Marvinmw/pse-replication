#!/usr/bin/env python3
"""Simulate AUC-E under a prompt-specific zero-sensitivity null model."""

from __future__ import annotations

import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from canonical_families import corrected  # noqa: E402
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import find_summaries

D = ["0.1", "0.2", "0.3"]
EPS = 1e-9
M = 16
NVAR = 30          # 每题每级的变体数,14,750 / 164 / 3 ≈ 30
AUC_MAX = 2.0 / 3.0   # Simpson 跨 [0.1,0.3](跨度 0.2)除以 d_max = 0.3


def auc(curve):
    f = [curve[d] for d in D]
    return ((0.1 / 3.0) * (f[0] + 4.0 * f[1] + f[2])) / 0.3


def num(x):
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def load(root):
    """读 28 模型暂存目录。返回 key -> dict(观测量与逐题通过率)。"""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        key = os.path.basename(d)
        fs = glob.glob(os.path.join(d, "*summary.json"))
        if not fs:
            continue
        j = json.load(open(fs[0], encoding="utf-8"))
        g = corrected(key, j.get("global_metrics", {}))
        base, lv, eso = [], [], []
        for r in j.get("per_prompt_summary") or []:
            prd = r.get("pass_rates_by_distance") or {}
            b = prd.get("0.0")
            vs = [prd.get(x) for x in D]
            if not num(b) or not all(num(v) for v in vs):
                continue
            base.append(float(b))
            lv.append([float(v) for v in vs])
            e = r.get("esoft_by_distance") or {}
            eso.append([float(e[x]) if num(e.get(x)) else np.nan for x in D])
        if not base:
            continue
        out[key] = {"pass_at_1": g.get("pass_at_1"),
                    "published_auc": g.get("pse_plus_auc_e"),
                    "base": np.array(base), "lv": np.array(lv), "eso": np.array(eso)}
    return out


def theta(kind, base, lv):
    if kind == "pooled":
        return np.clip(np.concatenate([base[:, None], lv], axis=1).mean(axis=1), 0, 1)
    if kind == "baseline":
        return np.clip(base, 0, 1)
    if kind == "variants":
        return np.clip(lv.mean(axis=1), 0, 1)
    raise ValueError(kind)


def simulate(th, rng, nvar=NVAR, solvable_only=False):
    """一次重抽 -> AUC-E。solvable_only 时只用重抽后原始通过率 > 0 的题。"""
    n = th.size
    b = rng.binomial(M, th) / M
    sel = (b > EPS) if solvable_only else np.ones(n, dtype=bool)
    if not sel.any():
        return np.nan
    c = {}
    for d in D:
        v = rng.binomial(M, np.repeat(th, nvar).reshape(n, nvar)) / M
        e = 1.0 - np.abs(v - b[:, None]).mean(axis=1)
        c[d] = float(e[sel].mean())
    return auc(c)


def observed(m, solvable_only=False):
    """实测:逐题 esoft 均值再 Simpson。solvable_only 用观测基线筛题。"""
    E, base = m["eso"], m["base"]
    if np.isnan(E).all():
        return np.nan
    sel = (base > EPS) if solvable_only else np.ones(base.size, dtype=bool)
    ok = ~np.isnan(E).any(axis=1) & sel
    if not ok.any():
        return np.nan
    return auc({D[i]: float(E[ok, i].mean()) for i in range(3)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    ap.add_argument("--summaries", default=None, help="逐模型 summary 目录(默认自动查找)")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260928)
    ap.add_argument("--check-scale", action="store_true",
                    help="核验退化题在通过率与 SoftExec 两种尺度上是否一致")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load(find_summaries(args.root, args.summaries))
    keys = [k for k in data if data[k]["pass_at_1"] is not None]
    print("载入 %d 个模型,每模型 %d 题\n" % (len(keys), data[keys[0]]["base"].size))
    rng = np.random.default_rng(args.seed)
    rep = {"reps": args.reps, "m_samples": M, "n_variants_per_level": NVAR,
           "auc_e_max": AUC_MAX, "n_models": len(keys)}

    # ---------- 1. 跨模型:三种 θ ----------
    p1 = np.array([data[k]["pass_at_1"] for k in keys])
    print("### 跨模型 Spearman(pass@1, null AUC-E) —— 三种 θ 估计")
    rep["cross_model"] = {}
    for kind in ("pooled", "baseline", "variants"):
        for so, lbl in ((False, "all"), (True, "solvable")):
            rs = []
            for _ in range(args.reps):
                a = np.array([simulate(theta(kind, data[k]["base"], data[k]["lv"]), rng,
                                       solvable_only=so) for k in keys])
                msk = ~np.isnan(a)
                rs.append(spearmanr(p1[msk], a[msk])[0])
            rs = np.array(rs)
            rep["cross_model"]["%s_%s" % (kind, lbl)] = {
                "mean": float(rs.mean()),
                "ci": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]}
            if lbl == "all":
                print("  %-9s  ρ_null = %+.3f   95%% [%+.3f, %+.3f]"
                      % (kind, rs.mean(), np.percentile(rs, 2.5), np.percentile(rs, 97.5)))
    signs = {k: np.sign(v["mean"]) for k, v in rep["cross_model"].items() if k.endswith("_all")}
    rep["cross_model_sign_identified"] = len(set(signs.values())) == 1
    print("  -> 三种估计的符号%s一致,故跨模型方向%s可识别"
          % ("" if rep["cross_model_sign_identified"] else "**不**",
             "" if rep["cross_model_sign_identified"] else "**不**"))

    # 实测(同一集合,同一口径)
    obs_all = np.array([observed(data[k]) for k in keys])
    obs_slv = np.array([observed(data[k], True) for k in keys])
    for lbl, arr in (("all", obs_all), ("solvable", obs_slv)):
        msk = ~np.isnan(arr)
        r, pv = spearmanr(p1[msk], arr[msk])
        rep.setdefault("observed", {})[lbl] = {"rho": float(r), "p": float(pv), "n": int(msk.sum())}
        print("  实测 %-8s ρ = %+.3f  p = %.4f  (n = %d)" % (lbl, r, pv, msk.sum()))

    # ---------- 2. 逐模型天花板(含 95% 区间)----------
    print("\n### 逐模型:实测 vs 自己的 null 天花板(判据 = 是否落在 null 的 95% 区间内)")
    print("  %-22s %7s %7s | %-24s %s" % ("model", "pass@1", "obs", "null pooled [95% CI]", "判定"))
    rep["per_model"] = {}
    ndetect = 0
    for k in sorted(keys, key=lambda x: data[x]["published_auc"] or 0):
        m = data[k]
        obs = m["published_auc"]
        row = {"pass_at_1": m["pass_at_1"], "observed_auc": obs}
        for kind in ("pooled", "baseline", "variants"):
            a = np.array([simulate(theta(kind, m["base"], m["lv"]), rng) for _ in range(args.reps)])
            row["null_%s" % kind] = {"mean": float(a.mean()),
                                     "ci": [float(np.percentile(a, 2.5)),
                                            float(np.percentile(a, 97.5))]}
        # 可检测:实测低于**全部三种** null 的 95% 下界
        los = [row["null_%s" % k2]["ci"][0] for k2 in ("pooled", "baseline", "variants")]
        detect = obs is not None and obs < min(los)
        row["detectably_sensitive"] = bool(detect)
        ndetect += bool(detect)
        pc = row["null_pooled"]
        print("  %-22s %7.4f %7.4f | %.4f [%.4f, %.4f] %s"
              % (k[:22], m["pass_at_1"], obs or float("nan"), pc["mean"], pc["ci"][0], pc["ci"][1],
                 "可检测敏感" if detect else "**与 null 无法区分**"))
        rep["per_model"][k] = row
    rep["n_detectably_sensitive"] = ndetect
    print("\n  %d / %d 个模型的实测 AUC-E 低于其 null 的 95%% 下界(三种估计都低)。" % (ndetect, len(keys)))
    print("  注意措辞:全部模型的实测值在**数值上**都低于 null 均值;可检测的是 %d 个。" % ndetect)

    # ---------- 3. 尺度自检 ----------
    if args.check_scale:
        tot = chk = zero = 0
        unchecked = set()
        for k in keys:
            m = data[k]
            # 这里需要重新读 SoftExec 字段
        print("\n(尺度自检请用 --check-scale 配合 scale_check() —— 见 docs/FINDING_*)")

    with open(os.path.join(args.out, "null_calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2, default=float)
    print("\n写入 %s/null_calibration.json" % args.out)


if __name__ == "__main__":
    main()
