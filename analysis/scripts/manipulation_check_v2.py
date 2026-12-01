#!/usr/bin/env python3
"""Manipulation check, second part (same grouping, folds and features as manipulation_check.py).

* Personality: out-of-fold confusion matrix, per-template recall and Cohen's kappa.
* Valence contrasts: anxious vs calm, frustrated vs excited, stressed vs confident
  (Mann-Whitney test and Cliff's delta on the out-of-fold probability of positive valence).
* Style intensity by level: the out-of-fold probability of the intended label is used as a
  measured intensity; Jonckheere-Terpstra test across d = 0.1, 0.2, 0.3.

Usage:
    python analysis/scripts/manipulation_check_v2.py --out reproduced/manipulation
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy.stats import mannwhitneyu, rankdata
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score

# 不从 manipulation_check 导入 —— 那个模块还拉 loguru 等画图侧依赖,
# 本脚本只需 numpy/scipy/sklearn。两处定义与它逐字一致,改动须同步。
import re

CIRCUMPLEX = {
    "excited":    (+0.8, +0.9),
    "confident":  (+0.7, +0.4),
    "focused":    (+0.3, +0.5),
    "calm":       (+0.5, -0.6),
    "tired":      (-0.3, -0.8),
    "anxious":    (-0.6, +0.7),
    "stressed":   (-0.7, +0.8),
    "frustrated": (-0.8, +0.6),
}


def docstring_of(code: str) -> str:
    """取出 docstring。签名行按设计逐字不变,测它等于测噪声。"""
    m = re.search(r'("""|\'\'\')(.*?)\1', code, re.S)
    if m:
        return m.group(2)
    lines = code.split("\n")
    for i, l in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(", l):
            return "\n".join(lines[i + 1:])
    return code

D_LEVELS = [0.1, 0.2, 0.3]


def jt_test(groups):
    """Jonckheere–Terpstra:有序备择 H1: theta_1 <= theta_2 <= ... 的正态近似 z。

    统计量 U = sum over i<j of #{x in g_i, y in g_j : y > x} (+0.5 для ties)。
    """
    k = len(groups)
    U = 0.0
    for i, j in itertools.combinations(range(k), 2):
        a, b = np.asarray(groups[i]), np.asarray(groups[j])
        gt = (b[:, None] > a[None, :]).sum()
        eq = (b[:, None] == a[None, :]).sum()
        U += gt + 0.5 * eq
    n = np.array([len(g) for g in groups], dtype=float)
    N = n.sum()
    mu = (N ** 2 - (n ** 2).sum()) / 4.0
    var = (N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72.0
    z = (U - mu) / np.sqrt(var) if var > 0 else float("nan")
    return float(U), float(z)


def cliffs_delta(a, b):
    """Cliff's delta:非参数效应量,范围 [-1, 1]。|d| 0.147/0.33/0.474 ≈ 小/中/大。"""
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def rank_biserial(a, b, U):
    return float(2.0 * U / (len(a) * len(b)) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--variants", default="data/variants/humaneval_variants.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsample", type=int, default=9000,
                    help="控制运行时间;抽样覆盖全部 prompt 与全部 d")
    ap.add_argument("--seed", type=int, default=20260928)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = json.load(open(os.path.join(args.root, args.variants), encoding="utf-8"))
    recs = []
    for orig, by_d in data.items():
        for dk, vs in by_d.items():
            d = float(dk)
            for v in vs:
                recs.append({"prompt": orig, "d": d, "doc": docstring_of(v["code"]),
                             "emotion": v.get("emotion"), "personality": v.get("personality")})
    print("变体 %d 条,prompt %d 道" % (len(recs), len(data)))

    idx = rng.choice(len(recs), size=min(args.subsample, len(recs)), replace=False)
    sub = [recs[i] for i in idx]
    docs = [r["doc"] for r in sub]
    ye = np.array([r["emotion"] for r in sub])
    yp = np.array([r["personality"] for r in sub])
    dd = np.array([r["d"] for r in sub])
    gs = [r["prompt"] for r in sub]
    gid = {g: i for i, g in enumerate(sorted(set(gs)))}
    groups = np.array([gid[g] for g in gs])
    nsp = min(5, len(gid))
    gkf = GroupKFold(n_splits=nsp)
    print("子样本 %d 条,按题分组 %d 组 %d 折\n" % (len(sub), len(gid), nsp))

    X = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
    rep = {"n_variants_total": len(recs), "n_subsample": len(sub),
           "n_groups": len(gid), "n_splits": nsp,
           "grouping": "GroupKFold by base prompt", "scores": "out-of-fold"}

    # ============ P3 人格:混淆矩阵 + chance-corrected 一致性 ============
    print("===== P3 人格 manipulation:混淆矩阵与 kappa =====")
    clf = LogisticRegression(max_iter=3000)
    pred_p = cross_val_predict(clf, X, yp, cv=gkf, groups=groups, n_jobs=-1)
    labs = sorted(set(yp))
    cm = confusion_matrix(yp, pred_p, labels=labs)
    acc = float((pred_p == yp).mean())
    kap = float(cohen_kappa_score(yp, pred_p, labels=labs))
    dum = float(cross_val_score(DummyClassifier(strategy="most_frequent"), X, yp,
                                cv=gkf, groups=groups).mean())
    print("  折外准确率 %.3f(多数类 %.3f,随机 %.3f);意图 vs 测得的 Cohen's kappa = %.3f"
          % (acc, dum, 1.0 / len(labs), kap))
    print("  混淆矩阵(行=意图,列=测得),对角线命中率:")
    hdr = "    %-14s" % "" + "".join("%8s" % l[:7] for l in labs)
    print(hdr)
    for i, l in enumerate(labs):
        row = cm[i]
        print("    %-14s" % l[:14] + "".join("%8d" % x for x in row)
              + "   命中 %.2f" % (row[i] / row.sum() if row.sum() else 0))
    rep["P3_personality"] = {"labels": labs, "confusion_matrix": cm.tolist(),
                             "oof_accuracy": acc, "majority_class": dum,
                             "chance": 1.0 / len(labs), "cohen_kappa": kap,
                             "per_label_recall": {l: float(cm[i][i] / cm[i].sum())
                                                  for i, l in enumerate(labs) if cm[i].sum()}}

    # ============ P2 成对:anxious vs calm 的 valence 差异与效应量 ============
    print("\n===== P2 anxious vs calm 的 valence 差异与效应量 =====")
    pos = [e for e, (v, a) in CIRCUMPLEX.items() if v >= 0.3]
    neg = [e for e, (v, a) in CIRCUMPLEX.items() if v <= -0.3]
    mask = np.array([e in pos or e in neg for e in ye])
    ybin = np.array([1 if e in pos else 0 for e in ye])[mask]
    Xb, gb = X[mask], groups[mask]
    nb = min(5, len(set(gb)))
    oof_val = np.full(len(ye), np.nan)
    oof_val[mask] = cross_val_predict(LogisticRegression(max_iter=3000), Xb, ybin,
                                      cv=GroupKFold(n_splits=nb), groups=gb,
                                      method="predict_proba", n_jobs=-1)[:, 1]
    rep["P2_pairwise"] = {}
    for e1, e2 in (("anxious", "calm"), ("frustrated", "excited"), ("stressed", "confident")):
        a = oof_val[(ye == e1) & ~np.isnan(oof_val)]
        b = oof_val[(ye == e2) & ~np.isnan(oof_val)]
        if len(a) < 10 or len(b) < 10:
            print("  %s vs %s:样本不足,跳过" % (e1, e2)); continue
        U, p = mannwhitneyu(a, b, alternative="two-sided")
        cd = cliffs_delta(a, b)
        rb = rank_biserial(a, b, U)
        print("  %-11s vs %-11s  正效价概率均值 %.3f vs %.3f   Mann-Whitney p = %.3g   "
              "Cliff's delta = %+.3f   rank-biserial = %+.3f"
              % (e1, e2, a.mean(), b.mean(), p, cd, rb))
        rep["P2_pairwise"]["%s_vs_%s" % (e1, e2)] = {
            "mean_pos_prob": [float(a.mean()), float(b.mean())],
            "n": [int(len(a)), int(len(b))], "mann_whitney_p": float(p),
            "cliffs_delta": cd, "rank_biserial": rb}

    # ============ P4 测得强度随 d 是否单调 ============
    print("\n===== P4 剂量:**测得的**处理强度随 d 单调吗 =====")
    print("  强度定义 = 折外 P(意图标签 | 文本)。不是文本表面量。")
    rep["P4_measured_dose"] = {}
    for name, y in (("emotion", ye), ("personality", yp)):
        labs2 = sorted(set(y))
        proba = cross_val_predict(LogisticRegression(max_iter=3000), X, y, cv=gkf,
                                  groups=groups, method="predict_proba", n_jobs=-1)
        col = {l: i for i, l in enumerate(labs2)}
        intensity = np.array([proba[i, col[y[i]]] for i in range(len(y))])
        gby = [intensity[dd == d] for d in D_LEVELS]
        means = [float(g.mean()) for g in gby]
        U, z = jt_test(gby)
        mono = means[0] <= means[1] <= means[2]
        # 首末两级的效应量
        cd = cliffs_delta(gby[2], gby[0])
        print("  %-11s d=0.1 %.4f  d=0.2 %.4f  d=0.3 %.4f   JT z = %.2f   单调=%s   "
              "Cliff's delta(0.3 vs 0.1) = %+.3f"
              % (name, means[0], means[1], means[2], z, "是" if mono else "否", cd))
        rep["P4_measured_dose"][name] = {
            "metric": "out-of-fold P(intended label | text)",
            "means_by_d": dict(zip(map(str, D_LEVELS), means)),
            "n_by_d": {str(d): int((dd == d).sum()) for d in D_LEVELS},
            "jt_U": U, "jt_z": z, "monotonic": bool(mono),
            "cliffs_delta_d3_vs_d1": cd}

    # 文本指标只作次要佐证 —— 明确标注其从属地位
    rep["note_textual_secondary"] = (
        "文本表面量(编辑距离/Jaccard/长度)见 manipulation_check.json 的 M1_dose;"
        "Surface statistics are secondary; the main criterion is P4_measured_dose.")

    with open(os.path.join(args.out, "manipulation_check_v2.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print("\n写入 %s/manipulation_check_v2.json" % args.out)


if __name__ == "__main__":
    main()
