#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Arousal direction check, using the valence method of manipulation_check.py on the arousal axis.

A binary classifier is trained on the emotions at the arousal extremes (|coordinate| >= 0.3),
with out-of-fold predictions grouped by original prompt. The mean probability of "high arousal"
for each of the eight emotions is compared with the circumplex coordinates (Spearman), and
cross-arousal pairs are compared with Mann-Whitney tests and Cliff's delta. The arousal split is
six high against two low emotions (calm, tired), so a class-balanced refit is also reported.

Usage:
    python analysis/scripts/arousal_check.py --root . --out reproduced/manipulation
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

CIRCUMPLEX = {           # 与 manipulation_check{,_v2}.py 逐字一致
    "excited":    (+0.8, +0.9),
    "confident":  (+0.7, +0.4),
    "focused":    (+0.3, +0.5),
    "calm":       (+0.5, -0.6),
    "tired":      (-0.3, -0.8),
    "anxious":    (-0.6, +0.7),
    "stressed":   (-0.7, +0.8),
    "frustrated": (-0.8, +0.6),
}
EXTREME = 0.3            # 与效价那条同一阈值
PAIRS = (("excited", "tired"), ("stressed", "calm"), ("anxious", "calm"))


def docstring_of(code):
    m = re.search(r'("""|\'\'\')(.*?)\1', code, re.S)
    if m:
        return m.group(2)
    lines = code.split("\n")
    for i, l in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(", l):
            return "\n".join(lines[i + 1:])
    return code


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--variants", default="data/variants/humaneval_variants.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsample", type=int, default=9000)
    ap.add_argument("--seed", type=int, default=20260928)   # 与效价那条同一种子
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    data = json.load(open(os.path.join(a.root, a.variants), encoding="utf-8"))
    recs = []
    for orig, by_d in data.items():
        for dk, vs in by_d.items():
            for v in vs:
                recs.append({"prompt": orig, "doc": docstring_of(v["code"]),
                             "emotion": v.get("emotion")})
    idx = rng.choice(len(recs), size=min(a.subsample, len(recs)), replace=False)
    sub = [recs[i] for i in idx]
    docs = [r["doc"] for r in sub]
    ye = np.array([r["emotion"] for r in sub])
    gs = [r["prompt"] for r in sub]
    gid = {g: i for i, g in enumerate(sorted(set(gs)))}
    groups = np.array([gid[g] for g in gs])
    nsp = min(5, len(gid))
    print("变体 %d 条;子样本 %d 条,按题分组 %d 组 %d 折" % (len(recs), len(sub), len(gid), nsp))

    X = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                        sublinear_tf=True).fit_transform(docs)

    hi = [e for e, (v, ar) in CIRCUMPLEX.items() if ar >= EXTREME]
    lo = [e for e, (v, ar) in CIRCUMPLEX.items() if ar <= -EXTREME]
    print("\n高唤醒(>= +%.1f)%d 类: %s" % (EXTREME, len(hi), ", ".join(sorted(hi))))
    print("低唤醒(<= -%.1f)%d 类: %s" % (EXTREME, len(lo), ", ".join(sorted(lo))))
    mask = np.array([e in hi or e in lo for e in ye])
    ybin = np.array([1 if e in hi else 0 for e in ye])[mask]
    cnt = Counter(ybin)
    print("训练集 %d 条,高/低 = %d / %d(不平衡,low 只含 calm 与 tired)"
          % (mask.sum(), cnt[1], cnt[0]))

    gkfb = GroupKFold(n_splits=min(5, len(set(groups[mask]))))
    oof = np.full(len(ye), np.nan)
    oof[mask] = cross_val_predict(LogisticRegression(max_iter=3000), X[mask], ybin,
                                  cv=gkfb, groups=groups[mask],
                                  method="predict_proba", n_jobs=-1)[:, 1]

    # 对全部八类打分:不在极端组的也用同一折外模型评(与效价那条一致)
    gkf_all = GroupKFold(n_splits=nsp)
    oof_all = cross_val_predict(LogisticRegression(max_iter=3000), X,
                                np.array([1 if e in hi else 0 for e in ye]),
                                cv=gkf_all, groups=groups,
                                method="predict_proba", n_jobs=-1)[:, 1]

    labels = sorted(CIRCUMPLEX, key=lambda e: CIRCUMPLEX[e][1])
    expected, observed, per_label = [], [], {}
    print("\n逐类:折外「判为高唤醒」平均概率(按预期唤醒度升序)")
    for e in labels:
        sel = ye == e
        pr = float(np.nanmean(oof_all[sel]))
        expected.append(CIRCUMPLEX[e][1]); observed.append(pr)
        per_label[e] = {"expected_arousal": CIRCUMPLEX[e][1],
                        "mean_high_arousal_prob": pr, "n": int(sel.sum()),
                        "in_training_extremes": bool(e in hi or e in lo)}
        print("  %-11s 预期 %+.1f   实测 %.3f   n = %d%s"
              % (e, CIRCUMPLEX[e][1], pr, sel.sum(),
                 "" if (e in hi or e in lo) else "   (非极端组)"))

    rho, p = spearmanr(expected, observed)
    print("\n预期唤醒度 vs 实测高唤醒概率:Spearman rho = %.3f (p = %.3g, n = 8 类)" % (rho, p))

    rep = {
        "axis": "arousal",
        "method": ("与 valence_direction 同法:按 circumplex 坐标取极端组训二分类,"
                   "GroupKFold 按原始题目分组,逐类取折外平均概率,再与坐标做 Spearman。"),
        "extreme_threshold": EXTREME,
        "high_arousal_labels": sorted(hi), "low_arousal_labels": sorted(lo),
        "class_balance_note": ("唤醒轴是 6 对 2,效价轴是 4 对 4;低唤醒组只有 calm 与 tired,"
                               "训练集类别不平衡,这是两条检验的口径差异。"),
        "n_variants_total": len(recs), "n_subsample": len(sub),
        "n_groups": len(gid), "n_splits": nsp,
        "grouping": "GroupKFold by base prompt", "scores": "out-of-fold",
        "seed": a.seed,
        "arousal_direction": {"spearman_rho": float(rho), "p": float(p), "n_labels": 8,
                              "expected": expected, "observed": observed},
        "per_label": per_label,
        "pairwise": {},
        "reference_valence": {"spearman_rho": 0.762,
                              "source": "results/manipulation/manipulation_check.json"
                                        " -> M2_emotion.valence_direction"},
    }

    print("\n成对(跨唤醒):Mann-Whitney + Cliff's delta,用极端组内的折外概率")
    for e1, e2 in PAIRS:
        x = oof[(ye == e1) & ~np.isnan(oof)]
        y = oof[(ye == e2) & ~np.isnan(oof)]
        U, pp = mannwhitneyu(x, y, alternative="two-sided")
        cd = cliffs_delta(x, y)
        print("  %-11s vs %-11s  高唤醒概率均值 %.3f vs %.3f   p = %.3g   Cliff's delta = %+.3f"
              % (e1, e2, x.mean(), y.mean(), pp, cd))
        rep["pairwise"]["%s_vs_%s" % (e1, e2)] = {
            "mean_high_arousal_prob": [float(x.mean()), float(y.mean())],
            "n": [int(len(x)), int(len(y))],
            "expected_arousal": [CIRCUMPLEX[e1][1], CIRCUMPLEX[e2][1]],
            "mann_whitney_p": float(pp), "cliffs_delta": cd}

    # ── 稳健性:类别平衡后重做 ──────────────────────────────────────────
    # 6 对 2 的不平衡让模型对几乎所有类都给出 > 0.5 的高唤醒概率(基线率 76%),
    # 概率被压缩在窄区间里,八点的秩相关因此偏弱。用 class_weight="balanced"
    # 重做一遍,区分「处理没落地」与「方法移植到不平衡轴上的产物」。
    print("\n── 稳健性:class_weight='balanced' 重做 ──")
    oof_b = cross_val_predict(
        LogisticRegression(max_iter=3000, class_weight="balanced"), X,
        np.array([1 if e in hi else 0 for e in ye]),
        cv=gkf_all, groups=groups, method="predict_proba", n_jobs=-1)[:, 1]
    exp_b, obs_b = [], []
    for e in labels:
        pr = float(np.nanmean(oof_b[ye == e]))
        exp_b.append(CIRCUMPLEX[e][1]); obs_b.append(pr)
        print("  %-11s 预期 %+.1f   实测 %.3f" % (e, CIRCUMPLEX[e][1], pr))
    rho_b, p_b = spearmanr(exp_b, obs_b)
    print("  平衡后 Spearman rho = %.3f (p = %.3g)" % (rho_b, p_b))
    rep["balanced_robustness"] = {
        "why": ("唤醒轴 6 对 2,未平衡时所有类的概率都 > 0.5(基线率 %.2f),"
                "概率区间被压缩。" % (np.mean([1 if e in hi else 0 for e in ye]))),
        "class_weight": "balanced",
        "spearman_rho": float(rho_b), "p": float(p_b),
        "expected": exp_b, "observed": obs_b,
        "per_label": {e: obs_b[i] for i, e in enumerate(labels)},
    }

    out = os.path.join(a.out, "arousal_check.json")
    json.dump(rep, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n写入 %s" % out)


if __name__ == "__main__":
    main()
