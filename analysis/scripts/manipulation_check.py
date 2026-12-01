#!/usr/bin/env python3
"""Manipulation check on the HumanEval rewrites (docstring text only).

* Surface statistics of the realized rewrites by level (normalized edit distance, word-set
  Jaccard distance, length change), with Jonckheere-Terpstra trend tests.
* Emotion and personality recovery: TF-IDF (word 1-2 grams) logistic regression, five folds
  grouped by original prompt, out-of-fold accuracy against chance.
* Valence direction: a binary classifier trained on the extreme valence groups; the mean
  out-of-fold probability of "positive" for each of the eight emotions is compared with the
  circumplex coordinates (Spearman).

Usage:
    python analysis/scripts/manipulation_check.py --out reproduced/manipulation
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# 情感的 valence / arousal 坐标。
#
# 论文把八个状态建立在 Russell 的 circumplex 传统上,但正文没有给出数值坐标。
# 这里显式写出所用坐标并说明依据,避免「暗含一套坐标然后当成客观事实」。
#
# 依据:Russell (1980) circumplex 的象限归属 + 各状态在编程语境下的常规解读。
# valence: -1(负)到 +1(正);arousal: -1(低唤醒)到 +1(高唤醒)。
# 这些是**序数**用途 —— 检验只用到组间次序,不用到绝对数值。
# ---------------------------------------------------------------------------
CIRCUMPLEX = {
    "excited":    (+0.8, +0.9),   # 正效价 高唤醒
    "confident":  (+0.7, +0.4),   # 正效价 中唤醒
    "focused":    (+0.3, +0.5),   # 略正   中高唤醒
    "calm":       (+0.5, -0.6),   # 正效价 低唤醒
    "tired":      (-0.3, -0.8),   # 负效价 低唤醒
    "anxious":    (-0.6, +0.7),   # 负效价 高唤醒
    "stressed":   (-0.7, +0.8),   # 负效价 高唤醒
    "frustrated": (-0.8, +0.6),   # 负效价 高唤醒
}


def docstring_of(code: str) -> str:
    """取出 docstring。签名行按设计逐字不变,测它等于测噪声。"""
    m = re.search(r'("""|\'\'\')(.*?)\1', code, re.S)
    if m:
        return m.group(2)
    # 没有 docstring 的情况:退回到签名行之后的全部内容
    lines = code.split("\n")
    for i, l in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(", l):
            return "\n".join(lines[i + 1:])
    return code


def norm_edit_distance(a: str, b: str) -> float:
    """归一化 Levenshtein 距离。用 O(min(n,m)) 空间的滚动数组。"""
    if a == b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), 1)


def token_jaccard_dist(a: str, b: str) -> float:
    ta = set(re.findall(r"[A-Za-z_]+", a.lower()))
    tb = set(re.findall(r"[A-Za-z_]+", b.lower()))
    if not ta and not tb:
        return 0.0
    return 1.0 - len(ta & tb) / max(len(ta | tb), 1)


def jonckheere_terpstra(groups):
    """有序备择假设下的 JT 检验。返回 (J, z, 双尾 p)。

    Kruskal-Wallis 检验的是「各组有差异」,对「随 d 递增」这个有序备择没有功效。
    d 本身是有序的,所以检验也必须是有序的。
    """
    from scipy.stats import norm as _norm
    k = len(groups)
    J = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            gi, gj = np.asarray(groups[i]), np.asarray(groups[j])
            # gi 中每个值与 gj 比较:小于计 1,相等计 0.5
            J += float((gj[None, :] > gi[:, None]).sum()
                       + 0.5 * (gj[None, :] == gi[:, None]).sum())
    ns = [len(g) for g in groups]
    N = sum(ns)
    mu = (N ** 2 - sum(n ** 2 for n in ns)) / 4.0
    var = (N ** 2 * (2 * N + 3) - sum(n ** 2 * (2 * n + 3) for n in ns)) / 72.0
    z = (J - mu) / np.sqrt(var) if var > 0 else 0.0
    return J, z, 2 * (1 - _norm.cdf(abs(z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="data/variants/humaneval_variants.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20260927)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = json.load(open(args.variants, encoding="utf-8"))
    print("prompt 数: %d" % len(data))

    # 收集:原始 docstring、各变体 docstring、标签
    recs = []
    for orig, by_d in data.items():
        od = docstring_of(orig)
        for dk, vs in by_d.items():
            d = float(dk)
            for v in vs:
                recs.append({
                    "prompt": orig,      # 分组键:同一题的变体不得跨折泄漏
                    "d": d,
                    "emotion": v.get("emotion"),
                    "personality": v.get("personality"),
                    "doc": docstring_of(v["code"]),
                    "orig_doc": od,
                })
    print("变体总数: %d" % len(recs))

    report = {"n_prompts": len(data), "n_variants": len(recs)}

    # ---------------- M1 剂量 ----------------
    print("\n===== M1 剂量:实现出的改写强度是否随 d 递增 =====")
    print("(只测 docstring —— 签名行按接口不变性逐字保留)")
    by_d = {0.1: [], 0.2: [], 0.3: []}
    for r in recs:
        by_d[r["d"]].append(r)

    m1 = {}
    for metric_name, fn in (("归一化编辑距离", norm_edit_distance),
                            ("词集 Jaccard 距离", token_jaccard_dist),
                            ("长度比绝对偏离", lambda a, b: abs(len(b) / max(len(a), 1) - 1.0))):
        groups, means = [], []
        for d in (0.1, 0.2, 0.3):
            # 每个 d 抽同样数量,避免组大小差异影响可读性(JT 本身允许不等大小)
            sub = by_d[d]
            idx = rng.choice(len(sub), size=min(1500, len(sub)), replace=False)
            vals = [fn(sub[i]["orig_doc"], sub[i]["doc"]) for i in idx]
            groups.append(vals)
            means.append(float(np.mean(vals)))
        J, z, p = jonckheere_terpstra(groups)
        mono = means[0] <= means[1] <= means[2]
        m1[metric_name] = {"means": means, "JT_z": float(z), "JT_p": float(p),
                           "monotonic": bool(mono), "n_per_group": len(groups[0])}
        print("  %-16s d=0.1 %.4f  d=0.2 %.4f  d=0.3 %.4f   JT z=%.2f p=%.3g  单调=%s"
              % (metric_name, means[0], means[1], means[2], z, p, "是" if mono else "否"))
    report["M1_dose"] = m1

    # ---------------- M2 情感是否落地 ----------------
    print("\n===== M2 情感是否落地 =====")
    # 用一个在 docstring 文本上训练的分类器来判断「情感标签是否改变了文本」,
    # 再用 circumplex 坐标检验方向。两步分开:可分性 vs 方向性。
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, cross_val_predict, GroupKFold
    from sklearn.dummy import DummyClassifier

    docs = [r["doc"] for r in recs]
    y_emo = [r["emotion"] for r in recs]
    y_per = [r["personality"] for r in recs]
    grp_all = [r["prompt"] for r in recs]

    # 抽样以控制运行时间;抽样是随机的,覆盖全部 prompt 与全部 d
    n_sub = min(6000, len(docs))
    sub_idx = rng.choice(len(docs), size=n_sub, replace=False)
    Xs = [docs[i] for i in sub_idx]
    ye = [y_emo[i] for i in sub_idx]
    yp = [y_per[i] for i in sub_idx]
    # 分组:同一道题的全部变体共享一个 docstring 骨架,若跨折出现,
    # 分类器学到的是「这是哪道题」而不是「这是哪种情绪」。
    gs = [grp_all[i] for i in sub_idx]
    gids = {g: i for i, g in enumerate(sorted(set(gs)))}
    groups = np.array([gids[g] for g in gs])
    n_splits = min(5, len(gids))
    gkf = GroupKFold(n_splits=n_splits)
    print("  交叉验证按题分组:%d 道题,%d 折" % (len(gids), n_splits))

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    Xv = vec.fit_transform(Xs)

    def cv_acc(X, y, label, chance):
        clf = LogisticRegression(max_iter=2000, n_jobs=-1)
        acc = cross_val_score(clf, X, y, cv=gkf, groups=groups, scoring="accuracy", n_jobs=-1)
        dum = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y,
                              cv=gkf, groups=groups, scoring="accuracy")
        print("  %-8s 按题分组 %d 折准确率 %.3f ± %.3f   (随机基线 %.3f,多数类 %.3f)"
              % (label, n_splits, acc.mean(), acc.std(), chance, dum.mean()))
        return {"cv_accuracy_mean": float(acc.mean()), "cv_accuracy_std": float(acc.std()),
                "chance": chance, "majority_class": float(dum.mean()), "n": int(X.shape[0])}

    m2 = {"separability": cv_acc(Xv, ye, "情感", 1.0 / 8)}

    # 方向性:把 circumplex 坐标当作每个标签的期望值,检验组间次序
    from scipy.stats import spearmanr
    # 对每个情感,用「该情感组 vs 其余」的 tf-idf 判别方向不够直观;
    # 改为直接检验:按预期 valence 排序的情感,其文本能否被一个
    # 只在 valence 极端组上训练的分类器按序打分。
    pos = [e for e, (v, a) in CIRCUMPLEX.items() if v >= 0.3]
    neg = [e for e, (v, a) in CIRCUMPLEX.items() if v <= -0.3]
    mask = np.array([e in pos or e in neg for e in ye])
    y_bin = np.array([1 if e in pos else 0 for e in ye])[mask]
    Xb = Xv[mask]
    gb = groups[mask]
    nb = min(5, len(set(gb)))
    gkfb = GroupKFold(n_splits=nb)
    clf = LogisticRegression(max_iter=2000)
    acc = cross_val_score(clf, Xb, y_bin, cv=gkfb, groups=gb, scoring="accuracy", n_jobs=-1)
    print("  效价二分(正 %s vs 负 %s)准确率 %.3f ± %.3f  (随机 0.5)"
          % (len(pos), len(neg), acc.mean(), acc.std()))
    m2["valence_binary"] = {"cv_accuracy_mean": float(acc.mean()),
                            "cv_accuracy_std": float(acc.std()),
                            "positive_labels": pos, "negative_labels": neg,
                            "chance": 0.5, "n": int(Xb.shape[0])}

    # 每个情感组的「被判为正效价」的比例,再与 circumplex valence 求相关。
    # 关键:必须用**折外**概率。此前是 clf.fit(Xb, y_bin) 之后在同一批数据上
    # predict_proba —— 极端组的样本在训练集里,那是样本内统计,不能用来验证
    # 「情绪确实落到了文本上」。这里改为按题分组的 cross_val_predict,
    # 每个样本的概率都来自没见过它、也没见过它同题变体的模型。
    oof = np.full(len(ye), np.nan)
    oof[mask] = cross_val_predict(clf, Xb, y_bin, cv=gkfb, groups=gb,
                                  method="predict_proba", n_jobs=-1)[:, 1]
    # 中性(非极端)情感不在二分训练集里,对它们用在全部极端样本上训练的模型打分
    # 仍是折外的(它们从未作为标签参与训练),单独拟合一次即可。
    clf.fit(Xb, y_bin)
    rates, expected = [], []
    for e in sorted(CIRCUMPLEX):
        ids = [i for i, x in enumerate(ye) if x == e]
        if not ids:
            continue
        vals = oof[ids]
        pr = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) \
            else float(clf.predict_proba(Xv[ids])[:, 1].mean())
        rates.append(float(pr))
        expected.append(CIRCUMPLEX[e][0])
        print("    %-11s 判为正效价的平均概率 %.3f   (预期 valence %+.1f)"
              % (e, pr, CIRCUMPLEX[e][0]))
    rho, pval = spearmanr(expected, rates)
    print("  预期 valence 与实测正效价概率的 Spearman rho = %.3f (p = %.3g)" % (rho, pval))
    m2["valence_direction"] = {"spearman_rho": float(rho), "p": float(pval),
                               "expected": expected, "observed": rates,
                               "out_of_fold": True,
                               "grouping": "by base prompt (GroupKFold)",
                               "note": ("概率为按题分组的折外预测;此前版本在训练集上取 "
                                        "predict_proba,属样本内统计。"),
                               "circumplex": {k: list(v) for k, v in CIRCUMPLEX.items()}}
    report["M2_emotion"] = m2

    # ---------------- M3 人格是否落地 ----------------
    print("\n===== M3 人格是否落地 =====")
    report["M3_personality"] = {"separability": cv_acc(Xv, yp, "人格", 1.0 / 6)}

    with open(os.path.join(args.out, "manipulation_check.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("\n写入 %s/manipulation_check.json" % args.out)


if __name__ == "__main__":
    main()
