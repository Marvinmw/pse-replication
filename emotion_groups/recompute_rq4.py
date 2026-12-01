#!/usr/bin/env python3
"""Recompute the RQ4 results (Section 5.5, Figure 3b) from the completion-level arrays.

Inputs
  uniform_scoring/cells/<model>.npz          per completion: task, level, rewrite position,
                                             test outcome, total log-probability, token count
  data/variants/humaneval_variants.json  emotion label of each rewrite (task, level, position)

Definitions (as in the paper)
  * Groups: positive-active = focused, confident, excited; positive-calm = calm;
    negative-active = stressed, anxious, frustrated; negative-calm = tired;
    neutral = the original prompt (level 0), which carries no emotion label.
  * Confidence of a completion = geometric mean of its token probabilities,
    exp(total log-probability / token count). A completion with a token log-probability of
    -inf has confidence 0; completions without log-probabilities are skipped.
  * Expected calibration error: ten equal-width confidence bins, sum_b (n_b / N) |acc_b - conf_b|.
  * Group comparisons: paired Wilcoxon signed-rank tests over the eight models, unadjusted.

The eight models are the roster models with per-sample log-probabilities and emotion labels.

Usage: python emotion_groups/recompute_rq4.py --out reproduced/rq4.json
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["codellama13b", "codellama7b", "codellama_34b", "deepseek_coder_33b", "deepseek_coder_6_7b",
          "deepseek_coder_v2_lite", "llama3_1_8b", "qwen2_5_coder_7b"]
GROUP = {"focused": "positive_active", "confident": "positive_active", "excited": "positive_active",
         "calm": "positive_calm", "stressed": "negative_active", "anxious": "negative_active",
         "frustrated": "negative_active", "tired": "negative_calm"}
ORDER = ["positive_active", "positive_calm", "negative_active", "negative_calm", "neutral"]


def ece(conf, cor, nbins=10):
    edges = np.linspace(0.0, 1.0, nbins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, nbins - 1)
    return float(sum((idx == b).mean() * abs(cor[idx == b].mean() - conf[idx == b].mean())
                     for b in range(nbins) if (idx == b).any()))


def group_map():
    variants = json.loads((ROOT / "data/variants/humaneval_variants.json").read_text(encoding="utf-8"))
    g = {}
    for task, levels in enumerate(variants.values()):
        g[task, 0, -1] = "neutral"
        for d, rewrites in levels.items():
            for pos, r in enumerate(rewrites):
                g[task, int(round(10 * float(d))), pos] = GROUP[r["emotion"]]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    groups = group_map()
    per_model = {}
    for m in MODELS:
        z = np.load(ROOT / "uniform_scoring/cells" / f"{m}.npz")
        keys = zip(z["task"].tolist(), z["level"].tolist(), z["pos"].tolist())
        q = np.array([ORDER.index(groups[k]) for k in keys])
        lp, nt, cor = z["lp_sum"], z["ntok"], z["passed"].astype(float)
        ok = ~np.isnan(lp) & ~np.isposinf(lp) & (nt > 0)
        conf = np.exp(lp / np.maximum(nt, 1))
        row = {}
        for i, name in enumerate(ORDER):
            s = ok & (q == i)
            row[name] = {"n": int(s.sum()), "accuracy": float(cor[s].mean()),
                         "mean_confidence": float(conf[s].mean()), "ece": ece(conf[s], cor[s])}
        per_model[m] = {"groups": row, "ece_all": ece(conf[ok], cor[ok]), "n_all": int(ok.sum())}

    agg = {g: {f"{k}_mean": float(np.mean([per_model[m]["groups"][g][k] for m in MODELS]))
               for k in ("accuracy", "mean_confidence", "ece")} for g in ORDER}
    pairs = {}
    for a, b in combinations(ORDER, 2):
        x = np.array([per_model[m]["groups"][a]["accuracy"] for m in MODELS])
        y = np.array([per_model[m]["groups"][b]["accuracy"] for m in MODELS])
        pairs[f"{a}__vs__{b}"] = {"mean_accuracy_difference": float((x - y).mean()),
                                  "wilcoxon_p": float(wilcoxon(x, y).pvalue)}
    acc = [per_model[m]["groups"][g]["accuracy"] for m in MODELS for g in ORDER]
    err = [per_model[m]["groups"][g]["ece"] for m in MODELS for g in ORDER]
    rep = {"models": MODELS, "per_model": per_model, "aggregate": agg, "pairwise_accuracy": pairs,
           "accuracy_vs_ece_pearson_r": float(pearsonr(acc, err).statistic)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")

    for g in ORDER:
        a = agg[g]
        print(f"{g:16s} correctness {a['accuracy_mean']:.3f}  confidence {a['mean_confidence_mean']:.3f}  ECE {a['ece_mean']:.3f}")
    nc = "negative_calm"
    others = [g for g in ORDER if g != nc]
    ps = [pairs.get(f"{nc}__vs__{g}", pairs.get(f"{g}__vs__{nc}"))["wilcoxon_p"] for g in others]
    print(f"tired vs each other condition: largest Wilcoxon p = {max(ps):.4f}")
    for g in ("positive_active", "negative_active", "positive_calm"):
        print(f"{g} vs original: Wilcoxon p = {pairs[f'{g}__vs__neutral']['wilcoxon_p']:.4f}")
    e = {m: per_model[m]["ece_all"] for m in MODELS}
    print(f"model-level ECE {min(e.values()):.3f} ({min(e, key=e.get)}) to {max(e.values()):.3f} ({max(e, key=e.get)})")
    print(f"correctness vs ECE across model-condition pairs: Pearson r = {rep['accuracy_vs_ece_pearson_r']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
