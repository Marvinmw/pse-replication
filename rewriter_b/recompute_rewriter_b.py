#!/usr/bin/env python3
"""Recompute the second-rewriter comparison for Qwen2.5-Coder-7B (Section 5.1, response to R1#6).

Inputs, one row per completion (derive/README.md describes how the outcomes were obtained):
  rewriter_b/cells/deepseek_chat_qwen25c7b.npz   main variant set (rewriter DeepSeek-Chat)
  rewriter_b/cells/gpt41mini_qwen25c7b.npz       second variant set (rewriter GPT-4.1-mini)
Fields: task, level (0 = original prompt), rec (rewrite record), sample, passed, lp_mean (mean
token log-probability; NaN when absent).

Scoring, as in the comparison reported in the paper: each completion is weighted by the
geometric mean of its token probabilities, exp(lp_mean), normalized over the completions of a
prompt (falling back to the plain pass rate when a weight is missing). For each task and level,
the elasticity is 1 - mean over rewrites of |score of the rewrite - score of the original|, and
AUC-E integrates the three level means. Only tasks with an original-prompt result in both runs
enter.

The other two models in the second-rewriter run (DeepSeek-Coder-6.7B, CodeLlama-7B) are not
included: their original-prompt pass rates differ between the two runs (decoding and
indentation errors in the second run), so their rewriter comparison is not interpretable.

Usage: python rewriter_b/recompute_rewriter_b.py --out reproduced/rewriter_b.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = (1, 2, 3)


def auc(c):
    return ((0.1 / 3.0) * (c[0] + 4.0 * c[1] + c[2])) / 0.3


def score(path):
    z = np.load(path)
    recs = defaultdict(list)
    for t, l, r, y, lp in zip(z["task"].tolist(), z["level"].tolist(), z["rec"].tolist(),
                              z["passed"].tolist(), z["lp_mean"].tolist()):
        recs[t, l, r].append((y, lp))
    out = defaultdict(lambda: {"base": None, "p0": None, "var": defaultdict(list)})
    for (t, l, r), v in sorted(recs.items()):
        y = np.array([a for a, _ in v], dtype=float)
        w = [None if np.isnan(b) else float(np.exp(b)) for _, b in v]
        pr = float(y.mean())
        soft = float(np.dot(y, w) / np.sum(w)) if all(x is not None for x in w) and sum(w) > 0 else pr
        if l == 0:
            out[t]["base"], out[t]["p0"] = soft, pr
        else:
            out[t]["var"][l].append(soft)
    return out


def curve(s, tasks):
    return [float(np.mean([1.0 - np.mean(np.abs(np.array(s[t]["var"][d]) - s[t]["base"]))
                           for t in tasks if s[t]["var"].get(d)])) for d in D]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sa = score(HERE / "cells/deepseek_chat_qwen25c7b.npz")
    sb = score(HERE / "cells/gpt41mini_qwen25c7b.npz")
    common = sorted(t for t in sa if t in sb and sa[t]["base"] is not None and sb[t]["base"] is not None)
    ca, cb = curve(sa, common), curve(sb, common)
    rep = {"model": "Qwen2.5-Coder-7B", "n_common_tasks": len(common),
           "pass_at_1": {"deepseek_chat": float(np.mean([sa[t]["p0"] for t in common])),
                         "gpt41mini": float(np.mean([sb[t]["p0"] for t in common]))},
           "curve": {"deepseek_chat": ca, "gpt41mini": cb},
           "auc_e": {"deepseek_chat": auc(ca), "gpt41mini": auc(cb)},
           "rewrites_per_level": {"deepseek_chat": [int(np.mean([len(sa[t]["var"][d]) for t in common])) for d in D],
                                  "gpt41mini": [int(np.mean([len(sb[t]["var"][d]) for t in common])) for d in D]}}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Qwen2.5-Coder-7B, {len(common)} tasks")
    print(f"  original-prompt Pass@1: DeepSeek-Chat run {rep['pass_at_1']['deepseek_chat']:.3f}, GPT-4.1-mini run {rep['pass_at_1']['gpt41mini']:.3f}")
    print(f"  AUC-E: DeepSeek-Chat rewrites {rep['auc_e']['deepseek_chat']:.4f}, GPT-4.1-mini rewrites {rep['auc_e']['gpt41mini']:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
