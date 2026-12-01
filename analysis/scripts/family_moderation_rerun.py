#!/usr/bin/env python3
"""Test the association between architecture family and AUC-E at the model level."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import kruskal

# 逐模型:AUC-E、架构名、血统。2026-11-28 起 AUC-E 直接读 rq1_consistent.json
# (经 canonical_families.corrected 更正过的发布值),不再手抄 —— 手抄清单里的
# Python-Code-13B 用的是无法复现的 0.6063(见 pythoncode_recompute.py)。
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from canonical_families import FAMILY, LINEAGE, NAME  # noqa: E402
_RQ1 = os.path.join(os.path.dirname(_HERE), "results", "rq1_consistent", "rq1_consistent.json")
MODELS = [(NAME[m["key"]], m["auc_e"], FAMILY[m["key"]], LINEAGE[m["key"]])
          for m in json.load(open(_RQ1, encoding="utf-8"))["models"]]

def eps_squared(H, n, k):
    """Kruskal-Wallis 的效应量 epsilon^2。H 显著但效应小也要看得见。"""
    return (H - k + 1) / (n - k) if n > k else float("nan")


MODELS = [m for m in MODELS if m[3] != "distilled"]  # 2026-10-27:R1-Distill 系列排除


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rep = {
        "n_models": len(MODELS),
        "unit_note": "One observation per model. Families with one model are excluded from the test.",
    }
    print(rep["unit_note"])
    byarch = {}
    for nm, a, arch, lin in MODELS:
        byarch.setdefault(arch, []).append(a)
    groups = [v for v in byarch.values() if len(v) >= 2]
    names = [k for k, v in byarch.items() if len(v) >= 2]
    H, p = kruskal(*groups)
    e2 = eps_squared(H, sum(len(g) for g in groups), len(groups))
    print("\nArchitecture family comparison")
    for k in names:
        print("  %-11s n=%d  mean AUC-E %.4f" % (k, len(byarch[k]), np.mean(byarch[k])))
    print("  Kruskal-Wallis H = %.3f, p = %.4f, epsilon^2 = %.3f" % (H, p, e2))
    rep["A_by_architecture"] = {"groups": names, "H": float(H), "p": float(p),
                                "epsilon_squared": float(e2),
                                "n_per_group": {k: len(byarch[k]) for k in names}}

    with open(os.path.join(args.out, "family_moderation.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print("\n写入 %s/family_moderation.json" % args.out)


if __name__ == "__main__":
    main()
