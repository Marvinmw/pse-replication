#!/usr/bin/env python3
"""Decompose AUC-E into the contribution of all-failure prompts and the rest."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import find_summaries

D = ["0.1", "0.2", "0.3"]
EPS = 1e-9

# 论文用的模型标识 -> (显示名, 参数量 B, 架构, 血统)
META = {  # 2026-10-27:R1-Distill 系列已排除
    "codellama7b": ("CodeLlama-7B", 6.74, "CodeLlama", "native"),
    "codellama13b": ("CodeLlama-13B", 13.0, "CodeLlama", "native"),
    "codellama_34b": ("CodeLlama-34B", 33.7, "CodeLlama", "native"),
    "llama3_1_8b": ("Llama3.1-8B", 8.03, "Llama", "native"),
    "pythoncode": ("Python-Code-13B", 13.0, "Llama", "native"),
    "qwen2_5_coder_7b": ("Qwen2.5-Coder-7B", 7.62, "Qwen2.5-Coder", "native"),
    "deepseek_coder_6_7b": ("DS-Coder-6.7B", 6.74, "DeepSeek-Coder", "native"),
    "deepseek_coder_33b": ("DS-Coder-33B", 33.3, "DeepSeek-Coder", "native"),
    "deepseek_coder_v2_lite": ("DS-Coder-V2-Lite", 15.7, "DeepSeek-Coder", "native"),
    "granite_3b_chat": ("Granite-3B-Code", 3.48, "Granite-Code", "native"),
    "granite_8b_chat": ("Granite-8B-Code", 8.05, "Granite-Code", "native"),
    "granite_20b_chat": ("Granite-20B-Code", 20.1, "Granite-Code", "native"),
    "granite_34b_chat": ("Granite-34B-Code", 33.7, "Granite-Code", "native"),
    "opencoder_1_5b": ("OpenCoder-1.5B", 1.9, "OpenCoder", "native"),
    "opencoder_8b": ("OpenCoder-8B", 7.77, "OpenCoder", "native"),
    "yi_coder_1_5b": ("Yi-Coder-1.5B", 1.48, "Yi-Coder", "native"),
    "yi_coder_9b": ("Yi-Coder-9B", 8.83, "Yi-Coder", "native"),
    "qwen2_5_coder_0_5b": ("Qwen2.5-Coder-0.5B", 0.49, "Qwen2.5-Coder", "native"),
    "qwen2_5_coder_14b": ("Qwen2.5-Coder-14B", 14.7, "Qwen2.5-Coder", "native"),
    "qwen2_5_coder_32b": ("Qwen2.5-Coder-32B", 32.8, "Qwen2.5-Coder", "native"),
    "codeqwen_fixedtok": ("CodeQwen1.5-7B", 7.25, "Qwen", "native"),
    "starcoder2_15b_chat": ("StarCoder2-15B-Inst", 16.0, "StarCoder2", "native"),
    "devstral_small_2507": ("Devstral-Small", 23.6, "Mistral", "native"),
}


def auc(curve):
    """照抄 one_shot.py:Simpson 跨 [0.1,0.3],除以 d_max = 0.3(故上界 2/3)。"""
    f = [curve[d] for d in D]
    return ((0.1 / 3.0) * (f[0] + 4.0 * f[1] + f[2])) / 0.3


# 暂存集(复现包布局)的目录名比 pseplus 文件名短,键对不上就会被静默跳过。
# 曾因此在包内少算 7 个模型,给出 n=20、rho=-0.838,而论文是 n=27、rho=-0.764。
ALIAS = {
    "granite_3b": "granite_3b_chat",
    "granite_8b": "granite_8b_chat",
    "granite_20b": "granite_20b_chat",
    "granite_34b": "granite_34b_chat",
    "codeqwen1_5_7b": "codeqwen_fixedtok",
    "starcoder2_15b": "starcoder2_15b_chat",
    "devstral_small": "devstral_small_2507",
}


def load_summary(path):
    """Read per-prompt metrics and model-level scores from a summary."""
    d = json.load(open(path, encoding="utf-8"))
    g = d["global_metrics"]
    rows = []
    for r in d.get("per_prompt_summary") or []:
        eso = r.get("esoft_by_distance") or {}
        prd = r.get("pass_rates_by_distance") or {}
        if r.get("softexec_baseline") is None:
            continue
        rows.append({"e": {k: (float(eso[k]) if eso.get(k) is not None else 0.0) for k in D},
                     "p0": prd.get("0.0"), "pd": {k: prd.get(k) for k in D}})
    return rows, g.get("pse_plus_auc_e"), g.get("pse_plus_elasticity_curve"), g.get("pass_at_1")


def analyse(rows):
    def mean_curve(sel):
        return {k: float(np.mean([r["e"][k] for r in sel])) for k in D}

    def num(x):
        return x is not None and not (isinstance(x, float) and np.isnan(x))

    def degen(r):
        if not num(r["p0"]) or float(r["p0"]) > EPS:
            return False
        return all(num(r["pd"][k]) and float(r["pd"][k]) <= EPS for k in D)

    solvable = [r for r in rows if num(r["p0"]) and float(r["p0"]) > EPS]
    nondeg = [r for r in rows if not degen(r)]
    dg = [r for r in rows if degen(r)]

    out = {"n": len(rows), "n_degen": len(dg), "n_solvable": len(solvable),
           "degen_rate": len(dg) / len(rows) if rows else None,
           "auc_all": auc(mean_curve(rows)) if rows else None,
           "curve_all": mean_curve(rows) if rows else None}
    out["auc_nondegen"] = auc(mean_curve(nondeg)) if nondeg else None
    out["auc_solvable"] = auc(mean_curve(solvable)) if solvable else None
    out["curve_solvable"] = mean_curve(solvable) if solvable else None
    if dg:
        out["mean_e_degen"] = float(np.mean([np.mean(list(r["e"].values())) for r in dg]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    ap.add_argument("--summaries", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = args.root

    SUM = find_summaries(R, args.summaries)
    models = {}

    for j in sorted(glob.glob(os.path.join(SUM, "*/*summary.json"))):
        if "backup" in j:
            continue
        k = os.path.basename(os.path.dirname(j))
        k = ALIAS.get(k, k)
        if k not in META or k in models:
            continue
        rows, pub, pubc, p1 = load_summary(j)
        if not rows:
            continue
        a = analyse(rows)
        a.update(published_auc=pub, published_curve=pubc, pass_at_1=p1, source="summary")
        a["selfcheck_delta"] = (a["auc_all"] - pub) if (pub and a["auc_all"]) else None
        models[k] = a

    print("载入 %d 个模型\n" % len(models))
    EXPECTED_MIN = 22  # Python-Code-13B has no per-prompt summary.
    if len(models) < EXPECTED_MIN:
        missing = sorted(set(META) - set(models))
        sys.exit(
            f"Loaded {len(models)} models with per-prompt summaries, expected at least "
            f"{EXPECTED_MIN}. Missing: {', '.join(missing)}. "
            f"Check {SUM} or specify --summaries."
        )
    exact = [k for k, v in models.items() if v["selfcheck_delta"] is not None and abs(v["selfcheck_delta"]) < 1e-6]
    print("自检精确复现(|Δ|<1e-6):%d 个 —— %s\n" % (len(exact), ", ".join(sorted(exact))))

    print("=" * 122)
    print("%-22s %6s %6s %7s | %7s %7s %7s | %7s %6s" % (
        "model", "par-B", "pass@1", "degen%", "AUC-E", "AUC-nd", "AUC-slv", "Δslv", "E(dg)"))
    print("-" * 122)
    order = sorted(models.items(), key=lambda kv: -(kv[1]["auc_all"] or 0))
    for k, v in order:
        nm, par, arch, lin = META[k]
        print("%-22s %6.2f %6.4f %6.1f%% | %7.4f %7.4f %7.4f | %+7.4f %6s" % (
            nm[:22], par, v["pass_at_1"] or float("nan"), 100 * v["degen_rate"],
            v["auc_all"], v["auc_nondegen"] or float("nan"), v["auc_solvable"] or float("nan"),
            (v["auc_solvable"] - v["auc_all"]) if v["auc_solvable"] else float("nan"),
            "%.3f" % v["mean_e_degen"] if v.get("mean_e_degen") else "  --"))
    print("=" * 122)

    keys = [k for k in models if models[k]["auc_solvable"] and models[k]["pass_at_1"] is not None]
    p1 = np.array([models[k]["pass_at_1"] for k in keys])
    a_all = np.array([models[k]["auc_all"] for k in keys])
    a_slv = np.array([models[k]["auc_solvable"] for k in keys])
    dgr = np.array([models[k]["degen_rate"] for k in keys])
    par = np.array([META[k][1] for k in keys])

    rep = {"models": {k: dict(models[k], display=META[k][0], params_b=META[k][1],
                             architecture=META[k][2], lineage=META[k][3]) for k in models},
           "n_exact_selfcheck": len(exact)}

    def rho(x, y, lbl, key=None):
        r, p = spearmanr(x, y)
        print("    %-42s ρ = %+.3f   p = %.4g" % (lbl, r, p))
        if key:
            rep[key] = {"rho": float(r), "p": float(p), "n": len(x)}
        return r, p

    print("\n### 1. 退化质量确实由通过率决定(n=%d)" % len(keys))
    rho(p1, dgr, "pass@1  vs  退化题占比", "pass_vs_degen")
    print("    退化题的平均弹性 = %.4f(应为 1.000)" %
          np.mean([models[k]["mean_e_degen"] for k in keys if models[k].get("mean_e_degen")]))

    print("\n### 2. RQ1 的中心关系,换口径后改变方向")
    rho(p1, a_all, "pass@1  vs  AUC-E(论文口径)", "rq1_all")
    rho(p1, a_slv, "pass@1  vs  AUC-E(仅可解题)", "rq1_solvable")

    print("\n### 3. 论文口径的 AUC-E 有多少是退化质量")
    rho(dgr, a_all, "退化占比  vs  AUC-E(论文口径)", "degen_vs_auc_all")
    rho(dgr, a_slv, "退化占比  vs  AUC-E(仅可解题)", "degen_vs_auc_slv")

    print("\n### 4. 参数量")
    rho(par, a_all, "参数量  vs  AUC-E(论文口径)", "par_vs_all")
    rho(par, a_slv, "参数量  vs  AUC-E(仅可解题)", "par_vs_slv")

    print("\n### 5. 两种口径的排名(前六 / 后三)")
    for lbl, arr in (("论文口径", a_all), ("仅可解题", a_slv)):
        o = np.argsort(-arr)
        top = ", ".join("%s %.3f" % (META[keys[i]][0], arr[i]) for i in o[:6])
        bot = ", ".join("%s %.3f" % (META[keys[i]][0], arr[i]) for i in o[-3:])
        print("    %-9s 前六: %s" % (lbl, top))
        print("    %-9s 后三: %s" % ("", bot))
        rep.setdefault("ranking", {})[lbl] = [[META[keys[i]][0], float(arr[i])] for i in o]

    print("\n### 6. 换口径后弹性系统性下降吗(Wilcoxon 配对)")
    try:
        st, pw = wilcoxon(a_all, a_slv)
        print("    Wilcoxon W = %.1f, p = %.4g;  中位差 %+.4f" % (st, pw, np.median(a_slv - a_all)))
        rep["wilcoxon_all_vs_solvable"] = {"W": float(st), "p": float(pw),
                                           "median_delta": float(np.median(a_slv - a_all))}
    except Exception as e:
        print("    (跳过: %s)" % e)

    print("\n### 7. 蒸馏模型与其他模型的比较")
    subs = [(k, models[k]) for k in keys if META[k][1] < 5.0]
    print("    %-22s %6s %7s %8s %8s %7s" % ("sub-5B 模型", "par", "pass@1", "AUC论文", "AUC可解", "血统"))
    for k, v in sorted(subs, key=lambda kv: -kv[1]["auc_all"]):
        print("    %-22s %6.2f %7.4f %8.4f %8.4f %7s" % (
            META[k][0][:22], META[k][1], v["pass_at_1"], v["auc_all"], v["auc_solvable"], META[k][3]))

    with open(os.path.join(args.out, "metric_confound.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2, default=float)
    print("\n写入 %s/metric_confound.json" % args.out)


if __name__ == "__main__":
    main()
