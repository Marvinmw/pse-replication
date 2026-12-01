#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the five figure panels from the packaged results and summaries."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from canonical_families import FAMILY, MODELS, NAME, PARAMS, PSEPLUS_TO_KEY, corrected  # noqa: E402

RV = os.path.dirname(HERE)
ROOT = os.path.dirname(RV)
R = os.path.join(RV, "results")
FIG = os.environ.get("PSE_FIG_DIR") or os.path.join(ROOT, "figures")
D = ("0.1", "0.2", "0.3")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
FAMS = sorted(set(FAMILY.values()))
MARK = dict(zip(FAMS, ["o", "s", "^", "D", "v", "P", "X", "*"]))
COL = dict(zip(FAMS, plt.cm.tab10(np.arange(len(FAMS)))))


def J(p):
    return json.load(open(os.path.join(R, p), encoding="utf-8"))


def save(fig, sub, name):
    os.makedirs(os.path.join(FIG, sub), exist_ok=True)
    p = os.path.join(FIG, sub, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("写入", os.path.relpath(p, ROOT))


def fig_rq1():
    rq = {m["key"]: m for m in J("rq1_consistent/rq1_consistent.json")["models"]}
    comp = J("metric_confound/comparability.json")["bands"]["disp<=0.032@res0.015"]["excluded_models"]
    comp = {PSEPLUS_TO_KEY.get(k, k) for k in comp}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for k, m in rq.items():
        f = FAMILY[k]
        hollow = k in comp
        ax.scatter(m["pass_at_1"], m["auc_e"], marker=MARK[f], s=26,
                   facecolors="none" if hollow else COL[f], edgecolors=COL[f], linewidths=0.9, zorder=3)
    for f in FAMS:
        ax.scatter([], [], marker=MARK[f], color=COL[f], s=22, label=f)
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="k", s=22, label="outside comparability")
    ax.set_xlabel("Pass@1 (unperturbed prompts)")
    ax.set_ylabel("AUC-E (max 2/3)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(ncol=2, frameon=False, loc="lower left", handletextpad=0.2, columnspacing=0.6)
    save(fig, "rq1", "rq1_pass_vs_auce_23.pdf")


def curves():
    rec = J("softexec_value/pythoncode_recompute.json")
    out = {}
    for k in MODELS:
        if k == "pythoncode":
            out[k] = [rec["pse_sum_abs_first"]["curve"][d] for d in D]
            continue
        f = glob.glob(os.path.join(ROOT, "evaluation_summaries", k, "*summary.json"))[0]
        g = corrected(k, json.load(open(f))["global_metrics"])
        c = g.get("pse_plus_elasticity_curve")
        out[k] = [c[d] for d in D]
    return out


def heat(ax, keys, mat, cmap, vmin, vmax, fmt, title):
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([NAME[k] for k in keys], fontsize=6.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["$d$=0.1", "$d$=0.2", "$d$=0.3"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            s = fmt % v
            if s in ("-0.00", "+0.00"):
                s = "0.00"
            ax.text(j, i, s, ha="center", va="center", fontsize=5.6,
                    color="white" if (v - vmin) / (vmax - vmin) < 0.35 else "black")
    ax.set_title(title)
    return im


def fig_rq2():
    cur = curves()
    keys = sorted(MODELS, key=lambda k: (FAMILY[k], PARAMS[k]))
    mat = np.array([cur[k] for k in keys])
    fig, ax = plt.subplots(figsize=(2.9, 4.4))
    heat(ax, keys, mat, "viridis", 0.3, 0.95, "%.2f", r"Elasticity $\mathcal{E}(d)$")
    save(fig, "rq2", "rq2_elasticity_heatmap_23.pdf")
    pd = J("pass_drop/pass_drop.json")["models"]
    mat = np.array([[pd[k]["drop"][d] for d in D] for k in keys])
    fig, ax = plt.subplots(figsize=(2.9, 4.4))
    heat(ax, keys, mat, "RdBu", -0.65, 0.65, "%+.2f", r"Pass@1 change from the original")
    save(fig, "rq2", "rq2_pass_change_heatmap_23.pdf")


def fig_rq3():
    rows = J("softexec_value/softexec_value.json")["rows"]
    fig, ax = plt.subplots(figsize=(2.9, 2.5))
    for r in rows:
        k = r.get("key") or r.get("model")
        k = PSEPLUS_TO_KEY.get(k, k)
        f = FAMILY.get(k)
        if f is None:
            continue
        ax.scatter(r["auc_pse"], r["auc_light"], marker=MARK[f], color=COL[f], s=22, zorder=3)
    lo, hi = 0.22, 0.62
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.7, zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"AUC-E, \textsc{PSE}".replace(r"\textsc{PSE}", "PSE"))
    ax.set_ylabel("AUC-E, PSELight")
    ax.grid(alpha=0.25, lw=0.5)
    for f in FAMS:
        ax.scatter([], [], marker=MARK[f], color=COL[f], s=18, label=f)
    ax.legend(ncol=2, frameon=False, loc="upper left", handletextpad=0.2, columnspacing=0.6)
    save(fig, "rq3", "rq3_pse_vs_pselight_23.pdf")


def fig_rq4():
    q = J("rq4_quadrants/rq4_quadrants.json")
    order = ["neutral", "positive_active", "positive_calm", "negative_active", "negative_calm"]
    lab = ["neutral\n(original)", "positive\nactive", "positive\ncalm", "negative\nactive", "negative\ncalm"]
    pm = q["per_model"]
    acc = np.array([[pm[k]["quadrants"][o]["accuracy"] for o in order] for k in sorted(pm)])
    conf = np.array([[pm[k]["quadrants"][o]["mean_confidence"] for o in order] for k in sorted(pm)])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.bar(x - 0.19, acc.mean(0), 0.36, color="#4C72B0", label="correctness (mean)")
    ax.bar(x + 0.19, conf.mean(0), 0.36, color="#DD8452", label="confidence (mean)")
    for i in range(len(order)):
        ax.scatter(np.full(acc.shape[0], x[i] - 0.19), acc[:, i], s=5, color="k", alpha=0.45, zorder=3, lw=0)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.6)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("rate")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    save(fig, "rq4", "rq4_quadrants_8.pdf")


if __name__ == "__main__":
    fig_rq1(); fig_rq2(); fig_rq3(); fig_rq4()
