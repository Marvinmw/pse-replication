#!/usr/bin/env python3
"""Compare the outputs of ./reproduce.sh with the values reported in the paper and response letter.

Every row states where its value comes from:

  data      recomputed in this run from the completion-level arrays (uniform_scoring/cells/),
            the audit labels and annotations, or the HumanEval variant pool
  summary   recomputed in this run from the per-model evaluation summaries
            (evaluation_summaries/), as used for Table 3 and the figures
  saved     read from a saved result file under analysis/results/;
            the inputs needed to recompute it are not in this repository

Rows of type "data" and "summary" read only files written under reproduced/ by this run (or,
for the summary correlations, the evaluation summaries directly). A row fails when the
reproduced value, rounded as in the paper, differs from the paper. Saved rows are listed for
completeness and cannot fail.

Usage: python compare_with_paper.py [reproduced]
"""
from __future__ import annotations

import ast
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent
RES = ROOT / "analysis/results"
sys.path.insert(0, str(ROOT / "analysis/scripts"))
from canonical_families import corrected  # noqa: E402

rows = []


def add(item, where, paper, value, source, fmt="{:.3f}", ok=None):
    shown = value if isinstance(value, str) else fmt.format(value)
    if source == "saved":
        status = "saved"
    else:
        status = "ok" if (ok if ok is not None else shown == paper) else "MISMATCH"
    rows.append((item, where, paper, shown, source, status))


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(rep):
    rep = Path(rep)
    u = load(rep / "uniform.json")
    A, F = u["all"], u["old_spec_no"]
    ks = sorted(A["models"])

    # ---- uniform scoring, completion-level arrays ----
    c = A["cross_pse_sum_paired"]
    add("Accuracy vs AUC-E, uniform scoring: Spearman rho", "5.2, R1#2", "-0.037", c["pass_vs_auce"]["rho"], "data")
    add("  permutation p", "5.2, R1#2", "0.87", c["pass_vs_auce"]["p_perm"], "data", "{:.2f}")
    ci = c["pass_vs_auce"]["ci95"]
    add("  bootstrap 95% CI", "5.2, R2#5", "[-0.45, +0.49]", f"[{ci[0]:.2f}, {ci[1]:+.2f}]", "data")
    sens_f = sum(bool(F["models"][k]["sensitive"]) for k in ks)
    add("Filtered pass-rate test: models below all three nulls", "5.1, R1#1", "23/23", f"{sens_f}/{len(ks)}", "data")
    add("  tasks with rewrites at every level after filtering", "5.1", "163", str(sorted({F['models'][k]['n_tasks_paired'] for k in ks})[0]), "data",
        ok=sorted({F['models'][k]['n_tasks_paired'] for k in ks}) == [163])
    add("  rewrites retained", "(README)", "11402", str(F["models"][ks[0]]["n_variants_kept"]), "data",
        ok={F['models'][k]['n_variants_kept'] for k in ks} == {11402})
    add("  smallest margin below the null mean (filtered)", "(README)", "0.056", min(F["models"][k]["margin"] for k in ks), "data")
    t = F["rank_vs_all_pse_sum_paired"]
    add("Ranking before vs after filtering, Kendall tau", "5.1, editors, R1#1", "0.905", t["kendall_tau"], "data")
    add("  largest change in AUC-E from filtering", "5.1", "0.014", t["max_abs_shift"], "data")
    sens_a = sum(bool(A["models"][k]["sensitive"]) for k in ks)
    add("Unfiltered pass-rate test: models below all three nulls", "5.2, R1#2", "23/23", f"{sens_a}/{len(ks)}", "data")
    add("  smallest margin below the null mean (unfiltered)", "5.2", "0.056", min(A["models"][k]["margin"] for k in ks), "data")
    add("  pass-rate margin vs Pass@1, Spearman rho", "5.2", "+0.025", c["pass_vs_margin"]["rho"], "data", "{:+.3f}")
    add("Parameter count vs AUC-E (sequence weights), rho", "5.3, R2#1", "-0.107", c["params_vs_auce"]["rho"], "data")
    add("  permutation p", "5.3", "0.62", c["params_vs_auce"]["p_perm"], "data", "{:.2f}")
    fk = c["family_kw"]
    add("Family test (sequence weights), Kruskal-Wallis H", "5.3, R2#2", "5.56", fk["H"], "data", "{:.2f}")
    add("  p, models", "5.3", "0.35, n=21", f"{fk['p']:.2f}, n={fk['n']}", "data")
    pse = [A["models"][k]["pse_sum_paired"]["auc_e"] for k in ks]
    psl = [A["models"][k]["pselight_paired"]["auc_e"] for k in ks]
    add("PSE vs PSELight, sequence weights, Spearman rho", "5.4, R1#3", "0.930", spearmanr(pse, psl).statistic, "data")
    for i, lv in enumerate(("0.1", "0.2", "0.3")):
        ch = [A["models"][k]["pass_change_paired"][lv]["mean"] for k in ks]
        add(f"Pass@1 change at d={lv}: mean / median over 23 models", "5.3, R1#5",
            ["-0.131 / -0.045", "-0.136 / -0.063", "-0.133 / -0.060"][i],
            f"{np.mean(ch):.3f} / {np.median(ch):.3f}", "data")
    pdrop = load(RES / "pass_drop/pass_drop.json")["models"]
    L3 = ("0.1", "0.2", "0.3")
    dd = max(abs(pdrop[k]["drop"][lv] - A["models"][k]["pass_change_paired"][lv]["mean"])
             for k in pdrop if k != "pythoncode" for lv in L3)
    add("Figure 2a input (saved pass_drop.json) equals this run, 22 models (max abs diff)", "Fig. 2a", "0",
        f"{dd:.1e}", "data", ok=dd < 1e-12 and set(pdrop) == set(ks))
    # Python-Code-13B: the saved file uses the summary baseline 0.2839; matching completions to test
    # outcomes gives 0.2847 (Section 4.2). The figure shows two decimals.
    pc_s = ", ".join(f"{pdrop['pythoncode']['drop'][lv]:+.2f}" for lv in L3)
    pc_r = ", ".join(f"{A['models']['pythoncode']['pass_change_paired'][lv]['mean']:+.2f}" for lv in L3)
    add("Figure 2a, Python-Code-13B at two decimals (saved file vs this run)", "Fig. 2a", pc_s, pc_r, "data")
    flags = load(ROOT / "uniform_scoring/audit_flags.json")
    yes = sum(v == "YES" for v in flags.values())
    add("Rewrites flagged for specification change", "5.1, R1#1", "3,348 of 14,750 (22.7%)",
        f"{yes:,} of {len(flags):,} ({100 * yes / len(flags):.1f}%)", "data")
    rates = []
    for lv in ("0.1", "0.2", "0.3"):
        v = [x for k, x in flags.items() if k.split("/")[1] == lv]
        rates.append(f"{100 * sum(x == 'YES' for x in v) / len(v):.1f}%")
    add("  flag rate by level", "5.1, R1#1", "14.9%, 24.8%, 28.4%", ", ".join(rates), "data")
    real = [json.loads(line) for line in open(RES / "semantic_audit_full/annotations_full.jsonl", encoding="utf-8")]
    ann = [_res(r) for r in real if r["kind"] == "real"]
    ctl = [_res(r) for r in real if r["kind"] == "equiv_control"]
    diff = [a for a in ann if a["difficulty_change"] != "SAME"]
    both = sum(a["spec_change"] == "YES" for a in diff)
    add("Difficulty flags: total (harder / easier); also spec-flagged", "5.1", "2,593 (1,665 / 928); 1,777",
        f"{len(diff):,} ({sum(a['difficulty_change'] == 'HARDER' for a in diff):,} / {sum(a['difficulty_change'] == 'EASIER' for a in diff):,}); {both:,}", "data")
    add("Presentation-only controls flagged by GPT-4.1-mini", "5.1, R1#1", "1 of 160",
        f"{sum(a['spec_change'] == 'YES' for a in ctl)} of {len(ctl)}", "data")

    # ---- Table 3 summaries ----
    r = load(rep / "rq1/rq1_consistent.json")
    add("Accuracy vs AUC-E, Table 3 summaries: Spearman rho", "5.2, R1#2", "-0.050", r["rho"], "summary")
    add("  permutation p", "5.2", "0.82", r["p_permutation"], "summary", "{:.2f}")
    add("  bootstrap 95% CI", "5.2", "[-0.47, +0.43]", f"[{r['ci_bootstrap_95'][0]:.2f}, {r['ci_bootstrap_95'][1]:+.2f}]", "summary")
    q = r["quadrants"]
    add("  quadrant counts HH/HL/LH/LL", "Table 6", "7/5/5/6",
        "/".join(str(q[x]) for x in ("HH", "HL", "LH", "LL")) if isinstance(q, dict) else str(q), "summary")
    rm = {m["key"]: m for m in r["models"]}
    add("Qwen2.5-Coder 14B / 32B: Pass@1; AUC-E", "5.2", "0.866 / 0.878; 0.426 / 0.537",
        f"{rm['qwen2_5_coder_14b']['pass_at_1']:.3f} / {rm['qwen2_5_coder_32b']['pass_at_1']:.3f}; "
        f"{rm['qwen2_5_coder_14b']['auc_e']:.3f} / {rm['qwen2_5_coder_32b']['auc_e']:.3f}", "summary")
    n = load(rep / "null/null_calibration.json")
    pm = n["per_model"]
    marg = {k: min(v[e]["mean"] for e in ("null_pooled", "null_baseline", "null_variants")) - v["observed_auc"] for k, v in pm.items()}
    below = sum(all(v["observed_auc"] < v[e]["ci"][0] for e in ("null_pooled", "null_baseline", "null_variants")) for v in pm.values())
    add("Table 3 scores below all three nulls", "Table 3, 5.2, R1#2", "23/23", f"{below}/{len(pm)}", "summary")
    lo, hi = min(marg, key=marg.get), max(marg, key=marg.get)
    add("  distance below the null mean: min (model), max (model), median", "5.2",
        "0.062 (codellama7b), 0.369 (starcoder2_15b), 0.094",
        f"{marg[lo]:.3f} ({lo}), {marg[hi]:.3f} ({hi}), {np.median(list(marg.values())):.3f}", "summary")
    ks_m = sorted(marg)
    add("  Table 3 margin vs Pass@1, Spearman rho", "Table 6", "-0.048",
        spearmanr([pm[k]["pass_at_1"] for k in ks_m], [marg[k] for k in ks_m]).statistic, "summary")
    cm = n["cross_model"]
    for lbl, key, paper in (("rewrites", "variants_all", "-0.556 [-0.648, -0.436]"),
                            ("original prompts", "baseline_all", "+0.612 [+0.539, +0.694]"),
                            ("pooled", "pooled_all", "-0.302 [-0.420, -0.175]")):
        v = cm[key]
        add(f"Zero-sensitivity Pass@1-AUC-E correlation, theta from {lbl}", "5.2", paper,
            f"{v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]", "summary")
    mc = load(rep / "metric_confound/metric_confound.json")
    add("Solved tasks, same completions: accuracy vs AUC-E rho (p), 22 models", "Table 6", "+0.366 (0.093), n=22",
        f"{mc['rq1_solvable']['rho']:+.3f} ({mc['rq1_solvable']['p']:.3f}), n={mc['rq1_solvable']['n']}", "summary")
    add("  AUC-E on solved tasks vs share of always-failed tasks, rho (p)", "5.2", "-0.620 (0.002)",
        f"{mc['degen_vs_auc_slv']['rho']:.3f} ({mc['degen_vs_auc_slv']['p']:.3f})", "summary")
    add("  all tasks, 22 models, rho", "5.2", "-0.054", mc["rq1_all"]["rho"], "summary")
    cp = load(rep / "comparability/comparability.json")
    b1, b2 = cp["bands"]["disp<=0.032@res0.015"], cp["bands"]["disp<=0.020@res0.005"]
    add("Comparability: models, decidable pairs, inversions (0.032/0.015; 0.020/0.005)", "5.2, Table 6",
        "20 of 22, 120 pairs, 0; 16, 107 pairs, 0",
        f"{b1['n_models']} of {cp['n_models']}, {b1['n_decidable_pairs']} pairs, {b1['n_inversions']}; "
        f"{b2['n_models']}, {b2['n_decidable_pairs']} pairs, {b2['n_inversions']}", "summary")
    # comparability_pairs.py, family_moderation_rerun.py, rq1_power.py and make_figures_23.py read the
    # saved metric_confound.json / rq1_consistent.json; check that this run reproduces those inputs.
    sm, sr = load(RES / "metric_confound/metric_confound.json"), load(RES / "rq1_consistent/rq1_consistent.json")
    dm = max(abs(mc["models"][k][f] - sm["models"][k][f]) for k in sm["models"]
             for f in ("auc_all", "auc_nondegen", "auc_solvable", "pass_at_1") if sm["models"][k].get(f) is not None)
    dr = max(abs(a[f] - b[f]) for a, b in zip(r["models"], sr["models"]) for f in ("pass_at_1", "auc_e"))
    add("Saved inputs of the summary scripts equal this run's recomputation (max abs diff)", "-", "0",
        f"{max(dm, dr):.1e}", "summary", ok=max(dm, dr) < 1e-12 and [m["key"] for m in r["models"]] == [m["key"] for m in sr["models"]])
    fam = load(rep / "family/family_moderation.json")
    H = _find(fam, "H")
    add("Family test, Table 3 scores: H (p)", "Table 6, R2#2", "2.972 (0.704)", f"{H[0]:.3f} ({H[1]:.3f})", "summary")
    summ = {}
    for d in sorted(glob.glob(str(ROOT / "evaluation_summaries/*"))):
        k = os.path.basename(d)
        g = corrected(k, json.load(open(glob.glob(d + "/*summary.json")[0]))["global_metrics"])
        summ[k] = (g["pse_plus_auc_e"], g["one_shot_auc_e"])
    a_ = np.array([v[0] for v in summ.values()])
    b_ = np.array([v[1] for v in summ.values()])
    add("PSE vs PSELight, Table 3 scores: Spearman rho; Pearson r", "5.4, R1#3", "0.923; 0.993",
        f"{spearmanr(a_, b_).statistic:.3f}; {pearsonr(a_, b_).statistic:.3f}", "summary")
    gap = b_ - a_
    add("  PSELight - PSE: models higher, mean gap, max gap", "5.4, R1#3", "23 of 23, 0.019, 0.047",
        f"{int((gap > 0).sum())} of {len(gap)}, {gap.mean():.3f}, {gap.max():.3f}", "summary")
    pw = load(rep / "power/rq1_power.json") if (rep / "power/rq1_power.json").exists() else None
    if pw:
        g = pw["power_grid"]
        add("Power at n=23 for rho 0.3 / 0.6 (Table 5)", "Table 5", "28% / 85%",
            f"{100 * g['0.3']['23']:.1f}% / {100 * g['0.6']['23']:.1f}%", "summary",
            ok=round(100 * g['0.3']['23']) == 28 and abs(100 * g['0.6']['23'] - 84.5) < 1e-6)
        add("  minimum detectable |rho| at 80% power, n=23 / n=14", "5.2", "0.56 / 0.69",
            f"{pw['mde_80']['23']:.2f} / {pw['mde_80']['14']:.2f}", "summary")

    # ---- style recovery, variant pool ----
    man = rep / "manipulation"
    if (man / "manipulation_check.json").exists():
        m1, m2, ar = (load(man / x) for x in ("manipulation_check.json", "manipulation_check_v2.json", "arousal_check.json"))
        add("Emotion / personality recovery accuracy", "5.1, R1#4", "0.349 / 0.619",
            f"{m1['M2_emotion']['separability']['cv_accuracy_mean']:.3f} / {m1['M3_personality']['separability']['cv_accuracy_mean']:.3f}", "data")
        vd = m1["M2_emotion"]["valence_direction"]
        add("Valence ordering, Spearman rho (p)", "5.1, R1#4", "0.762 (0.028)", f"{vd['spearman_rho']:.3f} ({vd['p']:.3f})", "data")
        ad = ar["arousal_direction"]
        add("Arousal ordering, Spearman rho (p)", "5.1, R1#4", "0.548 (0.16)", f"{ad['spearman_rho']:.3f} ({ad['p']:.2f})", "data")
        p2 = m2["P2_pairwise"]
        add("Valence contrasts, Cliff's delta (anx-calm, frus-exc, str-conf)", "5.1", "-0.40, -0.47, -0.51",
            ", ".join(f"{p2[x]['cliffs_delta']:.2f}" for x in ("anxious_vs_calm", "frustrated_vs_excited", "stressed_vs_confident")), "data")
        pa = ar["pairwise"]
        add("Arousal contrasts, Cliff's delta (exc-tired, str-calm)", "5.1", "+0.87, -0.29",
            f"{pa['excited_vs_tired']['cliffs_delta']:+.2f}, {pa['stressed_vs_calm']['cliffs_delta']:+.2f}", "data")
        dz = m2["P4_measured_dose"]
        for lab, paper in (("emotion", "0.173, 0.202, 0.225; z = 15.44"), ("personality", "0.353, 0.409, 0.422; z = 10.28")):
            mb = dz[lab]["means_by_d"]
            add(f"Intended-label probability by level, {lab}", "5.1, R1#5", paper,
                f"{mb['0.1']:.3f}, {mb['0.2']:.3f}, {mb['0.3']:.3f}; z = {dz[lab]['jt_z']:.2f}", "data")
        cmx = np.array(m2["P3_personality"]["confusion_matrix"])
        rec = sorted((cmx.diagonal() / cmx.sum(1)).round(2))
        add("Personality recall, top three; other three", "5.1", "0.79, 0.75, 0.71; 0.47-0.53",
            f"{rec[5]:.2f}, {rec[4]:.2f}, {rec[3]:.2f}; {rec[0]:.2f}-{rec[2]:.2f}", "data")

    # ---- emotion groups (RQ4), completion-level arrays ----
    q4 = load(rep / "rq4.json")
    ag = q4["aggregate"]
    add("RQ4 correctness: original prompts; tired (negative-calm)", "5.5, abstract", "0.594; 0.471",
        f"{ag['neutral']['accuracy_mean']:.3f}; {ag['negative_calm']['accuracy_mean']:.3f}", "data")
    oth = sorted(ag[g]["accuracy_mean"] for g in ("positive_active", "positive_calm", "negative_active"))
    add("  other three labeled groups", "5.5", "0.535-0.564", f"{oth[0]:.3f}-{oth[-1]:.3f}", "data")
    pw = q4["pairwise_accuracy"]
    tired_p = max(v["wilcoxon_p"] for k, v in pw.items() if "negative_calm" in k)
    add("  tired vs each other condition, largest Wilcoxon p", "5.5", "<= 0.008", f"{tired_p:.4f}", "data", ok=tired_p <= 0.008)
    add("  positive-active / negative-active vs original, Wilcoxon p", "5.5", "0.039 / 0.016",
        f"{pw['positive_active__vs__neutral']['wilcoxon_p']:.3f} / {pw['negative_active__vs__neutral']['wilcoxon_p']:.3f}", "data")
    cf = sorted(ag[g]["mean_confidence_mean"] for g in ag)
    add("  mean confidence across conditions", "5.5, abstract", "0.91-0.93", f"{cf[0]:.2f}-{cf[-1]:.2f}", "data")
    e = {m: v["ece_all"] for m, v in q4["per_model"].items()}
    add("  model-level ECE, min (model) - max (model)", "5.5, editors", "0.239 (deepseek_coder_6_7b) - 0.609 (codellama13b)",
        f"{min(e.values()):.3f} ({min(e, key=e.get)}) - {max(e.values()):.3f} ({max(e, key=e.get)})", "data")
    add("  correctness vs ECE over model-condition pairs, Pearson r", "5.5", "-0.988", q4["accuracy_vs_ece_pearson_r"], "data")
    sq4 = load(RES / "rq4_quadrants/rq4_quadrants.json")
    dq = max(abs(q4["per_model"][m]["groups"][g][f] - v[f]) for m in sq4["models_used"]
             for g, v in sq4["per_model"][m]["quadrants"].items() for f in ("accuracy", "mean_confidence", "ece"))
    add("  Figure 3b input (saved rq4_quadrants.json) equals this run (max abs diff)", "Fig. 3b", "0", f"{dq:.1e}", "data", ok=dq < 1e-12)

    # ---- second rewriter, completion-level outcomes ----
    rb = load(rep / "rewriter_b.json")
    add("Second rewriter, Qwen2.5-Coder-7B original-prompt Pass@1 (two runs)", "5.1, R1#6", "0.820 and 0.828",
        f"{rb['pass_at_1']['deepseek_chat']:.3f} and {rb['pass_at_1']['gpt41mini']:.3f}", "data")
    add("  AUC-E, DeepSeek-Chat -> GPT-4.1-mini rewrites", "5.1, R1#6", "0.439 -> 0.357",
        f"{rb['auc_e']['deepseek_chat']:.3f} -> {rb['auc_e']['gpt41mini']:.3f}", "data")

    # ---- MBPP, completion-level outcomes ----
    mbr = load(rep / "mbpp.json")
    mm, cx = mbr["models"], mbr["cross_model"]
    add("MBPP: models; problems per model (indices); rewrites per level", "5.6, R2#4", "5; 89 (0-88); 10",
        f"{len(mm)}; {sorted({v['n_tasks'] for v in mm.values()})[0]} ({min(v['tasks'][0] for v in mm.values())}-{max(v['tasks'][1] for v in mm.values())}); "
        f"{sorted({x for v in mm.values() for x in v['rewrites_per_level']})[0]}", "data",
        ok=all(v["n_tasks"] == 89 and v["tasks"] == [0, 88] and v["rewrites_per_level"] == [10] for v in mm.values()))
    p1 = sorted(v["pass_at_1"] for v in mm.values())
    add("  original-prompt Pass@1 range", "5.6", "0.180 to 0.697", f"{p1[0]:.3f} to {p1[-1]:.3f}", "data")
    add("  decomposition identity, largest residual", "5.6, R2#4", "0", f"{max(v['identity_residual'] for v in mm.values()):.1e}", "data",
        ok=max(v["identity_residual"] for v in mm.values()) < 1e-12)
    add("  Pass@1 vs always-failed share, rho (p)", "5.6, R2#4", "-0.872 (0.054)",
        f"{cx['pass_vs_always_failed']['rho']:.3f} ({cx['pass_vs_always_failed']['p']:.3f})", "data")
    add("  Pass@1 vs AUC-E, all tasks: rho; pooled reference", "5.6, R2#4", "-0.600; -0.176",
        f"{cx['pass_vs_auc_all']['rho']:.3f}; {cx['null_all']['mean']:.3f}", "data")
    add("  solved tasks: rho; pooled reference", "5.6", "+0.200; +0.410",
        f"{cx['pass_vs_auc_solved']['rho']:+.3f}; {cx['null_solved']['mean']:+.4f}", "data",
        ok=round(cx["pass_vs_auc_solved"]["rho"], 3) == 0.2 and abs(cx["null_solved"]["mean"] - 0.410) <= 0.0005 + 1e-12)

    # ---- saved results only ----
    sp = load(RES / "solvable_split/solvable_null.json")
    add("Split-half solved tasks: observed vs null mean; all tasks", "5.2, Table 6", "+0.330 vs +0.888; -0.054 vs +0.680",
        f"{sp['solvable_split']['observed']:+.3f} vs {sp['solvable_split']['null']['mean']:+.3f}; "
        f"{sp['all_prompts']['observed']:+.3f} vs {sp['all_prompts']['null']['mean']:+.3f}", "saved")
    cc = load(RES / "compute_cost/compute_cost_23.json")
    add("Generation GPU-hours, HumanEval 23 models", "4.2, R2#6", "1,141.0", f"{cc['humaneval_23']['gpu_hours']:,.1f}", "saved")
    sw = load(RES / "softexec_value/softexec_value.json")
    add("Weight sweep and gap decomposition (8 models)", "5.4, Table 7, R1#3", "0.0175 + 0.0115; tau 1.000",
        "see softexec_value.json", "saved")

    w = [max(len(x[i]) for x in rows) for i in range(6)]
    w[0] = min(w[0], 62)
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(("item", "location", "paper", "reproduced", "source", "status"))))
    for row in rows:
        print("  ".join(str(x)[:w[i]].ljust(w[i]) for i, x in enumerate(row)))
    bad = [x for x in rows if x[5] == "MISMATCH"]
    n_rec = sum(x[4] != "saved" for x in rows)
    print(f"\n{n_rec - len(bad)} of {n_rec} recomputed values match the paper; {sum(x[4] == 'saved' for x in rows)} rows are saved results.")
    if bad:
        sys.exit(1)


def _res(r):
    """Annotation verdicts are stored either as a dict or as the string form of one."""
    v = r["result"]
    return ast.literal_eval(v) if isinstance(v, str) else v


def _find(d, key):
    if isinstance(d, dict):
        if key in d and ("p" in d or "p_value" in d):
            return d[key], d.get("p", d.get("p_value"))
        for v in d.values():
            r = _find(v, key)
            if r:
                return r
    return None


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reproduced")
