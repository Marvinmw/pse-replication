"""Print the three headline results from a freshly recomputed uniform-scoring file.

Reads only the JSON written by `uniform_scoring/recompute.py` (not expected.json) and checks it
against the values reported in the paper.

  1. Accuracy-stability correlation (23 models). Pass@1 = mean pass rate of all 16 completions of
     each original prompt; AUC-E = PSE with SoftExec weighted by total sequence log-probability
     (softmax within the 16 completions), deviation taken per rewrite before averaging, over the
     tasks with rewrites at all three levels. Spearman rho, permutation p, bootstrap 95% CI.
  2. Pass-rate sensitivity test after excluding rewrites flagged for specification change.
     Observed AUC-E from binary pass rates (deviation per rewrite, then averaged); reference =
     zero-sensitivity simulation, Binomial(16, theta)/16 with the retained number of rewrites for
     each task and level, three estimators of theta, 200 repetitions. A model counts as sensitive
     when its AUC-E lies below the 2.5th percentile of all three simulated distributions.
  3. Kendall tau between the 23 models' AUC-E before and after the same exclusion, with the
     sequence-weighted PSE score of item 1 for every model.

Usage: python uniform_scoring/headline.py reproduced/uniform.json
"""
import json
import sys
from pathlib import Path


def main(path):
    d = json.loads(Path(path).read_text())
    a, f = d["all"], d["old_spec_no"]
    models = sorted(a["models"])
    c = a["cross_pse_sum_paired"]["pass_vs_auce"]
    print("1. Accuracy vs stability, all rewrites")
    print(f"   models = {c['n']}; tasks per model = {sorted({a['models'][k]['n_tasks_paired'] for k in models})}; "
          f"rewrites per model = {sorted({a['models'][k]['n_variants_kept'] for k in models})}")
    print("   Pass@1 from all 16 completions per original prompt; PSE with sequence-log-probability weights for every model")
    print(f"   Spearman rho = {c['rho']:.4f}; permutation p = {c['p_perm']:.4f}; bootstrap 95% CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]")

    tasks = sorted({f["models"][k]["n_tasks_paired"] for k in models})
    kept = sorted({f["models"][k]["n_variants_kept"] for k in models})
    sens = [k for k in models if f["models"][k].get("sensitive")]
    margins = [f["models"][k]["margin"] for k in models]
    print("2. Pass-rate sensitivity test after excluding rewrites flagged for specification change")
    print(f"   tasks with retained rewrites at all three levels = {tasks} of 164; retained rewrites = {kept} of 14,750")
    print("   binary pass rates, per-rewrite deviation; 200 zero-sensitivity simulations per estimator (pooled, original, rewrites)")
    print(f"   sensitive models = {len(sens)} of {len(models)}; smallest margin below the null mean = {min(margins):.4f}")

    t = f["rank_vs_all_pse_sum_paired"]
    print("3. Ranking before vs after exclusion (sequence-weighted PSE for every model)")
    print(f"   models = {t['n']}; Kendall tau = {t['kendall_tau']:.4f}; largest change in AUC-E = {t['max_abs_shift']:.4f}")

    assert c["n"] == 23 and round(c["rho"], 3) == -0.037
    assert tasks == [163] and len(sens) == 23
    assert t["n"] == 23 and round(t["kendall_tau"], 3) == 0.905
    print("Headline results reproduced: rho = -0.037, 23/23 sensitive after filtering, Kendall tau = 0.905.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reproduced/uniform.json")
