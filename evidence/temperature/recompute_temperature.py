"""Temperature scaling for the eight models with per-sample log-probabilities (paper Section 5.4).

Recomputes, from the completion-level arrays in uniform_scoring/cells/, each model's
fitted temperature, expected calibration error before and after scaling, and the
ranking of the models before and after scaling. Compares the result with the saved
record in evidence/temperature/temperature_saved.json.

Definitions (as in the analysis that produced the saved record):
  confidence  = geometric mean of token probabilities = exp(lp_sum / ntok), per completion
  temperature = argmin NLL of sigmoid(logit(confidence) / T) over all completions of a model,
                bounded search on T in [0.05, 20]
  ECE         = 10 equal-width bins
  ranking     = AUC-E with geometric-mean weights, pooling a prompt's completions per level,
                before scaling (weights exp(mean lp)) and after (weights exp(mean lp / T))
Completions without token log-probabilities are excluded, as in the original analysis; a completion
containing a token with log-probability -inf is kept, with confidence 0.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["qwen2_5_coder_7b", "deepseek_coder_6_7b", "codellama7b", "codellama13b",
          "llama3_1_8b", "codellama_34b", "deepseek_coder_33b", "deepseek_coder_v2_lite"]


def fit_temperature(conf, correct):
    eps = 1e-9
    logit = np.log(np.clip(conf, eps, 1 - eps) / np.clip(1 - conf, eps, 1 - eps))

    def nll(log_t):
        p = np.clip(1.0 / (1.0 + np.exp(-logit / np.exp(log_t))), eps, 1 - eps)
        return -float(np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p)))
    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= 1.0))
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def auc_pooled(task, level, y, mean_lp, temperature=1.0):
    w = np.exp(mean_lp / temperature)
    key = task * 4 + level
    num = np.bincount(key, weights=w * y, minlength=164 * 4)
    den = np.bincount(key, weights=w, minlength=164 * 4)
    s = (num / np.where(den > 0, den, 1)).reshape(164, 4)
    has = (den > 0).reshape(164, 4)
    curve = []
    for d in (1, 2, 3):
        ok = has[:, 0] & has[:, d]
        curve.append(1.0 - np.abs(s[ok, 0] - s[ok, d]).mean())
    return (curve[0] + 4 * curve[1] + curve[2]) / 9


def main():
    saved = json.loads((ROOT / "evidence/temperature/temperature_saved.json").read_text())
    rows = {}
    for m in MODELS:
        with np.load(ROOT / "uniform_scoring/cells" / f"{m}.npz") as z:
            ok = (z["ntok"] > 0) & ~np.isnan(z["lp_sum"])  # -inf (a zero-probability token) stays, as confidence 0
            task, level = z["task"][ok].astype(int), z["level"][ok].astype(int)
            y = z["passed"][ok].astype(float)
            mean_lp = z["lp_sum"][ok] / z["ntok"][ok]
        conf = np.exp(mean_lp)
        t = fit_temperature(conf, y)
        conf_t = 1.0 / (1.0 + np.exp(-np.log(np.clip(conf, 1e-9, 1 - 1e-9) / np.clip(1 - conf, 1e-9, 1 - 1e-9)) / t))
        rows[m] = {"n_completions": int(ok.sum()), "temperature": t, "ece_before": ece(conf, y),
                   "ece_after": ece(conf_t, y), "auc_before": auc_pooled(task, level, y, mean_lp),
                   "auc_after": auc_pooled(task, level, y, mean_lp, t)}
    before = [rows[m]["auc_before"] for m in MODELS]
    after = [rows[m]["auc_after"] for m in MODELS]
    summary = {"ece_mean_before": float(np.mean([rows[m]["ece_before"] for m in MODELS])),
               "ece_mean_after": float(np.mean([rows[m]["ece_after"] for m in MODELS])),
               "temperature_range": [min(rows[m]["temperature"] for m in MODELS), max(rows[m]["temperature"] for m in MODELS)],
               "kendall_tau_before_vs_after": float(kendalltau(before, after).statistic),
               "spearman_before_vs_after": float(spearmanr(before, after).statistic),
               "n_at_upper_bound": sum(rows[m]["temperature"] > 19.99 for m in MODELS)}
    worst = 0.0
    for m in MODELS:
        s = saved["models"][m]
        for a, b in (("temperature", "temperature"), ("ece_before", "ece_before"), ("ece_after", "ece_after"), ("auc_after", "auc_after_temperature")):
            worst = max(worst, abs(rows[m][a] - s[b]))
    print("model                       n     T      ECE before  ECE after")
    for m in MODELS:
        r = rows[m]
        print(f"{m:24s} {r['n_completions']:7d} {r['temperature']:6.2f}  {r['ece_before']:9.3f}  {r['ece_after']:9.3f}")
    print(f"mean ECE {summary['ece_mean_before']:.3f} -> {summary['ece_mean_after']:.3f}; "
          f"T {summary['temperature_range'][0]:.2f}-{summary['temperature_range'][1]:.2f} "
          f"({summary['n_at_upper_bound']} models at the upper bound 20); "
          f"ranking Kendall tau {summary['kendall_tau_before_vs_after']:.3f}")
    print(f"largest absolute difference from the saved record: {worst:.2e}")
    assert round(summary["ece_mean_before"], 3) == 0.383 and round(summary["ece_mean_after"], 3) == 0.080
    assert round(summary["temperature_range"][0], 2) == 3.54 and round(summary["temperature_range"][1], 1) == 20.0
    assert round(summary["kendall_tau_before_vs_after"], 3) == 1.0
    assert worst < 1e-9, worst
    return summary, worst


if __name__ == "__main__":
    main()
