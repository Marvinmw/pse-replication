"""Codestral-22B exclusion (paper Section 4.2): original-prompt pass rate 0.068 against 0.65-0.67 at
every rewrite level.

codestral_summary.json holds, for each of the 164 tasks, the pass rate over the 16 completions of the
original prompt (level 0.0) and over the completions of all rewrites at each level, plus the stored
per-level statistics. The level means are recomputed from the per-task rates. The completions
themselves are not distributed.

Coverage: tasks 75 and 129 have no original-prompt record. The reported 0.068 is the stored
mean_pass_rate, which divides the sum over the 162 recorded tasks by 164; the mean over the 162 tasks
is 0.0687. Either value is far below the 0.65-0.67 at the rewrite levels.

Not verifiable from these records: "in a sample of 48 baseline outputs, 47 contain no code beyond the
prompt after answer extraction". That check was run on the generation file; the historical exclusion note records the count, but the inspected sample IDs and item-level log could not be located.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    d = json.loads((HERE / "codestral_summary.json").read_text())
    rows = d["per_prompt"]
    assert len(rows) == 164 and sorted(r["prompt_index"] for r in rows) == list(range(164))
    missing = [r["prompt_index"] for r in rows if "0.0" not in r["pass_rates_by_distance"]]
    means = {}
    for lv in ("0.0", "0.1", "0.2", "0.3"):
        v = [r["pass_rates_by_distance"][lv] for r in rows if lv in r["pass_rates_by_distance"]]
        means[lv] = {"over_164": float(np.sum(v) / 164), "over_available": float(np.mean(v)), "n_tasks": len(v)}
        assert abs(means[lv]["over_164"] - d["per_distance_statistics"][lv]["mean_pass_rate"]) < 1e-12
    base = means["0.0"]
    print(f"original prompt: {base['n_tasks']} of 164 tasks have records (missing tasks {missing}); "
          f"mean over 164 with missing tasks as 0 = {base['over_164']:.4f} (stored mean_pass_rate, reported as 0.068); "
          f"mean over the {base['n_tasks']} tasks with records = {base['over_available']:.4f} (stored pass@1)")
    print("rewrite levels (all 164 tasks): " + ", ".join(f"{lv} {means[lv]['over_164']:.4f}" for lv in ("0.1", "0.2", "0.3")))
    print(f"executions in the record: {d['experiment_info']['total_code_executions']} "
          f"(complete set would be 164 x 1,456 = 238,784)")
    assert missing == [75, 129] and round(base["over_164"], 3) == 0.068
    assert abs(base["over_available"] - d["global_metrics"]["pass_at_1"]) < 1e-12
    assert all(0.645 <= means[lv]["over_164"] < 0.675 for lv in ("0.1", "0.2", "0.3"))
    return means


if __name__ == "__main__":
    main()
