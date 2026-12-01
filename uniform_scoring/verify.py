"""Offline, deterministic verification of the revised HumanEval results."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent
expected = json.loads((ROOT / "expected.json").read_text())
flags = json.loads((ROOT / "audit_flags.json").read_text())
assert len(flags) == 14750 and set(flags.values()) == {"YES", "NO"}


def check_model(model):
    with np.load(ROOT / "cells" / f"{model}.npz", allow_pickle=False) as data:
        order = np.lexsort(tuple(data[k] for k in ("sample", "pos", "level", "task")))
        def matrix(key):
            return data[key][order].reshape(-1, 16)

        task, level, pos = (matrix(k)[:, 0] for k in ("task", "level", "pos"))
        assert len(task) == 164 + 14750
        assert np.all(matrix("sample") == np.arange(16))
        for key in ("task", "level", "pos"):
            assert np.all(matrix(key) == matrix(key)[:, :1])
        passed, logs = matrix("passed"), matrix("lp_sum")
        weights = np.exp(logs - np.nanmax(logs, axis=1, keepdims=True))
        sequence = np.nansum(passed * weights, axis=1) / np.nansum(weights, axis=1)
        binary = passed.mean(axis=1)

    original = level == 0
    np.testing.assert_array_equal(task[original], np.arange(164))
    audit = np.array([l == 0 or flags[f"HE{t:03d}/0.{l}/{p:02d}"] == "NO"
                      for t, l, p in zip(task, level, pos)])
    result = {}
    own = {}
    for subset, keep in (("all", np.ones_like(original)), ("old_spec_no", audit)):
        ref = expected[subset]["models"][model]
        np.testing.assert_allclose(binary[original].mean(), ref["pass_at_1"])
        binary_curve, weighted_curve, pooled_curve, task_counts = [], [], [], []
        for strength in (1, 2, 3):
            selected = (level == strength) & keep
            tasks = task[selected]
            count = np.bincount(tasks, minlength=164)
            task_counts.append(count)
            def average(values):
                return np.bincount(tasks, weights=values, minlength=164) / np.maximum(count, 1)
            weighted_curve.append(1 - average(abs(sequence[selected] - sequence[original][tasks])))
            binary_curve.append(1 - average(abs(binary[selected] - binary[original][tasks])))
            pooled_curve.append(1 - abs(average(binary[selected]) - binary[original]))
        paired = np.all(np.array(task_counts) > 0, axis=0)
        assert paired.sum() == ref["n_tasks_paired"]
        for key, curve in (("pse_sum_paired", weighted_curve), ("bin_abs_paired", binary_curve),
                           ("pselight_paired", pooled_curve)):
            means = np.asarray(curve)[:, paired].mean(axis=1)
            score = np.dot(means, [1, 4, 1]) / 9
            np.testing.assert_allclose(means, ref[key]["curve"], atol=1e-10)
            np.testing.assert_allclose(score, ref[key]["auc_e"], atol=1e-10)
            own[(subset, key)] = float(score)
            if key == "bin_abs_paired":
                assert all(score < v["p2_5"] for v in ref["null"].values())
        result[subset] = dict(ref, _own=own, _pass=float(binary[original].mean()))
    return result


def main():
    models = [check_model(m) for m in expected["all"]["models"]]
    assert len(models) == 23
    # Cross-model statistics use the scores recomputed above from the completion-level arrays.
    scores = [m["all"]["_own"][("all", "pse_sum_paired")] for m in models]
    filtered = [m["old_spec_no"]["_own"][("old_spec_no", "pse_sum_paired")] for m in models]
    accuracy = [m["all"]["_pass"] for m in models]
    light = [m["all"]["_own"][("all", "pselight_paired")] for m in models]
    assert round(spearmanr(accuracy, scores).statistic, 3) == -0.037
    assert round(spearmanr(scores, light).statistic, 3) == 0.930
    assert round(kendalltau(scores, filtered).statistic, 3) == 0.905
    readers = json.loads((ROOT / "reader_agreement.json").read_text())
    n = readers["n_items"]
    pairs = ["author|chatgpt", "author|claude", "chatgpt|claude"]
    disagreements = sum(round(n * (1 - readers["pairwise"][p]["agreement"])) for p in pairs)
    # Three binary labels produce two disagreeing pairs for each non-unanimous item.
    assert n == 50 and n - disagreements / 2 == readers["blind_readers_unanimous"] == 43
    print("Verified 23 models, 14,750 rewrites, 23/23 sensitive after filtering,")
    print("accuracy–stability rho -0.037, PSE–PSELight rho 0.930, filtering tau 0.905,")
    print("and final-label agreement on 43/50 items. See README for reader provenance.")


if __name__ == "__main__":
    main()
