"""Recall of the 90 injected specification changes (paper Section 5.1: both annotators detect all 90).

Each record in controls_90.jsonl is an original HumanEval docstring with one deliberate corruption
(a deleted example, a negated condition, or an added algorithmic hint; 30 each) and the verdicts of
the two audit annotators under the first-stage single-verdict rubric (DRIFT / NO_DRIFT). A control
counts as detected when the verdict is DRIFT. The full-pool audit used later (separate questions for
specification and difficulty) did not re-annotate these controls.
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = [json.loads(l) for l in open(HERE / "controls_90.jsonl", encoding="utf-8")]
    saved = json.loads((HERE / "controls_saved_summary.json").read_text())["saved_control_recall"]
    assert len(rows) == 90 and Counter(r["corruption"] for r in rows) == {"drop_example": 30, "negate_cond": 30, "add_hint": 30}
    out = {}
    for m in sorted({m for r in rows for m in r["verdicts"]}):
        by = Counter(); n = Counter()
        for r in rows:
            v = r["verdicts"].get(m, {}).get("verdict")
            if v is None:
                continue
            n[r["corruption"]] += 1; by[r["corruption"]] += v == "DRIFT"
        out[m] = (sum(by.values()), sum(n.values()), dict(by))
        assert saved[m]["n"] == sum(n.values()) and all(saved[m]["by_corruption"][c]["caught"] == by[c] for c in n)
        print(f"{m}: detected {sum(by.values())}/{sum(n.values())}  " + ", ".join(f"{c} {by[c]}/{n[c]}" for c in sorted(n)))
    assert all(k == t == 90 for k, t, _ in out.values())
    return out


if __name__ == "__main__":
    main()
