"""Agreement of the two audit annotators on the 900 doubly annotated variants (paper Section 5.1:
86.8% agreement, Cohen's kappa 0.594; GPT-4.1-mini flags 22.4%, DeepSeek-Chat 18.3%).

Matching rule: in each annotation file keep only records with kind == "real"; key each record by the
full variant_code text, without the rewrite level; keep the first record for each text; take the
intersection of the two key sets. The second-annotator file has 907 real records, of which 7 repeat a
variant text at another level, so keying by (level, text) would give 907 pairs instead of 900.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "analysis/results"


def load(path):
    first = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] == "real":
            first.setdefault(r["variant_code"], r["result"]["spec_change"] == "YES")
    return first


def main():
    a = load(R / "semantic_audit_full/annotations_full.jsonl")
    b = load(R / "semantic_audit_irr/annotations_full.jsonl")
    keys = sorted(set(a) & set(b))
    x = [a[k] for k in keys]; y = [b[k] for k in keys]; n = len(keys)
    po = sum(i == j for i, j in zip(x, y)) / n
    p1, p2 = sum(x) / n, sum(y) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (po - pe) / (1 - pe)
    print(f"pairs {n}; agreement {100 * po:.4f}%; Cohen's kappa {kappa:.6f}; "
          f"GPT-4.1-mini {100 * p1:.3f}%; DeepSeek-Chat {100 * p2:.3f}%")
    assert n == 900 and round(100 * po, 1) == 86.8 and round(kappa, 3) == 0.594
    assert round(100 * p1, 1) == 22.4 and round(100 * p2, 1) == 18.3
    return n, po, kappa


if __name__ == "__main__":
    main()
