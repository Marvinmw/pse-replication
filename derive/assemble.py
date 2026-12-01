#!/usr/bin/env python3
"""Step 3: join the executed outcomes to the completion rows and write the distributed arrays.

  python derive/assemble.py --meta <dir>/<name>.meta.npz --bits <iso>/out/<name>.bits --out <file>.npz [--keep-lp]

The output holds, per completion: task, level (0 = original prompt), rec (generation record of
that task and level, in file order), sample (completion index), passed, and with --keep-lp the
mean token log-probability lp_mean. No completion text is written.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--bits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-lp", action="store_true")
    a = ap.parse_args()
    z = np.load(a.meta)
    bits = {}
    for line in open(a.bits):
        i, b = line.split()
        bits[int(i)] = int(b)
    job = z["job"]
    need = set(job[job >= 0].tolist())
    missing = need - set(bits)
    if missing:
        raise SystemExit(f"{len(missing)} jobs have no outcome")
    passed = np.array([bits[j] if j >= 0 else 0 for j in job.tolist()], dtype=np.int8)
    out = {k: z[k] for k in ("task", "level", "rec", "sample")}
    out["passed"] = passed
    if a.keep_lp:
        out["lp_mean"] = z["lp_mean"]
    np.savez_compressed(a.out, **out)
    print(f"{a.out}: {len(passed):,} completions, pass rate {passed.mean():.4f}")


if __name__ == "__main__":
    main()
