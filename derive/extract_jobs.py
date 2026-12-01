#!/usr/bin/env python3
"""Step 1 of deriving test outcomes from archived generation records (no code is executed here).

The archived generation records (completion text and token log-probabilities) are not part of
this repository. This script reads them, extracts the code of every completion with the
extractor used in the original analysis, and writes

  <jobs>/<name>.jobs.jsonl   one line per distinct (code, test) pair: {"id", "code", "test"}
                             (test = index into <jobs>/<name>.tests.json)
  <jobs>/<name>.tests.json   the test code, indexed by task
  <meta>/<name>.meta.npz     one row per completion: task, level, rec, sample, job, lp_mean

`rec` numbers the generation records of a task and level in file order; `sample` is the
completion index within a record (first 16). `job` indexes the jobs file (-1 when the MBPP
extractor finds no function, which counts as a failure). `lp_mean` is the mean token
log-probability of the completion over non-missing tokens (NaN when absent); it is the log of
the geometric-mean weight used for the second-rewriter comparison.

Step 2 (derive/run_isolated.py) executes the jobs inside an isolated sandbox; step 3
(derive/assemble.py) joins the outcomes back to the rows.

Usage
  python derive/extract_jobs.py --kind humaneval --gen <generation.jsonl[.zst]> --name rwA_qwen25c7b \
      --tests data/variants/humaneval_test_codes.json --jobs <iso>/jobs --meta <dir>
  python derive/extract_jobs.py --kind mbpp --gen <mbpp_model.jsonl> --name mbpp_qwen7b \
      --tests data/variants/mbpp_assert_test_codes.json --jobs <iso>/jobs --meta <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "derive"))
M = 16


def records(path):
    if str(path).endswith(".zst"):
        p = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE)
        stream = io.TextIOWrapper(p.stdout, encoding="utf-8", errors="replace")
    else:
        stream = open(path, encoding="utf-8", errors="replace")
    for line in stream:
        try:
            yield json.loads(line)
        except Exception:
            continue


def lp_mean(lp):
    if not lp:
        return np.nan
    try:
        v = [float(x) for x in lp if x is not None]
    except (TypeError, ValueError):
        return np.nan
    return float(np.mean(v)) if v else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("humaneval", "mbpp"), required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    tests = json.loads(Path(a.tests).read_text(encoding="utf-8"))
    if a.kind == "humaneval":
        from src.utils.code_extractor import HumanEvalExtractor
        ex = HumanEvalExtractor()
        extract = lambda out, prompt, task: ex.extract_code(out, prompt)  # noqa: E731
    else:
        from mbpp_extract import extract_mbpp
        extract = lambda out, prompt, task: extract_mbpp(out, tests[task]) or ""  # noqa: E731

    jobs, rows = {}, []
    nrec = defaultdict(int)
    for r in records(a.gen):
        task = r.get("prompt_index")
        if task is None or not isinstance(task, int) or task >= len(tests) or not tests[task]:
            continue
        outs = (r.get("raw_outputs") or [])[:M]
        if not outs:
            continue
        d = r.get("distance")
        level = 0 if d is None or float(d) == 0.0 else int(round(10 * float(d)))
        rec = nrec[task, level]
        nrec[task, level] += 1
        prompt = r.get("variant_prompt") or r.get("prompt")
        lps = r.get("log_probs") or []
        for s, o in enumerate(outs):
            code = extract(o, prompt, task)
            if a.kind == "mbpp" and not code.strip():
                job = -1
            else:
                h = hashlib.sha1(f"{task}\0{code}".encode("utf-8", "surrogatepass")).hexdigest()
                job = jobs.setdefault(h, (len(jobs), code, task))[0]
            rows.append((task, level, rec, s, job, lp_mean(lps[s]) if s < len(lps) else np.nan))

    Path(a.jobs).mkdir(parents=True, exist_ok=True)
    Path(a.meta).mkdir(parents=True, exist_ok=True)
    with open(Path(a.jobs) / f"{a.name}.jobs.jsonl", "w", encoding="utf-8") as fh:
        for i, code, task in sorted(jobs.values()):
            fh.write(json.dumps({"id": i, "code": code, "test": task}, ensure_ascii=False) + "\n")
    (Path(a.jobs) / f"{a.name}.tests.json").write_text(json.dumps(tests), encoding="utf-8")
    t = np.array(rows, dtype=float)
    np.savez_compressed(Path(a.meta) / f"{a.name}.meta.npz", task=t[:, 0].astype(np.int16),
                        level=t[:, 1].astype(np.int8), rec=t[:, 2].astype(np.int16),
                        sample=t[:, 3].astype(np.int8), job=t[:, 4].astype(np.int64), lp_mean=t[:, 5])
    print(f"{a.name}: {len(rows):,} completions, {len(jobs):,} distinct jobs, "
          f"{len(nrec):,} task-level cells, {sum(nrec.values()):,} records")


if __name__ == "__main__":
    main()
