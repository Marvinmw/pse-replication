#!/usr/bin/env python3
"""Step 2: execute extracted jobs against their tests. Standard library only.

Run this ONLY inside an isolated environment (see the root README section on test outcomes): no network, no read
access to user files or credentials, an empty environment, and a scratch directory as the only
writable location. The jobs contain model-generated code.

Execution follows the original analyses:

  humaneval  each completion runs in its own Python process as `code + "\\n\\n" + test`
             through a wrapper that sets CPU time 2 s and at most 8 processes, with a 3 s
             timeout; it passes when the process exits with status 0. The original wrapper
             also set a 512 MB address-space limit; macOS does not support that limit.
  mbpp       the completions of a cell run in one helper process; each is executed in a
             forked child as `code + "\\n\\n" + asserts` with a 4 s alarm and passes when the
             child exits with status 0.

Output: <out>/<name>.bits  one line per job: "<id> <0|1>"

Usage (inside the sandbox): python3 -I run_isolated.py --kind humaneval|mbpp --jobs <dir> \
    --name <name> --out <dir> --tmp <dir> [--workers 8]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

WRAPPER = r'''
import os, sys, resource
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
for lim, val in ((resource.RLIMIT_AS, 512 * 1024 * 1024), (resource.RLIMIT_CPU, 2), (resource.RLIMIT_NPROC, 8)):
    try:
        resource.setrlimit(lim, (val, val))
    except (OSError, ValueError):
        pass
for module in ['subprocess', 'shutil', 'socket', 'urllib', 'requests']:
    if module in sys.modules:
        sys.modules[module] = None
with open(sys.argv[1], "r") as f:
    exec(f.read())
'''

MBPP_CELL = r'''
import json, sys, os, signal
def one(src):
    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(4)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1); os.dup2(devnull, 2)
            exec(src, {"__name__": "__main__"})
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, st = os.waitpid(pid, 0)
    return 1 if (os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0) else 0
d = json.load(open(sys.argv[1]))
sys.stdout.write("".join(str(one(c + chr(10) + chr(10) + d["asserts"])) for c in d["codes"]) + chr(10))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("humaneval", "mbpp"), required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tests = json.load(open(os.path.join(a.jobs, a.name + ".tests.json")))
    jobs = [json.loads(line) for line in open(os.path.join(a.jobs, a.name + ".jobs.jsonl"))]
    py = sys.executable
    wrapper = os.path.join(a.tmp, "wrapper.py")
    open(wrapper, "w").write(WRAPPER)
    cell_runner = os.path.join(a.tmp, "mbpp_cell.py")
    open(cell_runner, "w").write(MBPP_CELL)

    def run_humaneval(j):
        fd, path = tempfile.mkstemp(suffix=".py", dir=a.tmp)
        with os.fdopen(fd, "w") as f:
            f.write(j["code"] + "\n\n" + tests[j["test"]])
        try:
            p = subprocess.run([py, wrapper, path], capture_output=True, timeout=3, cwd=a.tmp)
            ok = p.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        finally:
            os.unlink(path)
        return j["id"], int(ok)

    def run_mbpp(group):
        fd, path = tempfile.mkstemp(suffix=".json", dir=a.tmp)
        with os.fdopen(fd, "w") as f:
            json.dump({"codes": [j["code"] for j in group], "asserts": tests[group[0]["test"]]}, f)
        try:
            p = subprocess.run([py, cell_runner, path], capture_output=True, text=True,
                               timeout=8 + 4 * len(group), cwd=a.tmp)
            bits = (p.stdout or "").strip().splitlines()
            bits = bits[-1] if bits else ""
        except subprocess.TimeoutExpired:
            bits = ""
        finally:
            os.unlink(path)
        return [(j["id"], 1 if i < len(bits) and bits[i] == "1" else 0) for i, j in enumerate(group)]

    out = open(os.path.join(a.out, a.name + ".bits"), "w")
    done = 0
    with ThreadPoolExecutor(a.workers) as pool:
        if a.kind == "humaneval":
            results = pool.map(run_humaneval, jobs)
            for i, ok in results:
                out.write(f"{i} {ok}\n")
                done += 1
                if done % 20000 == 0:
                    print(f"{a.name}: {done:,}/{len(jobs):,}", flush=True)
        else:
            by_task = {}
            for j in jobs:
                by_task.setdefault(j["test"], []).append(j)
            groups = [g[i:i + 16] for g in by_task.values() for i in range(0, len(g), 16)]
            for res in pool.map(run_mbpp, groups):
                for i, ok in res:
                    out.write(f"{i} {ok}\n")
                done += 1
    out.close()
    print(f"{a.name}: {len(jobs):,} jobs executed", flush=True)


if __name__ == "__main__":
    main()
