#!/usr/bin/env bash
# Reproduce the reported analyses from the records in this repository.
#
#   ./reproduce.sh          all steps (about 13 minutes on a laptop CPU)
#   ./reproduce.sh --quick  skip the power simulation (Table 5, about 8 minutes)
#
# Outputs and logs go to reproduced/. The last step compares the outputs with the paper.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
S=analysis/scripts
OUT=reproduced
mkdir -p "$OUT/logs"
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

step() {
  name=$1; shift
  printf '== %-22s' "$name"
  start=$(date +%s)
  if "$@" > "$OUT/logs/$name.log" 2>&1; then
    printf ' ok   (%ss)\n' $(( $(date +%s) - start ))
  else
    printf ' FAILED, see %s\n' "$OUT/logs/$name.log"; exit 1
  fi
}

# 1. Completion-level records, one scoring rule for all 23 models
step verify        $PY uniform_scoring/verify.py
step uniform       $PY uniform_scoring/recompute.py --out "$OUT/uniform.json"
step headline      $PY uniform_scoring/headline.py "$OUT/uniform.json"
# 2. Item-level evidence: injected controls, temperature scaling, Codestral, double annotation
step evidence      $PY evidence/verify_evidence.py
# 3. Model summaries behind Table 3, Table 6 and the figures
step rq1_summary   $PY $S/rq1_consistent.py --root . --out "$OUT/rq1" --perm 20000 --boot 10000
step null          $PY $S/null_calibration.py --root . --out "$OUT/null" --reps 200
step metric        $PY $S/metric_confound.py --root . --out "$OUT/metric_confound"
step comparability $PY $S/comparability_pairs.py --root . --out "$OUT/comparability"
step family        $PY $S/family_moderation_rerun.py --out "$OUT/family"
[ $QUICK = 1 ] || step power $PY $S/rq1_power.py --out "$OUT/power"
# 4. Style recovery from the HumanEval variant pool
step manipulation  $PY $S/manipulation_check.py --out "$OUT/manipulation"
step manipulation2 $PY $S/manipulation_check_v2.py --root . --out "$OUT/manipulation"
step arousal       $PY $S/arousal_check.py --root . --out "$OUT/manipulation"
# 5. Emotion groups (RQ4), second rewriter and MBPP from completion-level outcomes
step rq4           $PY emotion_groups/recompute_rq4.py --out "$OUT/rq4.json"
step rewriter_b    $PY rewriter_b/recompute_rewriter_b.py --out "$OUT/rewriter_b.json"
step mbpp          $PY mbpp/recompute_mbpp.py --out "$OUT/mbpp.json"
# 6. Figures, redrawn into reproduced/figures/ and compared with the committed copies
step figures       env PSE_FIG_DIR="$OUT/figures" $PY $S/make_figures_23.py
step figure_check  $PY check_figures.py "$OUT/figures"
# 7. Comparison with the reported values
$PY compare_with_paper.py "$OUT" | tee "$OUT/compare_with_paper.txt"
