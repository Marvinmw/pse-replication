# PSE and PSELight replication materials

Replication materials for *How You Ask Matters: Quantifying Prompt Stability in Code LLMs across Emotion and Personality Variations* by Wei Ma, Junjie Shi, Yixiao Yang, Huijie Yang, Jingquan Ge, Xiaofei Xie, and Lingxiao Jiang.

The package recomputes the paper's main quantitative results from stored records: completion-level outcome arrays, per-model evaluation summaries, audit annotations and the rewrite (variant) pools. After the dependencies are installed, the analyses run offline on a CPU. No model inference, GPU or API key is needed. Completion text, decoding configurations and model weights are not included, so generation itself cannot be rerun from this repository. Results that are read from saved files rather than recomputed are listed in [Saved results and missing inputs](#saved-results-and-missing-inputs).

## Reproduce

Clone the repository and use Python 3.11:

    git clone https://github.com/Marvinmw/pse-replication.git
    cd pse-replication
    python3 -m venv .venv
    . .venv/bin/activate
    python3 -m pip install -r requirements.txt
    ./reproduce.sh

The full run takes about 13 minutes on a laptop CPU. For a shorter run, `./reproduce.sh --quick` skips the Table 5 power simulation. The script uses `python3` unless the `PYTHON` environment variable names another interpreter. The figure comparison needs `pdftoppm` (poppler) and is skipped without it. Each step writes its output under `reproduced/` and its log under `reproduced/logs/`; a failing step stops the run and names its log. The steps can also be run one at a time with the commands listed in `reproduce.sh`.

The last step, `compare_with_paper.py`, prints each reported value next to the value from this run, saves the table as `reproduced/compare_with_paper.txt`, and exits with an error if any recomputed value, rounded as in the paper, differs from it. It checks 71 recomputed rows (69 with `--quick`). Most are values reported in the paper or the response letter; a few check that saved files read by the figure and summary scripts equal this run's recomputation, and two check values stated in this README. The location column points to the relevant paper section, figure, table or reviewer response. Three further rows display saved results without testing them. The main results outside these rows are described under [Saved results and missing inputs](#saved-results-and-missing-inputs).

`requirements.txt` pins the versions with which every checked value was reproduced. The style-recovery checks depend on the scikit-learn version: with scikit-learn 1.9.1 (NumPy 2.4.6, joblib 1.6.0, threadpoolctl 3.8.0), six of their comparison rows differ in the second or third decimal. They cover the emotion and personality accuracies, three Cliff's δ contrasts (frustrated–excited, stressed–confident, stressed–calm), the intended-label probability and Jonckheere–Terpstra z at the medium level for emotion and for personality, and the per-template personality recall.

## Data sources

`compare_with_paper.py` labels every row with its source:

| Label | Input | Recomputed in this run |
| --- | --- | --- |
| `data` | Completion-level arrays: the 23 HumanEval models (`uniform_scoring/cells/`), the second-rewriter run (`rewriter_b/cells/`) and MBPP (`mbpp/cells/`); audit labels (`uniform_scoring/audit_flags.json`, `analysis/results/semantic_audit_full/`); the HumanEval variant pool (`data/variants/`) | Yes |
| `summary` | Per-model evaluation summaries (`evaluation_summaries/`), the inputs to Table 3, Table 6 and the figures | Yes |
| `saved` | Saved analysis results (`analysis/results/`) | No; displayed only |

## Measures

HumanEval has 164 tasks and 14,750 rewrites at three rewrite levels d ∈ {0.1, 0.2, 0.3}. Each original prompt and each rewrite has 16 completions. The scripts score a prompt in one of two ways:

- **Pass rate**: the mean test outcome of the 16 completions.
- **Sequence-weighted (PSE) score**: the test outcomes weighted by the softmax of each completion's total sequence log-probability across the 16 completions.

The elasticity E(d) at level d is 1 minus the mean over tasks of the absolute deviation between each rewrite's score and the original prompt's score; deviations are averaged first within a task, then over the tasks that have rewrites at all three levels. PSELight compares the task's mean pass rate over its rewrites at level d with the original pass rate, 1 − |mean rewrite pass rate − original pass rate|. Both are summarized by

    AUC-E = (E(0.1) + 4·E(0.2) + E(0.3)) / 9

which is Simpson's rule for (1/0.3) times the integral of E(d) over d from 0.1 to 0.3. AUC-E is at most 2/3, reached by a model whose correctness does not move at any level.

**Zero-sensitivity reference.** Each model's pass-rate AUC-E is compared with a simulation in which phrasing has no effect: pass rates are drawn as Binomial(16, θ)/16 with the number of rewrites per task and level of the analysed set, under three estimators of θ (the original prompt, the rewrites, both pooled), 200 repetitions each (`uniform_scoring/recompute.py`, seed 20261129). A model is sensitive when its AUC-E lies below the 2.5th percentile of all three simulations. Its margin is the smallest of the three simulated means minus its AUC-E.

## Recomputed results

### Headline results under one scoring rule (`data`)

`uniform_scoring/recompute.py` scores all 23 models from their completion-level arrays in the same way: Pass@1 is the mean pass rate of the original prompts, and AUC-E uses sequence-weighted scores. `uniform_scoring/headline.py` checks three results:

1. **The estimated rank correlation between accuracy and stability is close to zero**: Spearman ρ = −0.037 between Pass@1 and AUC-E (permutation p = 0.87, bootstrap 95% CI −0.45 to +0.49), 23 models, all 14,750 rewrites.
2. **All 23 models are sensitive after filtering.** Excluding the rewrites the audit flags for specification change leaves 11,402 of 14,750 rewrites and 163 of 164 tasks with rewrites at all three levels. On pass rates, every model lies below all three zero-sensitivity references; the smallest margin is 0.056, both with and without filtering.
3. **Rankings are similar before and after filtering**: Kendall τ = 0.905 between sequence-weighted AUC-E before and after filtering. The largest change in a model's AUC-E is 0.014.

The paper reports three tests in which all 23 models fall below their zero-sensitivity references. They use different scores:

| Result | Observed score | Rewrites | Script, output |
| --- | --- | --- | --- |
| Table 3 footnote, §5.2 | Table 3 AUC-E (model-specific scoring, below) | All 14,750 | `null_calibration.py`, `reproduced/null/` |
| §5.2, pass-rate check | Pass rates, per-rewrite deviations | All 14,750 | `recompute.py`, `reproduced/uniform.json` → `all` |
| §5.1, after filtering | Pass rates, per-rewrite deviations | 11,402 retained | `recompute.py`, `reproduced/uniform.json` → `old_spec_no` |

### Table 3 scoring (`summary`)

Table 3, Table 6 and Figures 1–3 use the per-model summaries. Fourteen models (starred in Table 3) use the first completion for original-prompt Pass@1 and length-normalized (geometric-mean) weights for SoftExec; the other nine use sequence weights. From these summaries the scripts recompute ρ = −0.050 (p = 0.82, CI −0.47 to +0.43), the quadrant counts, the model-specific margins (0.062 to 0.369, median 0.094), the cross-model zero-sensitivity correlations, the solved-task analysis in which the same completions select and score the tasks (+0.366, −0.620), the comparability bands (20 of 22 models and 120 pairs; 16 models and 107 pairs), the family test (H = 2.972), PSE against PSELight (ρ = 0.923, r = 0.993) and the Table 5 power analysis. The power simulation prints 84% for a true correlation of 0.6 with 23 models; the stored value 0.845 is reported as 85%.

`comparability_pairs.py`, `family_moderation_rerun.py`, `rq1_power.py` and `make_figures_23.py` read the saved `metric_confound.json` and `rq1_consistent.json`; `compare_with_paper.py` checks that this run reproduces the fields they use.

**Python-Code-13B.** For Table 3 and the summary-based analyses, `canonical_families.py` uses the corrected AUC-E of 0.530 stored in `analysis/results/softexec_value/pythoncode_recompute.json`, a recomputation from per-token completion records that are not in this repository; the Table 3 computation reads that saved value. Independently, `uniform_scoring/recompute.py` scores the model from its completion-level array with sequence weights, the scoring Table 3 uses for this model, and obtains 0.52999, which also rounds to 0.530. Table 3 retains the saved correction.

### Item-level evidence (`data`)

`evidence/verify_evidence.py` recomputes four results and stops with an error if any differs from the paper:

| Check | Records | Paper value |
| --- | --- | --- |
| Injected specification changes | `evidence/injected_controls/controls_90.jsonl`: original and corrupted docstring with both annotators' verdicts | Both annotators detect all 90 |
| Temperature scaling, 8 models | `uniform_scoring/cells/` | Mean calibration error 0.383 → 0.080, temperatures 3.54–20.0, ranking unchanged |
| Codestral-22B exclusion | `evidence/codestral/codestral_summary.json`, per-task pass rates by level | 0.068 on original prompts, 0.65–0.67 on rewrites |
| Double annotation, 900 rewrites | `analysis/results/semantic_audit_full/` and `semantic_audit_irr/` | 86.8% agreement, Cohen's κ = 0.594, flag rates 22.4% and 18.3% |

**Matching rule for the 900 double-labeled rewrites** (`evidence/double_annotation/check_double_annotation.py`). The first annotator, GPT-4.1-mini, labeled the full pool (`semantic_audit_full/annotations_full.jsonl`, 14,750 real records); the second, DeepSeek-Chat, labeled a sample (`semantic_audit_irr/annotations_full.jsonl`, 907 real records). In each file, keep the records with `kind == "real"` and key each record by its full rewrite text (`variant_code`), not by rewrite level. Count each text once by keeping its first record, then take the intersection of the two key sets. A rewrite is flagged when `result.spec_change == "YES"`. This gives 900 rewrites, 86.78% agreement, Cohen's κ = 0.5938, and flag rates of 22.44% (GPT-4.1-mini) and 18.33% (DeepSeek-Chat). The second file has 907 real records because 7 rewrite texts occur at two levels; matching on (level, text) gives 907 pairs and does not reproduce the reported values.

Details of the other checks:
- The 90 injected controls were judged under the initial single-verdict rubric (specification changed or not). The two-question rubric used for the full pool did not re-judge them; its 160 presentation-only controls are checked by `compare_with_paper.py` (1 of 160 flagged).
- The temperature search covers T in [0.05, 20]. The three CodeLlama models reach the upper limit of 20. A completion with a token log-probability of −inf is kept with confidence 0.
- The Codestral record has no original-prompt result for tasks 75 and 129. The reported 0.068 divides the sum over the 162 recorded tasks by 164; the mean over those 162 tasks is 0.0687.
- The count of 47 Codestral baseline outputs without code among 48 inspected cannot be checked: the inspection recorded the counts but not which outputs were inspected.

### 50-item reader check

For 50 rewrites sampled across levels, one author and two LLM readers (ChatGPT and Claude) judged whether each rewrite still asks for the same function as the original. `uniform_scoring/verify.py` recomputes the final-label agreement on 43 of 50 rewrites from the pairwise agreements in `uniform_scoring/reader_agreement.json`: with three binary labels, every non-unanimous item contributes exactly two disagreeing pairs.

The 43/50 count uses the three readers’ final judgments, including ChatGPT’s revised labels. It measures agreement in the sampled rewrites. The repository provides the aggregate comparisons used to derive the count. Individual reader labels are unavailable here.

### Style recovery (`data`)

`manipulation_check.py`, `manipulation_check_v2.py` and `arousal_check.py` train TF–IDF logistic-regression classifiers on the docstrings of the HumanEval rewrites, with five folds grouped by original prompt. They recompute the emotion and personality accuracies (0.349 and 0.619), the valence and arousal orderings (ρ = 0.762 and 0.548), the Cliff's δ contrasts, the per-template personality recall, and the probability of the intended label by level (Jonckheere–Terpstra z = 15.44 and 10.28).

### Emotion groups, RQ4 (`data`)

`emotion_groups/recompute_rq4.py` recomputes Section 5.5 from the completion-level arrays of the eight models with per-sample log-probabilities. Each rewrite's emotion label comes from the variant pool, matched by task, level and rewrite position; the original prompt is the neutral reference. Confidence is the geometric mean of the token probabilities, exp(total log-probability / token count). It reproduces correctness on the original prompts (0.594) and the negative–calm group (0.471), the other three groups (0.535–0.564), the paired Wilcoxon tests, mean confidence (0.91–0.93), model-level calibration error (0.239–0.609) and the correlation of correctness with calibration error (r = −0.988). The per-model values equal the saved `rq4_quadrants.json` used for Figure 3b.

### Second rewriter (`data`)

`rewriter_b/recompute_rewriter_b.py` compares Qwen2.5-Coder-7B on the main variant set (rewriter DeepSeek-Chat) and the second set (rewriter GPT-4.1-mini, `data/variants_gptB/`). Completions are weighted by the geometric mean of their token probabilities, normalized within a prompt, and each rewrite's deviation from the original is taken before averaging. It reproduces the original-prompt Pass@1 of the two runs (0.820 and 0.828) and AUC-E 0.439 and 0.357 (to four decimals, 0.4391 and 0.3573 in the original analysis, 0.4392 and 0.3573 here). The second-rewriter run also evaluated DeepSeek-Coder-6.7B and CodeLlama-7B; their outputs in that run contained decoding artifacts and malformed indentation even on the unchanged original prompts, so their original-prompt pass rates differ between runs and they are not included.

### MBPP (`data`)

`mbpp/recompute_mbpp.py` recomputes Section 5.6 for the five models on the 89 evaluated problems (indices 0–88 of the 100-problem candidate pool in `data/variants/mbpp_assert_variants.json`), with up to ten rewrites per task at each level. Scores use pass rates with per-rewrite deviations. It reproduces the Pass@1 range (0.180 to 0.697), the always-failed decomposition for each model, the correlations (−0.872, −0.600, +0.200) and the pooled zero-sensitivity references (−0.176, +0.410). For DeepSeek-Coder-6.7B, the re-executed records differ from the archived all-task AUC-E by less than 10⁻⁵. The values agree at the precision reported in the paper.

### How the test outcomes were obtained

The MBPP and second-rewriter arrays contain outcomes from re-executing archived completions against the original tests. `derive/extract_jobs.py` applies the original code extractors and records the second rewriter’s mean token log-probabilities. `derive/run_isolated.py` runs each distinct extracted-code and test pair once in an isolated environment. `derive/assemble.py` joins the outcomes back to the completions. The archived generation records required by these scripts are unavailable here.

| Setting | Second-rewriter HumanEval | MBPP |
| --- | --- | --- |
| Test program | Extracted code followed by the original tests | Extracted code followed by the original assertions |
| Isolation | Separate Python process for each pair | Helper process, with each pair run in a separate child |
| Execution limits | 2 s CPU time, 3 s timeout, up to 8 processes | 4 s per completion |
| Passing outcome | Exit status 0 | Exit status 0. An unextractable function fails. |

Execution used a restricted environment without network or access to local project or home directories. The original HumanEval wrapper also set a 512 MB address-space limit, which macOS could not apply during re-execution. Outcomes can differ for completions near a time or memory limit. The archived and re-executed results agree at the precision reported in the paper.

### Figures

`reproduce.sh` redraws the five figure panels into `reproduced/figures/`, and `check_figures.py` compares them with the committed copies in `figures/` by rendering both at 300 dpi with `pdftoppm`. The comparison uses rendered pixels because the PDF bytes differ between runs (creation date, encoding of embedded font subsets). The panels draw on recomputed inputs (`rq1_consistent.json`; the summaries' elasticity curves; `pass_drop.json` and `rq4_quadrants.json`, both checked against this run by `compare_with_paper.py`) and on saved results (`comparability.json` for the hollow markers in Figure 1, `softexec_value.json` for Figure 3a). Figure 2a uses the summary baseline of 0.2839 for Python-Code-13B; matching completions to test outcomes gives 0.2847, and the plotted values agree at two decimals.

## Saved results and missing inputs

The results below are documented by saved files under `analysis/results/`; no step of `reproduce.sh` recomputes them. `compare_with_paper.py` displays three of them as `saved` rows: the split-half solved-task analysis, the HumanEval generation cost and the Table 7 weight sweep.

### Inputs included, no recomputation script

The repository holds data that could serve as input for these results, but no script here recomputes them, and the reported values have not been checked against those data.

| Result | Saved file | Included data | Open point |
| --- | --- | --- | --- |
| Split-half solved-task analysis (+0.330 against +0.888; −0.054 against +0.680) | `solvable_split/` | Completion index and outcome per completion in `uniform_scoring/cells/` | The original script drew the two halves by a seeded random permutation of each task's completions; that script is not included |
| Within-level dispersion and worst-variant correctness (§5.4) | `dispersion_baselines/` | Per-rewrite outcomes for 23 models in `uniform_scoring/cells/` | The reported analysis used per-variant records of 22 models |
| Interface check (55 rewrites without the definition line, 0.373%) | `invariance_humaneval/invariance.json` | Original prompts and rewrites in `data/variants/humaneval_variants.json` | The check script is not included |
| 22-model filtering check (Kendall τ = 0.948; shifts −0.011 to +0.013) | `driftfree/` | Audit labels; per-rewrite outcomes in `uniform_scoring/cells/` | The reported check used per-variant records of 22 models |
| Python-Code-13B correction used by Table 3 (AUC-E 0.530) | `softexec_value/pythoncode_recompute.json` | `uniform_scoring/cells/pythoncode.npz` | See [Table 3 scoring](#table-3-scoring-summary) |

### Inputs not in this repository

| Result | Saved file | Missing input |
| --- | --- | --- |
| Weight sweep and gap decomposition (Table 7; 0.0175 and 0.0115) | `softexec_value/softexec_value.json` | Per-token log-probabilities for the weakest-token weight; the arrays store only the total log-probability and token count of each completion |
| R1-Distill output diagnostics (Table 4) | `r1_distill_truncation/scan.json` | Completion text of the excluded R1-Distill checkpoints |
| Generation cost (1,251.2 GPU-hours; 1,141.0 for HumanEval), single-prompt generation times (10.8 s and 2.0 s for 16 completions) and the 44.8 GPU-hours for the full HumanEval suite with DeepSeek-Coder-33B | `compute_cost/compute_cost_23.json` | Per-record generation times |
| Pairwise agreement (0.86–0.98) and Gwet's AC1 (0.83–0.98) among the three readers of the 50-item check | Aggregates in `uniform_scoring/reader_agreement.json` | Item-level reader labels |

### Other values not checked

Values that are neither recomputed nor displayed by `compare_with_paper.py` also include the Table 6 lightest-level range (0.363–0.851, 17 of 23 models, 0.768–0.812 for the four smallest models), the parameter-count correlation under Table 3 scoring (ρ = −0.157), and the largest per-model spread across levels (0.080).

No step of `reproduce.sh` needs the completion text or the per-model decoding configurations (including output token limits): the recomputed analyses start from the outcome arrays, the model summaries, the audit labels and the variant pools.

## Contents

| Location | Contents |
| --- | --- |
| `reproduce.sh`, `compare_with_paper.py`, `requirements.txt` | Entry point, comparison with the paper, dependencies |
| `uniform_scoring/` | Completion-level arrays (`cells/`, one file per model; for each completion: task, level, rewrite position, completion index, test outcome, total log-probability and token count), audit labels, reader-check aggregates, uniform-scoring scripts |
| `emotion_groups/`, `rewriter_b/`, `mbpp/` | RQ4, second-rewriter and MBPP recomputation; per-completion arrays (task, level, rewrite record, completion index, test outcome; mean token log-probability for the second rewriter) |
| `derive/` | Scripts that derive second-rewriter and MBPP test outcomes from archived completions |
| `check_figures.py` | Rendered comparison of redrawn and committed figures |
| `evidence/` | Item-level records and checks for the injected controls, temperature scaling, Codestral exclusion and double annotation |
| `src/` | Prompt templates, variant construction, scoring and answer extraction |
| `data/variants/` | HumanEval variant pool and tests; MBPP candidate pool (100 problems) and tests |
| `data/variants_gptB/` | Second HumanEval variant pool, generated with GPT-4.1-mini |
| `evaluation_summaries/` | Evaluation summaries for the 23 HumanEval models |
| `analysis/scripts/` | Analysis and figure scripts |
| `analysis/results/` | Saved analysis results, including the audit annotations |
| `figures/` | Figure panels (output of `make_figures_23.py`) |

## Benchmark attribution

HumanEval (Chen et al., 2021) is from [OpenAI](https://github.com/openai/human-eval). The original tasks and tests are covered by the MIT notice in `HumanEval-MIT.txt`. This repository adds stylistic rewrites.

MBPP (Austin et al., 2021) is from [Google Research](https://huggingface.co/datasets/google-research-datasets/mbpp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository pairs task descriptions with their assertions and adds stylistic rewrites.

These upstream licenses apply to their respective benchmark materials. This repository grants no additional license over the authors' original materials.
