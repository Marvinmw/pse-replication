#!/usr/bin/env python3
"""Model identifiers, architecture families, and score corrections for the 23-model analysis."""

# key -> (显示名, 参数量B, 家族, 血统, serving 格式, 抽取路径)
MODELS = {
    # ---- Llama 架构 (6) ----
    "codellama7b":                  ("CodeLlama-7b",         6.74, "Llama",     "native",    "completion", "std"),
    "codellama13b":                 ("CodeLlama-13b",       13.0,  "Llama",     "native",    "completion", "std"),
    "codellama_34b":                ("CodeLlama-34b",       33.7,  "Llama",     "native",    "completion", "std"),
    "llama3_1_8b":                  ("LLama3.1-8b",          8.03, "Llama",     "native",    "completion", "std"),
    "pythoncode":                   ("Python-Code-13b",     13.0,  "Llama",     "native",    "completion", "std"),
    "deepseek_r1_distill_llama8b":  ("R1-Distill-Llama-8b",  8.03, "Llama",     "distilled", "completion", "std"),
    # ---- Qwen 架构 (9) ----
    "deepseek_r1_distill_qwen1_5b": ("R1-Distill-Qwen-1.5b", 1.78, "Qwen",      "distilled", "completion", "std"),
    "deepseek_r1_distill_qwen7b":   ("R1-Distill-Qwen-7b",   7.62, "Qwen",      "distilled", "completion", "std"),
    "deepseek_r1_distill_qwen14b":  ("R1-Distill-Qwen-14b", 14.8,  "Qwen",      "distilled", "completion", "std"),
    "deepseek_r1_distill_qwen_32b": ("R1-Distill-Qwen-32b", 32.8,  "Qwen",      "distilled", "completion", "std"),
    "qwen2_5_coder_0_5b":           ("Qwen2.5-Coder-0.5b",   0.49, "Qwen",      "native",    "completion", "std"),
    "qwen2_5_coder_7b":             ("Qwen2.5-Coder-7b",     7.62, "Qwen",      "native",    "completion", "std"),
    "qwen2_5_coder_14b":            ("Qwen2.5-Coder-14b",   14.7,  "Qwen",      "native",    "completion", "std"),
    "qwen2_5_coder_32b":            ("Qwen2.5-Coder-32b",   32.8,  "Qwen",      "native",    "completion", "std"),
    "codeqwen1_5_7b":               ("CodeQwen1.5-7b",       7.25, "Qwen",      "native",    "completion", "std+tok"),
    # ---- DeepSeek 架构 (3) ----
    "deepseek_coder_6_7b":          ("DS-Coder-6.7b",        6.74, "DeepSeek",  "native",    "completion", "std"),
    "deepseek_coder_33b":           ("DS-Coder-33b",        33.3,  "DeepSeek",  "native",    "completion", "std"),
    "deepseek_coder_v2_lite":       ("DS-Coder-V2-Lite",    15.7,  "DeepSeek",  "native",    "completion", "std"),
    # ---- Granite (4) ----
    "granite_3b":                   ("Granite-3b-Code",      3.48, "Granite",   "native",    "chat",       "std"),
    "granite_8b":                   ("Granite-8b-Code",      8.05, "Granite",   "native",    "chat",       "std"),
    "granite_20b":                  ("Granite-20b-Code",    20.1,  "Granite",   "native",    "chat",       "std"),
    "granite_34b":                  ("Granite-34b-Code",    33.7,  "Granite",   "native",    "chat",       "fence"),
    # ---- OpenCoder (2) ----
    "opencoder_1_5b":               ("OpenCoder-1.5b",       1.9,  "OpenCoder", "native",    "completion", "std"),
    "opencoder_8b":                 ("OpenCoder-8b",         7.77, "OpenCoder", "native",    "completion", "std"),
    # ---- Yi (2) ----
    "yi_coder_1_5b":                ("Yi-Coder-1.5b",        1.48, "Yi",        "native",    "completion", "std"),
    "yi_coder_9b":                  ("Yi-Coder-9b",          8.83, "Yi",        "native",    "completion", "std"),
    # ---- StarCoder2 (1) ----
    "starcoder2_15b":               ("StarCoder2-15b-Inst", 16.0,  "StarCoder2", "native",   "chat",       "fence"),
    # ---- Mistral (1) ----
    "devstral_small":               ("Devstral-Small",      23.6,  "Mistral",   "native",    "completion", "std"),
}

# 2026-10-27:R1-Distill 系列排除。补全模式 + 512 token 上限下,改写后的 prompt 使其转入思维链,
# 代码在预算内写不出来;其公开 HumanEval Pass@1 亦不可核。
ALL_MODELS = dict(MODELS)
EXCLUDED = {k for k in ALL_MODELS if "distill" in k}
MODELS = {k: v for k, v in ALL_MODELS.items() if k not in EXCLUDED}


def excluded(name):
    """任何形式的模型名(键、显示名、文件名)是否属于被排除的 R1-Distill 系列。"""
    return "distill" in str(name).lower()


# pseplus 导出名 -> 规范键
PSEPLUS_TO_KEY = {
    "granite_3b_chat": "granite_3b", "granite_8b_chat": "granite_8b",
    "granite_20b_chat": "granite_20b", "granite_34b_chat": "granite_34b",
    "opencoder_1_5b": "opencoder_1_5b", "opencoder_8b": "opencoder_8b",
    "yi_coder_1_5b": "yi_coder_1_5b", "yi_coder_9b": "yi_coder_9b",
    "qwen2_5_coder_0_5b": "qwen2_5_coder_0_5b", "qwen2_5_coder_14b": "qwen2_5_coder_14b",
    "qwen2_5_coder_32b": "qwen2_5_coder_32b", "codeqwen_fixedtok": "codeqwen1_5_7b",
    "starcoder2_15b_chat": "starcoder2_15b", "devstral_small_2507": "devstral_small",
}

NAME = {k: v[0] for k, v in MODELS.items()}
PARAMS = {k: v[1] for k, v in MODELS.items()}
FAMILY = {k: v[2] for k, v in MODELS.items()}
LINEAGE = {k: v[3] for k, v in MODELS.items()}
FORMAT = {k: v[4] for k, v in MODELS.items()}
EXTRACT = {k: v[5] for k, v in MODELS.items()}

FAMILIES = sorted(set(FAMILY.values()))


def counts():
    from collections import Counter
    return Counter(FAMILY.values())


if __name__ == "__main__":
    c = counts()
    print("模型数 %d,家族数 %d" % (len(MODELS), len(FAMILIES)))
    for f in sorted(c, key=lambda x: -c[x]):
        print("  %-11s %d" % (f, c[f]))
    assert len(MODELS) == 23, "必须是 23 个模型(28 减 R1-Distill 5 个)"
    assert len(FAMILIES) == 8, "论文写 eight families,这里必须是 8"
    # 与 family_moderation_rerun.py 的分组数对齐
    expect = {"Llama": 5, "Qwen": 5, "DeepSeek": 3, "Granite": 4,
              "OpenCoder": 2, "Yi": 2, "StarCoder2": 1, "Mistral": 1}
    assert dict(c) == expect, "与 RQ2 家族检验的分组数不一致: %s" % dict(c)
    print("\n与 family_moderation_rerun.py 的分组数一致。")


# ---------------------------------------------------------------------------
# 发布值更正(2026-11-28)
# Python-Code-13B 的 summary 里 pse_plus_auc_e = 0.6063、one_shot_auc_e = 0.476 无法由其
# 逐题 / 逐样本记录复现。pythoncode_recompute.py 从生成文件(逐 token logprob)与评测文件
# (逐样本通过结果)按 raw_output 原文连接重建,同一方法在 DS-Coder-6.7B 上复现发布值到 1e-5。
# 凡读 global_metrics 的分析都应经过 corrected(),不要直接用 summary 里的这两个字段。
# ---------------------------------------------------------------------------
def _load_corrections():
    import json as _json
    import os as _os
    p = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                      "results", "softexec_value", "pythoncode_recompute.json")
    if not _os.path.exists(p):
        return {}
    r = _json.load(open(p, encoding="utf-8"))
    return {"pythoncode": {"pse_plus_auc_e": r["pse_sum_abs_first"]["auc_e"],
                           "one_shot_auc_e": r["pselight_binary_pool_first"]["auc_e"]}}


AUC_CORRECTIONS = _load_corrections()


def corrected(key, g):
    """返回 global_metrics 的副本,对 AUC_CORRECTIONS 里的模型替换已知有误的发布值。"""
    fix = AUC_CORRECTIONS.get(PSEPLUS_TO_KEY.get(key, key)) or AUC_CORRECTIONS.get(key)
    if not fix:
        return g
    g = dict(g)
    g.update(fix)
    return g
