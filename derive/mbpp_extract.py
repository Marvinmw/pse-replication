"""Code extraction for MBPP completions, as used for the MBPP analysis.

MBPP prompts carry no function signature, so the model writes the whole function. The
extractor returns a standalone snippet that defines the function(s) named in the assertions:
fenced code blocks first, then the text from the first top-level def/import, then the whole
output; if none parses, the longest parsing prefix that defines a target name.
"""
from __future__ import annotations

import ast
import re

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.S | re.I)


def target_names(asserts: str):
    """从断言块里读出被测函数名。断言定义了接口,所以它就是权威来源。"""
    return sorted({m.group(1) for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", asserts)}
                  - {"assert", "abs", "len", "set", "sorted", "round", "int", "str",
                     "float", "list", "tuple", "dict", "max", "min", "sum", "range"})


def _defines_any(src: str, names):
    try:
        tree = ast.parse(src)
    except (SyntaxError, IndentationError, ValueError, MemoryError):
        return False
    have = {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return bool(have & set(names))


def _longest_parsing_prefix(src: str, names):
    """逐行从尾部回退,取最长的「能解析且定义了目标函数」的前缀。

    为什么必须有这一步:模型的输出常常
      (a) 以一个未闭合的三引号开头 -- 它在闭合 prompt 里那段隐含的字符串;
      (b) 在 token 上限处被截断在语句中间。
    两者都会让整段 ast.parse 失败,即使中间那个函数定义本身完好。
    项目自己的 HumanEvalExtractor 也是这么做的(逐行回退找最大可解析块)。
    """
    lines = src.split("\n")
    for end in range(len(lines), 0, -1):
        cand = "\n".join(lines[:end]).rstrip()
        if cand and _defines_any(cand, names):
            return cand
    return None


def extract_mbpp(output: str, asserts: str):
    """返回一段可独立执行、且定义了断言所需函数的代码;取不到返回 None。"""
    names = target_names(asserts)
    if not names:
        return None
    cands = []
    # 1) 围栏里的代码块优先
    cands.extend(b for b in FENCE.findall(output) if b.strip())
    # 2) 从第一个顶格 def / import 开始 -- 跳过开头那个未闭合的三引号
    m = re.search(r"^(?:from |import |def )", output, re.M)
    if m:
        cands.append(output[m.start():])
    # 3) 整段输出兜底
    cands.append(output)
    for c in cands:
        c = c.rstrip()
        if _defines_any(c, names):
            return c
        # 直接解析失败时,回退取最长可解析前缀
        got = _longest_parsing_prefix(c, names)
        if got:
            return got
    return None


# ---------------------------------------------------------------------------
