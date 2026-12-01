
from typing import List, Dict

def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    # 边界
    if k <= 0 or n <= 0 or c <= 0:
        return 0.0
    if k > n:
        k = n
    # 若失败样本不足以填满 k 次抽取，则必过
    if n - c < k:
        return 1.0

    # 全失败概率（乘积式，O(k)，数值稳定）
    prob_all_fail = 1.0
    for i in range(k):
        prob_all_fail *= (n - c - i) / (n - i)

    result = 1.0 - prob_all_fail
    # 裁剪到 [0,1]
    return max(0.0, min(1.0, result))


def compute_pass_at_k_single_problem(pass_results: List[bool],
                                     k_values: List[int] = [1, 3, 5]) -> Dict[str, float]:
    n_total = len(pass_results)
    n_pass = sum(pass_results)
    return {f"pass_at_{k}": estimate_pass_at_k(n_total, n_pass, k) for k in k_values}


def compute_pass_at_k_dataset(all_problems_pass_results: List[List[bool]],
                              k_values: List[int] = [1, 3, 5]) -> Dict[str, float]:
    if not all_problems_pass_results:
        return {f"pass_at_{k}": 0.0 for k in k_values}

    out: Dict[str, float] = {}
    for k in k_values:
        scores = []
        for pr in all_problems_pass_results:
            if not pr:  # 跳空题
                continue
            scores.append(estimate_pass_at_k(len(pr), sum(pr), k))
        out[f"pass_at_{k}"] = (sum(scores) / len(scores)) if scores else 0.0
    return out


def validate_pass_at_k_monotonicity(pass_at_k_results: Dict[str, float]) -> bool:
    # 自动识别所有 pass_at_{k}，按 k 排序检查非降
    items = []
    for k_str, v in pass_at_k_results.items():
        if k_str.startswith("pass_at_"):
            try:
                k = int(k_str.split("_")[-1])
                items.append((k, v))
            except ValueError:
                pass
    items.sort(key=lambda x: x[0])
    return all(items[i][1] <= items[i+1][1] for i in range(len(items)-1))
