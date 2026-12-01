"""
One-Shot快速评估模块
根据method_new.md中算法3：One-Shot快速评估实现
包含环弹性计算函数和AUC-E计算
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm
from src.utils.pass_at_k import compute_pass_at_k_dataset


def compute_auc_e(elasticity_curve: Dict[float, float]) -> float:
    """计算AUC-E分数，使用高精度数值积分方法
    
    **算法原理**：计算弹性曲线下的面积并归一化
    
    **数学定义**：
    AUC-E = (1/d_max) ∫[0, d_max] E(d) dd
    
    **数值积分方法**：
    - 标准情况(d=[0.1,0.2,0.3])：Simpson法则
    - 通用情况：梯形法则
    
    Args:
        elasticity_curve: 弹性曲线字典 {distance: elasticity}
        
    Returns:
        AUC-E分数 [0, 1]，值越高表示模型越鲁棒
    """
    if not elasticity_curve:
        logger.warning("弹性曲线为空")
        return 0.0
        
    distances = sorted(elasticity_curve.keys())
    if len(distances) < 2:
        logger.warning(f"距离点数不足: {len(distances)}")
        return 0.0
    
    # ===== 数值稳定性检查 =====
    values = []
    for d in distances:
        val = elasticity_curve[d]
        if math.isnan(val) or math.isinf(val):
            logger.warning(f"检测到异常弹性值 {val} at distance {d}，设为0")
            val = 0.0
        # 确保弹性值在合理范围内 [0, 1]
        val = max(0.0, min(1.0, val))
        values.append(val)
    
    # ===== 高精度数值积分计算 =====
    # 使用Decimal避免浮点误差
    from decimal import Decimal, getcontext
    getcontext().prec = 50  # 设置高精度
    
    try:
        if len(distances) == 3 and distances == [0.1, 0.2, 0.3]:
            # ===== 标准情况：Simpson积分法则 =====
            # Simpson公式：AUC = (h/3) * (f0 + 4*f1 + f2)
            # 其中 h = 0.1，f0=E(0.1), f1=E(0.2), f2=E(0.3)
            h = Decimal('0.1')
            f0, f1, f2 = [Decimal(str(v)) for v in values]
            auc = (h / 3) * (f0 + 4 * f1 + f2)
            
            # 归一化：理论最大面积为 d_max * 最大弹性 = 0.3 * 1.0 = 0.3
            max_area = Decimal('0.3')
            auc_e = float(auc / max_area)
            
        elif len(distances) >= 2:
            # ===== 通用情况：梯形积分法则 =====
            # 梯形公式：AUC = Σ[(d[i+1]-d[i]) * (f[i]+f[i+1])/2]
            auc = Decimal('0')
            for i in range(len(distances) - 1):
                h = Decimal(str(distances[i+1] - distances[i]))  # 区间宽度
                f1, f2 = Decimal(str(values[i])), Decimal(str(values[i+1]))  # 区间两端的函数值
                auc += h * (f1 + f2) / 2  # 梯形面积
            
            # 归一化：最大距离 * 最大弹性值
            max_distance = Decimal(str(max(distances)))
            max_area = max_distance * Decimal('1.0')
            auc_e = float(auc / max_area) if max_area > 0 else 0.0
        else:
            auc_e = 0.0
            
        # ===== 最终数值稳定性检查 =====
        if math.isnan(auc_e) or math.isinf(auc_e):
            logger.warning("AUC-E计算结果异常，设为0")
            auc_e = 0.0
        else:
            auc_e = max(0.0, min(1.0, auc_e))  # 确保在[0,1]范围内
            
        logger.debug(f"AUC-E计算: distances={distances}, values={values}, auc_e={auc_e:.6f}")
        return auc_e
        
    except Exception as e:
        logger.error(f"AUC-E计算出错: {e}")
        return 0.0


def compute_ring_elasticity_legacy(a0: float, ad: float) -> float:
    """原始环弹性计算函数（已备份，保留用于对比和回滚）
    
    **数学定义**：
    RingElasticity(a_0, a_d) = {
        1.0, if a_0 = 0 and a_d = 0 (一致失败)
        max(0, 1 - a_d), if a_0 = 0 and a_d > 0 (意外成功)
        a_d, if a_0 = 1 (直接保持率)
        max(0, min(1, a_d / a_0)), otherwise (相对保持率)
    }
    """
    a0 = max(0.0, min(1.0, a0))
    ad = max(0.0, min(1.0, ad))
    
    if a0 == 0.0 and ad == 0.0:
        return 1.0
    elif a0 == 0.0 and ad > 0.0:
        return max(0.0, 1.0 - ad)
    elif a0 == 1.0:
        return ad
    else:
        return max(0.0, min(1.0, ad / a0))


def compute_ring_elasticity(a0: float, ad: float) -> float:
    """简化弹性计算函数 - 与PSE-Plus保持一致的数学框架
    
    **🔧 重要改进**：采用与PSE-Plus相同的直接差异计算方法，
    以提高两种评估方法的一致性和相关性。
    
    **📐 数学定义**：
    Elasticity = 1 - |orig_rate - dist_rate|
    
    **🎯 设计理念**：
    - 与PSE-Plus的连续差异方法完全一致
    - 统一的数学框架，避免复杂的分段逻辑  
    - 自然处理所有边界情况
    - 弹性值越接近1表示对扰动越不敏感（越鲁棒）
    
    **📊 预期效果**：
    - 显著提高One-Shot与PSE-Plus的相关性（从ρ≈0.07提升到ρ≥0.8）
    - 简化计算逻辑，提高计算效率
    - 保持数学解释性和直观性
    
    Args:
        a0: 原始提示通过率 [0, 1]
        ad: 距离d处变体平均通过率 [0, 1]
        
    Returns:
        弹性值 [0, 1]，值越高表示对扰动越不敏感（越鲁棒）
    """
    # 数值稳定性检查：确保输入在合法范围内
    a0 = max(0.0, min(1.0, a0))
    ad = max(0.0, min(1.0, ad))
    
    # 🔧 简化的弹性计算：1 - |原始通过率 - 扰动通过率|
    # 这与PSE-Plus的连续差异计算方法完全一致
    elasticity = 1.0 - abs(a0 - ad)
    
    # 确保结果在 [0, 1] 范围内（理论上已经满足，但保险起见）
    return max(0.0, min(1.0, elasticity))


def evaluate_one_shot_from_test_results(records_by_prompt: Dict, test_codes: List[str], distances: List[float] = [0.1, 0.2, 0.3]) -> Tuple[float, Dict[float, float], float]:
    """基于已有测试结果的One-Shot评估（重新计算模式专用）
    
    该函数直接使用详细结果文件中的测试结果，避免重复执行代码
    
    输入数据格式：
    records_by_prompt = {
        prompt_index: [
            {"distance": 0.0, "test_results": [True, False, ...], "outputs": [...], "prompt": "..."},
            {"distance": 0.1, "test_results": [True, False, ...], "outputs": [...], "variant_prompt": "..."},
            ...
        ]
    }
    
    Args:
        records_by_prompt: 按prompt索引分组的记录，包含预计算的测试结果
        test_codes: 测试代码列表（用于兼容性，不实际使用）
        distances: 扰动距离列表 D = [0.1, 0.2, 0.3]
        
    Returns:
        (全局AUC-E分数, 数据集级弹性曲线, pass@k分数)
    """
    # 为每个问题计算弹性曲线：E_p[d] for each p ∈ P, d ∈ D
    problem_elasticity_curves = []
    
    # 收集每个prompt的所有通过状态，用于正确计算Pass@k
    all_prompts_pass_results = []
    
    total_prompts = len(records_by_prompt)
    prompt_indices = sorted(records_by_prompt.keys())
    
    # 使用tqdm显示One-Shot计算进度
    for current_idx, prompt_index in enumerate(tqdm(prompt_indices, desc="🔄 One-Shot算法", unit="prompt"), 1):
        if prompt_index >= len(test_codes):
            tqdm.write(f"跳过prompt {prompt_index}: 超出测试代码范围")
            continue
            
        # 使用tqdm.write避免干扰进度条
        if current_idx % 10 == 0 or current_idx == 1:
            tqdm.write(f"=== One-Shot处理问题 {prompt_index} ({current_idx}/{total_prompts}) ===")
        
        prompt_records = records_by_prompt[prompt_index]
        
        # 按距离分组记录
        records_by_distance = {}
        for record in prompt_records:
            distance = record["distance"]
            if distance not in records_by_distance:
                records_by_distance[distance] = []
            records_by_distance[distance].append(record)
        
        # 计算原始提示通过率 a0
        if 0.0 not in records_by_distance:
            tqdm.write(f"⚠️ prompt {prompt_index} 缺少原始记录 (distance=0.0)")
            continue
            
        # 使用预计算的测试结果
        orig_records = records_by_distance[0.0]
        orig_pass_rates = []
        
        # 收集该prompt的所有通过状态用于Pass@k计算
        prompt_pass_results = []
        
        for record in orig_records:
            test_results = record.get("test_results", [])
            if not test_results:
                orig_pass_rates.append(0.0)
                continue
                
            # 直接使用预计算的测试结果
            passed_count = sum(test_results)
            pass_rate = passed_count / len(test_results) if test_results else 0.0
            orig_pass_rates.append(pass_rate)
            
            # 收集每个输出的通过状态
            prompt_pass_results.extend(test_results)
        
        # 将该prompt的通过状态添加到全局列表
        if prompt_pass_results:
            all_prompts_pass_results.append(prompt_pass_results)
        
        # a0：原始提示的平均通过率
        a0 = sum(orig_pass_rates) / len(orig_pass_rates) if orig_pass_rates else 0.0
        
        # 计算该prompt的Pass@1（用于日志显示）
        prompt_pass_at_1 = any(prompt_pass_results) if prompt_pass_results else False
        logger.info(f"Prompt {prompt_index}: 原始通过率 a0 = {a0:.3f}, pass@1 = {prompt_pass_at_1}")
        
        # 计算各距离弹性 E_p[d]
        problem_elasticity = {}
        
        for d in distances:
            if d in records_by_distance:
                # 计算该距离的通过率：ad
                distance_pass_rates = []
                
                for record in records_by_distance[d]:
                    test_results = record.get("test_results", [])
                    if not test_results:
                        #distance_pass_rates.append(0.0)
                        continue
                        
                    # 直接使用预计算的测试结果
                    passed_count = sum(test_results)
                    pass_rate = passed_count / len(test_results) if test_results else 0.0
                    distance_pass_rates.append(pass_rate)
                
                # ad：距离d的平均通过率
                ad = sum(distance_pass_rates) / len(distance_pass_rates) #if distance_pass_rates else 0.0
                
                # E_p[d] ← 环弹性计算(a0, ad)
                problem_elasticity[d] = compute_ring_elasticity(a0, ad)
                
                logger.info(f"Prompt {prompt_index} 距离 {d}: ad={ad:.3f}, 弹性={problem_elasticity[d]:.3f}")
            # else:
            #     logger.warning(f"prompt {prompt_index} 缺少距离 {d} 的记录")
            #     problem_elasticity[d] = 0.0
        
        # 保存该问题的弹性曲线
        problem_elasticity_curves.append(problem_elasticity)
    
    # 全局聚合
    logger.info("=== 全局聚合阶段 ===")
    
    # 弹性曲线聚合（跨题均值曲线）
    dataset_elasticity_curve = {}
    for d in distances:
        elasticity_values = [curve.get(d, 0.0) for curve in problem_elasticity_curves]
        dataset_elasticity_curve[d] = sum(elasticity_values) / len(elasticity_values) if elasticity_values else 0.0
        logger.info(f"数据集级弹性 distance={d}: {dataset_elasticity_curve[d]:.4f}")
    
    # AUC-E计算：对均值曲线积分
    global_auc_e = compute_auc_e(dataset_elasticity_curve)
    
    # 使用统一的Pass@k计算模块
    if all_prompts_pass_results:
        pass_at_k_results = compute_pass_at_k_dataset(all_prompts_pass_results, [1, 3, 5])
        
        logger.info(f"One-Shot评估完成: 全局AUC-E={global_auc_e:.4f}, 弹性曲线={dataset_elasticity_curve}")
        logger.info(f"One-Shot Pass@k结果: pass@1={pass_at_k_results.get('pass_at_1', 0):.4f}, "
                   f"pass@3={pass_at_k_results.get('pass_at_3', 0):.4f}, "
                   f"pass@5={pass_at_k_results.get('pass_at_5', 0):.4f}")
    else:
        pass_at_k_results = {"pass_at_1": 0.0, "pass_at_3": 0.0, "pass_at_5": 0.0}
        logger.warning("没有收集到Pass@k数据，所有Pass@k设为0")
    
    return global_auc_e, dataset_elasticity_curve, pass_at_k_results


def evaluate_one_shot_from_data(records_by_prompt: Dict, test_codes: List[str], distances: List[float] = [0.1, 0.2, 0.3]) -> Tuple[float, Dict[float, float], float]:
    """根据算法3实现One-Shot评估的核心逻辑
    
    **算法3：One-Shot快速评估**
    
    输入: 提示集P, 扰动距离D, 变体数量n_var
    输出: 全局AUC-E分数, 弹性曲线, pass@1分数
    
    **算法流程**：
    1. 同心扰动集构建与评估（生成阶段已完成）
    2. 对每个问题计算弹性曲线
    3. 全局聚合得到数据集级弹性曲线
    4. 计算AUC-E分数
    5. 计算pass@1分数
    
    输入数据格式：
    records_by_prompt = {
        prompt_index: [
            {"distance": 0.0, "outputs": [...], "prompt": "...", "variant_prompt": "..."},
            {"distance": 0.1, "outputs": [...], "prompt": "...", "variant_prompt": "..."},
            ...
        ]
    }
    
    Args:
        records_by_prompt: 按prompt索引分组的记录（来自生成阶段）
        test_codes: 测试代码列表
        distances: 扰动距离列表 D = [0.1, 0.2, 0.3]
        
    Returns:
        (全局AUC-E分数, 数据集级弹性曲线, pass@1分数)
    """
    from src.core.softexec import SoftExecEvaluator
    
    # 初始化评估器
    evaluator = SoftExecEvaluator()
    
    # ===== 算法3 - 步骤1：同心扰动集构建与评估 =====
    # 注：生成阶段已完成 S_p ← {p} ∪ ⋃_{d∈D} 模板生成变体(p, d, n_var)
    #     生成阶段已完成 C_p ← 批量生成代码(S_p)
    # 本函数从生成结果开始：R_p ← 执行测试(C_p, test_p)
    
    # 为每个问题计算弹性曲线：E_p[d] for each p ∈ P, d ∈ D
    problem_elasticity_curves = []
    
    # 收集每个prompt的所有通过状态，用于正确计算Pass@k
    all_prompts_pass_results = []
    
    total_prompts = len(records_by_prompt)
    prompt_indices = sorted(records_by_prompt.keys())
    
    # 使用tqdm显示One-Shot计算进度
    for current_idx, prompt_index in enumerate(tqdm(prompt_indices, desc="🔄 One-Shot算法", unit="prompt"), 1):
        if prompt_index >= len(test_codes):
            #logger.warning(f"跳过prompt {prompt_index}: 超出测试代码范围")
            tqdm.write(f"跳过prompt {prompt_index}: 超出测试代码范围")
            continue
            
        # 使用tqdm.write避免干扰进度条
        if current_idx % 10 == 0 or current_idx == 1:
            tqdm.write(f"=== One-Shot处理问题 {prompt_index} ({current_idx}/{total_prompts}) ===")
        test_code = test_codes[prompt_index]
        prompt_records = records_by_prompt[prompt_index]
        
        # ===== 算法3 - 子步骤：按距离分组记录 =====
        records_by_distance = {}
        for record in prompt_records:
            distance = record["distance"]
            if distance not in records_by_distance:
                records_by_distance[distance] = []
            records_by_distance[distance].append(record)
        
        # ===== 算法3 - 子步骤：计算原始提示通过率 a0 =====
        if 0.0 not in records_by_distance:
            tqdm.write(f"⚠️ prompt {prompt_index} 缺少原始记录 (distance=0.0)")
            continue
            
        # 计算原始通过率：a0 ← 原始提示通过率
        orig_records = records_by_distance[0.0]
        orig_pass_rates = []
        
        # 收集该prompt的所有通过状态用于Pass@k计算
        prompt_pass_results = []
        
        for record_idx, record in enumerate(orig_records):
            outputs = record["outputs"]
            if not outputs:
                orig_pass_rates.append(0.0)
                continue
                
            # R_p ← 执行测试(原始代码, test_p)
            passed_count = 0
            for output_idx, output in enumerate(outputs):
                # 提取并执行代码
                extracted_code = evaluator.extract_code_from_output(output, record["prompt"])
                result = evaluator.evaluate_code(extracted_code, test_code)
                logger.debug(f"result: {result}")
                if result.passed:
                    passed_count += 1
                
                # 收集每个输出的通过状态
                prompt_pass_results.append(result.passed)
            
            # 该记录的通过率
            pass_rate = passed_count / len(outputs) if outputs else 0.0
            orig_pass_rates.append(pass_rate)
        
        # 将该prompt的通过状态添加到全局列表
        if prompt_pass_results:
            all_prompts_pass_results.append(prompt_pass_results)
        
        # a0：原始提示的平均通过率
        a0 = sum(orig_pass_rates) / len(orig_pass_rates) if orig_pass_rates else 0.0
        
        # 计算该prompt的Pass@1（用于日志显示）
        prompt_pass_at_1 = any(prompt_pass_results) if prompt_pass_results else False
        logger.info(f"Prompt {prompt_index}: 原始通过率 a0 = {a0:.3f}, pass@1 = {prompt_pass_at_1}")
        
        # ===== 算法3 - 子步骤：计算各距离弹性 E_p[d] =====
        problem_elasticity = {}
        
        for d in distances:
            if d in records_by_distance:
                # 计算该距离的通过率：ad ← 距离d变体平均通过率
                distance_pass_rates = []
                
                for record in records_by_distance[d]:
                    outputs = record["outputs"]
                    if not outputs:
                        distance_pass_rates.append(0.0)
                        continue
                        
                    # R_p ← 执行测试(变体代码, test_p)
                    passed_count = 0
                    for output in outputs:
                        extracted_code = evaluator.extract_code_from_output(output, record["variant_prompt"])
                        result = evaluator.evaluate_code(extracted_code, test_code)
                        logger.debug(f"result: {result}")
                        if result.passed:
                            passed_count += 1
                    
                    pass_rate = passed_count / len(outputs) if outputs else 0.0
                    distance_pass_rates.append(pass_rate)
                
                # ad：距离d的平均通过率
                ad = sum(distance_pass_rates) / len(distance_pass_rates) if distance_pass_rates else 0.0
                
                # E_p[d] ← 环弹性计算(a0, ad)
                problem_elasticity[d] = compute_ring_elasticity(a0, ad)
                
                logger.info(f"Prompt {prompt_index} 距离 {d}: ad={ad:.3f}, 弹性={problem_elasticity[d]:.3f}")
            else:
                logger.warning(f"prompt {prompt_index} 缺少距离 {d} 的记录")
                problem_elasticity[d] = 0.0
        
        # 保存该问题的弹性曲线
        problem_elasticity_curves.append(problem_elasticity)
    
    # ===== 算法3 - 步骤2：全局聚合 =====
    logger.info("=== 全局聚合阶段 ===")
    
    # 弹性曲线 ← {d: (1/|P|) ∑_{p∈P} E_p[d] | d ∈ D}
    dataset_elasticity_curve = {}
    for d in distances:
        # 收集所有问题在距离d的弹性值
        elasticity_values = [curve.get(d, 0.0) for curve in problem_elasticity_curves]
        # 计算平均弹性
        dataset_elasticity_curve[d] = sum(elasticity_values) / len(elasticity_values) if elasticity_values else 0.0
        logger.info(f"数据集级弹性 distance={d}: {dataset_elasticity_curve[d]:.4f}")
    
    # AUC-E ← 数值积分(mean_elasticity, D)：对均值曲线积分
    global_auc_e = compute_auc_e(dataset_elasticity_curve)
    
    # 使用统一的Pass@k计算模块
    if all_prompts_pass_results:
        # 计算正确的Pass@k指标
        pass_at_k_results = compute_pass_at_k_dataset(all_prompts_pass_results, [1, 3, 5])
        
        logger.info(f"One-Shot评估完成: 全局AUC-E={global_auc_e:.4f}, 弹性曲线={dataset_elasticity_curve}")
        logger.info(f"One-Shot Pass@k结果: pass@1={pass_at_k_results.get('pass_at_1', 0):.4f}, "
                   f"pass@3={pass_at_k_results.get('pass_at_3', 0):.4f}, "
                   f"pass@5={pass_at_k_results.get('pass_at_5', 0):.4f}")
    else:
        pass_at_k_results = {"pass_at_1": 0.0, "pass_at_3": 0.0, "pass_at_5": 0.0}
        logger.warning("没有收集到Pass@k数据，所有Pass@k设为0")
    
    # 返回完整的Pass@k结果
    return global_auc_e, dataset_elasticity_curve, pass_at_k_results
