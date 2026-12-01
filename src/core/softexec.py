"""SoftExec: 3阶段评估的代码执行和评估器实现"""

import subprocess
import uuid
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import time
import os
import shutil
import math
import json

import numpy as np
import torch
from loguru import logger

from src.utils.code_extractor import HumanEvalExtractor

@dataclass
class ExecutionResult:
    """执行结果数据结构"""
    passed: bool
    output: str
    error: Optional[str]
    execution_time: float
    executed_code: str = ""  # 真正执行的完整代码


class LocalCodeExecutor:
    """本地代码执行器，支持安全执行代码"""
    
    def __init__(
        self,
        language: str = "python",
        timeout: int = 120,
        python_path: str = "python",
        memory_limit: int = 256,  # MB
        cpu_limit: int = 2,  # 秒
        disable_resource_limits: bool = False,
        isolated_tmp: bool = True
    ):
        """初始化本地代码执行器
        
        Args:
            language: 编程语言（目前只支持 Python）
            timeout: 执行超时时间（秒）
            python_path: Python 解释器路径
            memory_limit: 内存限制（MB）
            cpu_limit: CPU 时间限制（秒）
            disable_resource_limits: 是否禁用所有资源限制（用于调试）
            isolated_tmp: 每个实例是否用独立的临时子目录。
                True(默认)= 隔离,并发安全。
                False = 论文时期的原始行为(共用 ~/.code_eval/tmp)。
                可用环境变量 PSE_SHARED_TMP=1 全局切回 False,便于逐字节复现。
                详见下方 __init__ 与 __del__ 的说明。
        """
        if language != "python":
            raise ValueError("目前只支持 Python 语言")
            
        self.language = language
        self.timeout = timeout
        # "python" 在不少环境里并不存在(只有 python3),而执行失败会被当成
        # 「该样本未通过」静默吞掉 —— 结果是每题都成退化题、弹性恒为 1。
        # 本轮已因此三次产出看起来合理但全错的数字,故在此回退而不是让它静默失败。
        # 论文时期的运行环境里 python 存在,已发布数值不受此影响。
        if python_path == "python" and shutil.which("python") is None:
            fallback = shutil.which("python3") or sys.executable
            logger.warning(
                f"PATH 上没有 'python',回退到 {fallback}。若不回退,所有样本都会判失败,"
                "且表现为「每题退化、弹性恒为 1」这种看似合理的结果。")
            python_path = fallback
        self.python_path = python_path
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.disable_resource_limits = disable_resource_limits
        
        # 临时目录:隔离(默认)还是论文时期的共享目录。
        #
        # ## 共享目录那条路有什么问题
        #
        # 所有实例共用 ~/.code_eval/tmp,而 __del__ 会 glob 整个目录删掉所有
        # code_*.py / wrapper_*.py —— 不只是自己写的。执行一个样本要先把代码写进
        # tmp/code_xxx.py、再写 tmp/wrapper_xxx.py,然后 subprocess 去跑 wrapper。
        # 于是任一实例被垃圾回收时,会删掉其他**并发**实例正在执行中的文件,
        # 子进程报 "python: can't open file .../wrapper_*.py",该样本被记为不通过。
        #
        # 它不崩溃,只是**静默压低分数**,而且错在两个方向:a0=0 时弹性
        # 1-|a0-ad| 等于 1.0(一致失败被记为满分稳定),AUC-E 反被抬高。
        #
        # ## 关键:论文时期并没有触发这个 bug
        #
        # 互删只在多个实例**同时活着**时才可能发生。论文那 14 个模型是**逐个串行**
        # 评测的,所以基本没中招 —— 实测各自的日志里 "can't open file" 只有
        # 1~12 次。每次丢失最多翻掉一个样本,总样本数 14914x16 = 238,624,
        # 因此 pass@1 的偏差上界 ≤ 0.005 个百分点,在小数点后第三位。
        # (codestral_22b 有 2118 次、上界 0.89 个百分点,但它不在论文的 14 个模型里。)
        #
        # 真正把它激活的是 2026-09-26 本轮的 8 路并行评测:14 个评测全部出现
        # 「某一题之后 a0 全为 0」,截断点各不相同(39、45、96、107、110、128、
        # 129、143),结果全部作废。
        #
        # ## 因此这里保留两条路
        #
        # 默认走隔离目录(并发安全)。传 isolated_tmp=False 或设 PSE_SHARED_TMP=1
        # 可回到论文时期的原始行为 —— 逐字节复现论文结果时用,前提是**串行评测**。
        import os as _os
        if _os.environ.get("PSE_SHARED_TMP") == "1":
            isolated_tmp = False
        self.isolated_tmp = isolated_tmp

        if isolated_tmp:
            # 带 pid 与随机后缀,实例之间不可能互删
            self.tmp_dir = (Path.home() / ".code_eval" / "tmp"
                            / f"x_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        else:
            # 论文时期的原始路径。串行评测下是安全的;并发评测会静默压低分数。
            self.tmp_dir = Path.home() / ".code_eval" / "tmp"
            logger.warning(
                "LocalCodeExecutor 使用共享临时目录(论文时期行为)。"
                "仅在**串行**评测下安全 —— 并发时实例会互删临时文件,"
                "分数被静默压低且不报错。"
            )
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(
            f"初始化本地代码执行器: language={language}, timeout={timeout}s, "
            f"python_path={python_path}, tmp_dir={self.tmp_dir}, "
            f"memory_limit={memory_limit}MB, cpu_limit={cpu_limit}s"
        )
    
    def execute_code(
        self,
        code: str,
        test_code: Optional[str] = None,
        use_resource_limits: bool = True
    ) -> ExecutionResult:
        """直接执行代码
        
        Args:
            code: 要执行的代码
            test_code: 测试代码（可选）
            use_resource_limits: 是否应用资源限制
            
        Returns:
            执行结果
        """
        # 创建带随机数的临时文件，避免冲突
        timestamp = int(time.time() * 1000)
        rand_suffix = np.random.randint(1000, 9999)
        pid = os.getpid()  # 添加进程ID
        temp_path = self.tmp_dir / f"code_{timestamp}_{pid}_{rand_suffix}.py"
        
        # 创建资源限制包装脚本
        wrapper_path = None
        if use_resource_limits and not self.disable_resource_limits and self.language == "python":
            wrapper_path = self.tmp_dir / f"wrapper_{timestamp}_{pid}_{rand_suffix}.py"
            self._create_resource_wrapper(wrapper_path, temp_path)
        
        try:
            # 组合完整的执行代码
            if test_code:
                executed_code = f"{code}\n\n{test_code}"
            else:
                executed_code = code
                
            # 写入代码
            with open(temp_path, "w") as f:
                f.write(executed_code)
                
            # 使用 subprocess 执行代码
            start_time = time.time()
            
            if wrapper_path and use_resource_limits and not self.disable_resource_limits:
                cmd = [self.python_path, str(wrapper_path)]
            else:
                cmd = [self.python_path, str(temp_path)]
                
            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=str(self.tmp_dir)  # 设置工作目录
            )
            execution_time = time.time() - start_time
            
            if process.returncode != 0:
                logger.debug(f"returncode: {process.returncode == 0 }, 代码执行失败: {process.stderr[:500]}..., \n执行代码:\n{code}\n\n{test_code}")
            
            return ExecutionResult(
                passed=process.returncode == 0,
                output=process.stdout,
                error=process.stderr if process.returncode != 0 else None,
                execution_time=execution_time,
                executed_code=executed_code
            )
            
        except subprocess.TimeoutExpired:
            logger.debug(f"代码执行超时 (>{self.timeout}s)")
            # 在超时情况下也记录执行的代码
            executed_code = f"{code}\n\n{test_code}" if test_code else code
            return ExecutionResult(
                passed=False,
                output="",
                error="执行超时",
                execution_time=self.timeout,
                executed_code=executed_code
            )
        except Exception as e:
            logger.error(f"执行代码时出错: {str(e)[:200]}...")
            # 在异常情况下也记录执行的代码
            executed_code = f"{code}\n\n{test_code}" if test_code else code
            return ExecutionResult(
                passed=False,
                output="",
                error=str(e),
                execution_time=0.0,
                executed_code=executed_code
            )
        finally:
            # 清理临时文件
            self._safe_remove(temp_path)
            if wrapper_path:
                self._safe_remove(wrapper_path)
    
    def _create_resource_wrapper(self, wrapper_path: Path, target_path: Path) -> None:
        """创建资源限制包装脚本
        
        Args:
            wrapper_path: 包装脚本路径
            target_path: 目标脚本路径
        """
        wrapper_code = f"""
import os
import sys
import resource

# 设置科学计算友好的环境变量
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

# 设置资源限制
def set_limits():
    try:
        # 内存限制 ({self.memory_limit} MB)
        memory_bytes = {self.memory_limit} * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        
        # CPU 时间限制 ({self.cpu_limit} 秒)
        resource.setrlimit(resource.RLIMIT_CPU, ({self.cpu_limit}, {self.cpu_limit}))
        
        # 允许适量的进程/线程供科学计算库使用，但限制大量进程创建
        # 设置为8个进程，足够numpy/scipy等库正常工作
        resource.setrlimit(resource.RLIMIT_NPROC, (8, 8))
    except (OSError, ValueError) as e:
        # 在某些环境中资源限制可能失败，记录但不中断执行
        print(f"Warning: Failed to set resource limits: {{e}}", file=sys.stderr)

# 执行目标脚本
if __name__ == "__main__":
    set_limits()
    
    # 禁用危险模块（但保留os模块，因为numpy等库需要它）
    # 只禁用明确危险的模块
    restricted_modules = ['subprocess', 'shutil', 'socket', 'urllib', 'requests']
    for module in restricted_modules:
        if module in sys.modules:
            sys.modules[module] = None
    
    with open("{target_path}", "r") as f:
        exec(f.read())
"""
        with open(wrapper_path, "w") as f:
            f.write(wrapper_code)
    
    def _safe_remove(self, file_path: Path) -> None:
        """安全删除文件
        
        Args:
            file_path: 文件路径
        """
        try:
            if file_path.exists():
                file_path.unlink()
        except Exception as e:
            logger.debug(f"删除临时文件失败 {file_path}: {e}")
    
    def __del__(self):
        """清理临时文件。

        两条路与 __init__ 对应:

        * **隔离模式(默认)**:只 rmtree 自己那个 x_<pid>_<rand> 子目录,
          不碰别人的东西。
        * **共享模式(论文时期行为)**:glob 整个共享目录。这在**串行**评测下
          是对的;**并发**时它会删掉其他实例正在执行中的文件,把分数静默压低。
          论文那 14 个模型是逐个串行跑的,所以当时并没有触发这个问题
          (各自日志里 "can't open file" 仅 1~12 次,pass@1 偏差上界
          ≤ 0.005 个百分点)。详见 __init__ 的说明。
        """
        try:
            own = getattr(self, "tmp_dir", None)
            if own is None:
                return
            if getattr(self, "isolated_tmp", True) and own.name.startswith("x_"):
                import shutil as _shutil
                _shutil.rmtree(own, ignore_errors=True)
            else:
                # 论文时期的原始清理方式,原样保留
                for file in own.glob("code_*.py"):
                    self._safe_remove(file)
                for file in own.glob("wrapper_*.py"):
                    self._safe_remove(file)
        except Exception as e:
            logger.debug(f"清理临时目录失败: {e}")


class SoftExecEvaluator:
    """3阶段评估的代码执行和评估器
    
    专注于：
    1. 从LLM输出中提取代码
    2. 执行代码并获取结果
    3. 计算SoftExec分数
    
    不再包含：
    - 模型加载和管理
    - 代码生成功能
    - 概率计算功能
    """
    
    def __init__(
        self,
        language: str = "python",
        python_path: str = "python",
        timeout: int = 3,
        memory_limit: int = 512,  # MB
        cpu_limit: int = 2,  # 秒
        intermediate_save_path: Optional[str] = None,
        extract_method: str = "bigcode",
        disable_resource_limits: bool = False
    ):
        """初始化SoftExec评估器
        
        Args:
            language: 编程语言
            python_path: Python 解释器路径
            timeout: 代码执行超时时间
            memory_limit: 内存限制（MB）
            cpu_limit: CPU 时间限制（秒）
            intermediate_save_path: 中间结果保存路径（可选）
            extract_method: 代码提取方法
        """
        self.language = language
        self.timeout = timeout
        self.intermediate_save_path = intermediate_save_path
        self.extract_method = extract_method
        
        # 初始化代码提取器
        self.code_extractor = HumanEvalExtractor()
        
        logger.info(
            f"初始化 SoftExec 评估器（3阶段模式）: language={language}, "
            f"timeout={timeout}s, extract_method={extract_method}"
        )
        
        # 初始化代码执行器
        self.executor = LocalCodeExecutor(
            language=language, 
            python_path=python_path,
            timeout=timeout,
            memory_limit=memory_limit,
            cpu_limit=cpu_limit,
            disable_resource_limits=disable_resource_limits
        )
    
    def extract_code(
        self,
        llm_output: str,
        prompt: str = "",
        function_name: str = None
    ) -> str:
        """统一的代码提取接口
        
        Args:
            llm_output: LLM的原始输出
            prompt: 原始prompt（用于提取时的上下文）
            function_name: 目标函数名（可选，HumanEval专用）
            
        Returns:
            提取的代码
        """
        try:
            extracted_code = self.code_extractor.extract_code(
                llm_output=llm_output,
                prompt=prompt,
                function_name=function_name
            )
            return extracted_code if extracted_code else llm_output.strip()
        except Exception as e:
            logger.warning(f"代码提取失败: {e}")
            return llm_output.strip()
    
    def extract_code_from_output(
        self,
        llm_output: str,
        prompt: str = ""
    ) -> str:
        """向后兼容的别名，调用统一的extract_code接口
        
        Args:
            llm_output: LLM的原始输出
            prompt: 原始prompt（用于提取时的上下文）
            
        Returns:
            提取的代码
        """
        return self.extract_code(llm_output, prompt)
    
    def evaluate_code(
        self,
        code: str,
        test_code: Optional[str] = None
    ) -> ExecutionResult:
        """评估单段代码
        
        Args:
            code: 要评估的代码
            test_code: 测试代码（可选）
            
        Returns:
            执行结果
        """
        return self.executor.execute_code(code, test_code)
    
    def evaluate_outputs(
        self,
        llm_outputs: List[str],
        test_code: str,
        log_probs: Optional[List[float]] = None,
        prompt: str = ""
    ) -> Tuple[float, float, List[ExecutionResult], List[str]]:
        """评估LLM输出列表，计算SoftExec分数
        
        Args:
            llm_outputs: LLM输出列表
            test_code: 测试代码
            log_probs: 对数概率列表（可选，用于SoftExec计算）
            prompt: 原始prompt（用于代码提取）
            
        Returns:
            (soft_score, pass_rate, execution_results, extracted_codes)
        """
        logger.info(f"评估 {len(llm_outputs)} 个LLM输出")
        
        # 提取代码
        extracted_codes = []
        for output in llm_outputs:
            code = self.extract_code(output, prompt)
            extracted_codes.append(code)
        
        # 执行代码
        results = []
        for i, code in enumerate(extracted_codes):
            logger.debug(f"执行第 {i+1}/{len(extracted_codes)} 段代码")
            result = self.evaluate_code(code, test_code)
            results.append(result)
        
        # 计算通过率
        pass_mask = [r.passed for r in results]
        pass_rate = sum(pass_mask) / len(pass_mask) if pass_mask else 0.0
        
        # 计算SoftExec分数
        if log_probs is not None and len(log_probs) == len(pass_mask) and len(log_probs) > 0:
            # 检查log_probs的结构
            if isinstance(log_probs[0], list):
                # 嵌套列表格式：每个样本是一个token概率列表
                # 需要将其转换为序列概率
                sequence_log_probs = []
                for sample_log_probs in log_probs:
                    if sample_log_probs:
                        # 计算序列概率：sum(token_log_probs)
                        sequence_log_prob = sum(sample_log_probs)
                        sequence_log_probs.append(sequence_log_prob)
                    else:
                        sequence_log_probs.append(0.0)
                
                soft_score = self._compute_soft_score(
                    torch.tensor(sequence_log_probs, dtype=torch.float32),
                    torch.tensor(pass_mask, dtype=torch.float32)
                )
            else:
                # 平坦列表格式：直接使用
                soft_score = self._compute_soft_score(
                    torch.tensor(log_probs, dtype=torch.float32),
                    torch.tensor(pass_mask, dtype=torch.float32)
                )
        else:
            # 如果没有概率信息，使用通过率作为软分数
            soft_score = pass_rate
            logger.debug("未提供概率信息，使用通过率作为软分数")
        
        logger.info(
            f"评估完成: soft_score={soft_score:.4f}, "
            f"pass_rate={pass_rate:.2%} ({sum(pass_mask)}/{len(pass_mask)})"
        )
        
        # 保存中间结果
        if self.intermediate_save_path is not None:
            record = {
                "prompt": prompt,
                "test_code": test_code,
                "llm_outputs": llm_outputs,
                "extracted_codes": extracted_codes,
                "log_probs": log_probs,
                "pass_mask": pass_mask,
                "soft_score": soft_score,
                "pass_rate": pass_rate,
                "execution_results": [
                    {
                        "passed": r.passed,
                        "output": r.output,
                        "error": r.error,
                        "execution_time": r.execution_time,
                        "executed_code": getattr(r, 'executed_code', '')
                    } for r in results
                ]
            }
            with open(self.intermediate_save_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
        return soft_score, pass_rate, results, extracted_codes
    
    def _compute_soft_score(self, log_probs: torch.Tensor, pass_mask: torch.Tensor) -> float:
        """计算SoftExec分数，严格按照文章方法.md第3.3.1节
        
        根据文章方法.md：
        Acc_soft(p) = (1/m) * Σ[j=1 to m] P_θ(y_j | p) * 𝟙[y_j ∈ 𝒫]
        
        其中：
        - m为代码样本数量
        - P_θ(y_j | p) = exp(sequence_log_prob_j) 为样本j的生成概率
        - 𝟙[y_j ∈ 𝒫]为测试通过指示函数
        
        关键：本文件曾包含一套“按相对概率再除以 m、不做 softmax 归一化”的旧实现。
        为与论文正文（method_new.tex）和 evaluation_phase.py 的实现保持一致，该旧实现已被注释/禁用，仅保留作参考。
        
        Args:
            log_probs: 序列对数概率张量（每个元素是一个样本的序列log概率）
            pass_mask: 通过掩码张量
            
        Returns:
            SoftExec分数
        """
        if len(log_probs) == 0 or len(pass_mask) == 0:
            return 0.0
        
        log_probs = log_probs.to(dtype=torch.float64)  # 使用高精度避免数值问题
        pass_mask = pass_mask.to(dtype=torch.float64)
        
        m = len(log_probs)  # 样本数量

        # ============================================================
        # 禁用旧实现（仅注释保留，避免继续使用）：
        #
        # 旧实现要点：
        # - 以 max_log_prob 为基准做 shift 后 exp 得到 relative_probs
        # - 用 relative_probs * pass_mask，再除以 m 得到 soft_score
        # - 不做样本内 softmax 归一化
        #
        # 该实现与论文正文当前写法（样本内 softmax 归一化权重）不一致，
        # 且会影响跨模型可比性与复现一致性，因此不再启用。
        # ============================================================
        if False:  # legacy: disabled
            # 数值稳定性处理：使用log-sum-exp技巧
            max_log_prob = log_probs.max()
            shifted_log_probs = log_probs - max_log_prob
            shifted_log_probs = torch.clamp(shifted_log_probs, min=-50.0, max=0.0)
            relative_probs = torch.exp(shifted_log_probs)
            if relative_probs.sum() == 0.0:
                logger.warning("所有概率为0，回退到通过率")
                return pass_mask.mean().item()
            weighted_scores = relative_probs * pass_mask
            soft_score = (weighted_scores.sum() / m).item()
            if math.isnan(soft_score) or math.isinf(soft_score):
                logger.warning("soft_score计算异常，回退到通过率")
                soft_score = pass_mask.mean().item()
            return soft_score

        # 当前启用实现：样本内 softmax(seq_logprob) 归一化权重 × 通过标记
        # 与 src/evaluation/evaluation_phase.py 保持一致
        clamped_log_probs = torch.clamp(log_probs, min=-500.0, max=50.0)
        try:
            weights = torch.softmax(clamped_log_probs, dim=0)
        except Exception:
            # 回退：softmax 异常则使用均匀权重
            weights = torch.full_like(clamped_log_probs, 1.0 / max(m, 1))

        if torch.any(torch.isnan(weights)) or torch.any(torch.isinf(weights)):
            logger.warning("归一化权重包含NaN或Inf，回退到通过率")
            return pass_mask.mean().item()

        soft_score = (weights * pass_mask).sum().item()
        if math.isnan(soft_score) or math.isinf(soft_score):
            logger.warning("soft_score计算异常，回退到通过率")
            return pass_mask.mean().item()
        return soft_score
    
    def evaluate_batch(
        self,
        batch_data: List[Dict],
        show_progress: bool = True
    ) -> List[Dict]:
        """批量评估数据
        
        Args:
            batch_data: 批量数据，每个元素包含:
                - llm_outputs: LLM输出列表
                - test_code: 测试代码
                - log_probs: 对数概率列表（可选）
                - prompt: 原始prompt（可选）
            show_progress: 是否显示进度
            
        Returns:
            评估结果列表
        """
        logger.info(f"开始批量评估: {len(batch_data)} 个数据项")
        
        results = []
        iterator = enumerate(batch_data)
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, total=len(batch_data), desc="评估进度")
            except ImportError:
                pass
        
        for i, data in iterator:
            logger.debug(f"评估第 {i+1}/{len(batch_data)} 个数据项")
            
            soft_score, pass_rate, exec_results, extracted_codes = self.evaluate_outputs(
                llm_outputs=data.get('llm_outputs', []),
                test_code=data.get('test_code', ''),
                log_probs=data.get('log_probs'),
                prompt=data.get('prompt', '')
            )
            
            result = {
                'soft_score': soft_score,
                'pass_rate': pass_rate,
                'execution_results': exec_results,
                'extracted_codes': extracted_codes,
                **data  # 保留原始数据
            }
            results.append(result)
        
        # 统计信息
        soft_scores = [r['soft_score'] for r in results]
        pass_rates = [r['pass_rate'] for r in results]
        
        logger.info(
            f"批量评估完成: "
            f"平均soft_score={np.mean(soft_scores):.4f}, "
            f"平均pass_rate={np.mean(pass_rates):.2%}"
        )
        
        return results