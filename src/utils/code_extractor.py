"""
统一的代码提取工具
基于BigCode Evaluation Harness实现
参考: https://github.com/bigcode-project/bigcode-evaluation-harness

统一接口说明：
- 所有提取器都提供 extract_code() 方法作为主要接口
- HumanEvalExtractor: 专用于HumanEval任务，支持function_name参数
- BigCodeStyleExtractor: 通用BigCode风格提取
- CodeExtractor: 基础提取功能

推荐使用：
- HumanEvalExtractor 用于HumanEval相关任务
- BigCodeStyleExtractor 用于通用代码提取
"""

import re
import ast
from typing import List, Optional, Union
from loguru import logger
class CodeExtractor:
    """基于BigCode Evaluation Harness的代码提取工具类"""
    
    def __init__(self):
        # 常见的代码块标记模式
        self.code_block_patterns = [
            r'```python\s*\n(.*?)```',  # markdown python代码块
            r'```\s*\n(.*?)```',        # 普通markdown代码块
            r'<code>(.*?)</code>',       # HTML代码标签
            r'~~~python\s*\n(.*?)~~~',  # 波浪号代码块
        ]
        
        # 函数定义模式
        self.function_patterns = [
            r'def\s+\w+\([^)]*\):[^}]*?(?=\n(?:def|\n\n|\Z))',  # 完整函数定义
            r'(def\s+\w+\([^)]*\):.*?)(?=\n\S|\n\n|\Z)',       # 函数定义到下一个非缩进行
        ]
        
        # BigCode风格的停止词 - 用于remove_last_block
        self.stop_words = [
            "\nclass", "\nassert", '\n"""', "\nprint", "\nif", 
            "\n<|/", "\n```", "\nfrom", "\nimport", "'''", '"""', "\n\n\n"
        ]
    
    def remove_last_block(self, text: str) -> str:
        """
        基于BigCode真实实现的停止词处理逻辑
        找到最早出现的停止词位置进行截断
        特殊处理'\ndef'：只移除第二个及后续的函数定义
        """
        # 准备停止词列表，特殊处理'\ndef'
        stop_tokens = []
        
        for stop_word in self.stop_words:
            if stop_word == '\ndef':
                # 对于'\ndef'，找到第二个出现的位置
                first_def = text.find('\ndef')
                if first_def != -1:
                    second_def = text.find('\ndef', first_def + 1)
                    if second_def != -1:
                        # 将第二个'\ndef'的位置作为虚拟停止词
                        stop_tokens.append(('\ndef_second', second_def))
            else:
                # 其他停止词正常处理
                stop_index = text.find(stop_word)
                if stop_index != -1:
                    stop_tokens.append((stop_word, stop_index))
        
        # 如果没有找到任何停止词，返回原始文本
        if not stop_tokens:
            return text
        
        # 找到最早出现的停止词位置
        min_stop_index = min(stop_tokens, key=lambda x: x[1])[1]
        
        return text[:min_stop_index]
    
    def postprocess_generation(self, generation: str, prompt: str = "") -> str:
        """
        仿照BigCode的postprocess_generation函数
        对LLM生成的代码进行后处理
        """
        # 1. 移除prompt部分
        if prompt and generation.startswith(prompt):
            generation = generation[len(prompt):]
        
        # 2. 移除最后的停止词块
        generation = self.remove_last_block(generation.rstrip())
        
        # 3. 清理常见的多余内容
        generation = self._clean_code(generation)
        
        return generation
    
    def extract_code_blocks(self, text: str) -> List[str]:
        """提取markdown代码块"""
        extracted_codes = []
        
        for pattern in self.code_block_patterns:
            matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
            extracted_codes.extend(matches)
        
        # 清理代码
        return [self._clean_code(code) for code in extracted_codes]
    
    def extract_functions(self, text: str) -> List[str]:
        """提取函数定义"""
        functions = []
        
        for pattern in self.function_patterns:
            matches = re.findall(pattern, text, re.DOTALL | re.MULTILINE)
            functions.extend(matches)
        
        return [self._clean_code(func) for func in functions]
    
    def extract_by_indentation(self, text: str, start_keyword: str = "def") -> List[str]:
        """基于缩进提取代码块"""
        lines = text.split('\n')
        code_blocks = []
        current_block = []
        in_block = False
        base_indent = 0
        
        for line in lines:
            if start_keyword in line and line.strip().startswith(start_keyword):
                if current_block:
                    code_blocks.append('\n'.join(current_block))
                current_block = [line]
                in_block = True
                base_indent = len(line) - len(line.lstrip())
            elif in_block:
                if line.strip() == '':
                    current_block.append(line)
                elif len(line) - len(line.lstrip()) > base_indent:
                    current_block.append(line)
                else:
                    code_blocks.append('\n'.join(current_block))
                    current_block = []
                    in_block = False
        
        if current_block:
            code_blocks.append('\n'.join(current_block))
        
        return [self._clean_code(block) for block in code_blocks]
    
    def extract_all_methods(self, text: str) -> List[str]:
        """组合多种方法提取代码"""
        all_codes = []
        
        # 1. 尝试提取代码块
        code_blocks = self.extract_code_blocks(text)
        all_codes.extend(code_blocks)
        
        # 2. 如果没有代码块，尝试提取函数
        if not code_blocks:
            functions = self.extract_functions(text)
            all_codes.extend(functions)
        
        # 3. 如果还是没有，尝试基于缩进提取
        if not all_codes:
            indented_blocks = self.extract_by_indentation(text)
            all_codes.extend(indented_blocks)
        
        # 去重并过滤
        return self._filter_valid_codes(list(set(all_codes)))
    
    def _clean_code(self, code: str) -> str:
        """清理代码字符串"""
        # 移除首尾空白
        code = code.strip()
        
        # 移除常见的多余标记
        code = re.sub(r'^```[a-zA-Z]*\s*\n?', '', code)
        code = re.sub(r'\n?```\s*$', '', code)
        
        # 移除HTML标签
        code = re.sub(r'<[^>]+>', '', code)
        
        return code
    
    def _filter_valid_codes(self, codes: List[str]) -> List[str]:
        """过滤有效的Python代码"""
        valid_codes = []
        
        for code in codes:
            if self._is_valid_python(code):
                valid_codes.append(code)
        
        return valid_codes
    
    def _is_valid_python(self, code: str) -> bool:
        """检查是否为有效的Python代码"""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
        except Exception:
            return False


class BigCodeStyleExtractor(CodeExtractor):
    """
    基于BigCode Evaluation Harness真实实现的代码提取器
    参考：https://github.com/bigcode-project/bigcode-evaluation-harness/blob/main/bigcode_eval/tasks/humaneval.py
    """
    
    def __init__(self):
        super().__init__()
        # BigCode HumanEval的真实停止词配置
        self.stop_words = ["\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<file_sep>"]
    
    @staticmethod
    def _stop_at_stop_token(decoded_string, stop_tokens):
        """
        Produces the prefix of decoded_string that ends at the first occurrence of
        a stop_token.
        WARNING: the decoded_string *must not* include the prompt, which may have stop tokens
        itself.
        """
        min_stop_index = len(decoded_string)
        for stop_token in stop_tokens:
            stop_index = decoded_string.find(stop_token)
            if stop_index != -1 and stop_index < min_stop_index:
                min_stop_index = stop_index
        return decoded_string[:min_stop_index]
    
    def postprocess_generation(self, generation: str, prompt: str, idx: int = 0) -> str:
        """
        BigCode真实的postprocess_generation实现
        :param generation: str - LLM的完整生成（包含prompt）
        :param prompt: str - 原始prompt
        :param idx: int - 数据集索引（未使用）
        """
        # 移除prompt部分
        if generation.startswith(prompt):
            generation_only = generation[len(prompt):]
        else:
            generation_only = generation
        
        # 应用停止词处理
        processed_generation = self._stop_at_stop_token(generation_only, self.stop_words)
        
        # 返回prompt + 处理后的生成内容
        return prompt + processed_generation
    
    def extract_code(self, text: str, prompt: str = "") -> str:
        """
        简化的BigCode风格代码提取
        """
        if prompt:
            # 如果提供了prompt，使用标准的postprocess_generation
            return self.postprocess_generation(text, prompt)
        else:
            # 如果没有prompt，直接应用停止词处理
            text = text.strip()
            # 移除markdown代码块标记
            text = re.sub(r'^```[a-zA-Z]*\s*\n?', '', text)
            text = re.sub(r'\n?```\s*$', '', text)
            # 应用停止词
            return self._stop_at_stop_token(text, self.stop_words)
    
    # 移除所有复杂的import处理方法
    # def _extract_imports - 删除
    # def _restore_imports - 删除
    # def _fix_indentation - 删除


class HumanEvalExtractor(BigCodeStyleExtractor):
    """专门针对HumanEval任务的代码提取器，继承BigCode风格
    
    统一的代码提取接口：
    - extract_code(): 主要接口，与BigCodeStyleExtractor保持一致
    - extract_solution(): 向后兼容的别名
    """
    
    def extract_code(self, llm_output: str, prompt: str = "", function_name: str = None) -> str:
        """
        统一的代码提取接口
        
        Args:
            llm_output: LLM的原始输出（代码补全部分）
            prompt: 原始prompt（包含函数签名）
            function_name: 目标函数名（可选，HumanEval专用参数）
        
        Returns:
            清理后的完整代码字符串
        """
        # 对于HumanEval场景：prompt包含函数签名，llm_output是代码补全
        if prompt and prompt.strip():
            # 1. 预处理：对LLM输出应用停止词处理，移除明显的停止词内容
            cleaned_llm_output = self._stop_at_stop_token(llm_output, self.stop_words)
            
            # 2. 组合prompt和预处理后的LLM输出
            combined_code = prompt + cleaned_llm_output
            
            # 3. 使用AST智能截断，移除剩余的导致语法错误的自然语言部分
            cleaned_code = self._extract_valid_code_by_ast(combined_code)
            
            # 4. 验证提取的代码是否有效
            if cleaned_code and self._is_valid_python(cleaned_code):
                return cleaned_code
            
            # 5. 如果AST方法失败，直接使用停止词预处理的结果
            if self._is_valid_python(combined_code):
                return combined_code
            
            # 6. 最后尝试备用方案（但改进版本，保留import）
            return self._improved_fallback_extraction(prompt, llm_output, function_name)
        
        # 非HumanEval场景：使用标准的BigCode后处理
        processed = self.postprocess_generation(llm_output, prompt)
        
        # 如果没有提取到有效代码，尝试备用方案
        if not processed or not self._is_valid_python(processed):
            processed = self._fallback_extraction(llm_output, function_name)
        
        return processed
    
    def extract_solution(self, llm_output: str, prompt: str = "", function_name: str = None) -> str:
        """
        向后兼容的别名，调用统一的extract_code接口
        
        Args:
            llm_output: LLM的原始输出
            prompt: 原始prompt（用于移除）
            function_name: 目标函数名（可选）
        
        Returns:
            清理后的代码字符串
        """
        return self.extract_code(llm_output, prompt, function_name)
    
    def _extract_valid_code_by_ast(self, text: str) -> str:
        """
        基于AST语法结构智能提取有效代码
        通过逐行回退找到最大的有效Python代码块，自动移除自然语言部分
        """
        if not text or not text.strip():
            return ""
        
        lines = text.split('\n')
        
        # 从完整文本开始，逐行回退，直到找到语法有效的代码
        for i in range(len(lines), 0, -1):
            partial_text = '\n'.join(lines[:i])
            
            # 跳过空文本
            if not partial_text.strip():
                continue
                
            try:
                # 尝试解析当前截断的文本
                ast.parse(partial_text)
                return partial_text  # 找到最大的有效代码块
            except SyntaxError:
                continue
            except Exception:
                # 其他异常也跳过
                continue
        
        # 如果所有截断都无效，返回空字符串
        return ""
    
    def _improved_fallback_extraction(self, prompt: str, llm_output: str, function_name: str = None) -> str:
        """
        改进的备用提取方案，确保保留prompt中的所有import语句
        支持各种Python import格式：
        - import module
        - import module as alias
        - from module import name
        - from module import name as alias
        - from module import *
        - from .module import name (相对导入)
        - from ..module import name (相对导入)
        """
        # 分离prompt中的import语句和其他内容
        import_lines = []
        other_lines = []
        in_multiline_import = False
        
        for line in prompt.split('\n'):
            stripped = line.strip()
            
            # 检测import语句的开始
            is_import_start = (
                stripped.startswith('import ') or
                (stripped.startswith('from ') and ' import ' in stripped)
            )
            
            # 如果是import语句的开始
            if is_import_start:
                import_lines.append(line)
                # 检查是否是多行import（包含未闭合的括号）
                in_multiline_import = '(' in line and ')' not in line
            
            # 如果在多行import中
            elif in_multiline_import:
                import_lines.append(line)
                # 检查是否结束多行import
                if ')' in line:
                    in_multiline_import = False
            
            # 其他情况：非import语句
            elif stripped or other_lines or not import_lines:  # 非空行或已开始收集其他内容
                other_lines.append(line)
                in_multiline_import = False  # 遇到非import内容，结束多行import模式
        
        # 对完整文本使用传统的函数提取
        full_text = prompt + llm_output
        extracted_function = self._fallback_extraction(full_text, function_name)
        
        # 如果提取到函数，检查import完整性
        if extracted_function and import_lines:
            # 检查提取的函数是否已包含完整的import语句
            missing_imports = []
            
            for import_line in import_lines:
                import_content = import_line.strip()
                # 跳过空行
                if not import_content:
                    missing_imports.append(import_line)
                    continue
                
                # 对于多行import，需要更智能的检查
                if import_content and import_content not in extracted_function:
                    # 特殊处理：如果这是多行import的一部分，检查整个import块
                    if ('from ' in import_content and 'import' in import_content and '(' in import_content):
                        # 这是多行import的开始，检查整个块是否存在
                        import_block_missing = True
                        for line in extracted_function.split('\n'):
                            if 'from ' in line and 'import' in line and any(name.strip() in line for name in import_content.split() if name.isalpha()):
                                import_block_missing = False
                                break
                        if import_block_missing:
                            missing_imports.append(import_line)
                    else:
                        missing_imports.append(import_line)
            
            if missing_imports:
                # 重新组合：缺失的import + 提取的函数
                # 确保import块的完整性
                import_block = '\n'.join(missing_imports)
                result_parts = [import_block, '', extracted_function]
                return '\n'.join(result_parts)
        
        return extracted_function
    
    def _fallback_extraction(self, text: str, function_name: str = None) -> str:
        """备用提取方案"""
        # 1. 尝试标准方法
        codes = self.extract_all_methods(text)
        
        # 2. 如果指定了函数名，优先返回匹配的函数
        if function_name and codes:
            for code in codes:
                if f"def {function_name}" in code:
                    return self._final_cleanup(code)
        
        # 3. 返回第一个有效代码
        if codes:
            return self._final_cleanup(codes[0])
        
        # 4. 最后尝试：基于缩进的函数提取
        return self._extract_function_fallback(text)
    
    def _final_cleanup(self, code: str) -> str:
        """对提取的代码进行最终清理"""
        # 移除行首多余的空白
        lines = code.split('\n')
        if lines and not lines[0].strip():
            lines = lines[1:]
        
        # 确保函数定义正确缩进
        if lines:
            first_line = lines[0]
            if first_line.strip().startswith('def '):
                # 移除函数定义前的缩进
                indent = len(first_line) - len(first_line.lstrip())
                if indent > 0:
                    cleaned_lines = []
                    for line in lines:
                        if line.startswith(' ' * indent):
                            cleaned_lines.append(line[indent:])
                        else:
                            cleaned_lines.append(line)
                    code = '\n'.join(cleaned_lines)
        
        return code.strip()
    
    def _extract_function_fallback(self, text: str) -> str:
        """备用方案：基于缩进提取完整函数"""
        lines = text.split('\n')
        function_lines = []
        in_function = False
        base_indent = 0
        
        for line in lines:
            stripped = line.strip()
            
            # 发现函数定义
            if stripped.startswith('def '):
                if function_lines:  # 如果已经有函数，返回第一个
                    break
                function_lines = [line]
                in_function = True
                base_indent = len(line) - len(line.lstrip())
                continue
            
            if in_function:
                # 空行
                if not stripped:
                    function_lines.append(line)
                    continue
                
                # 计算当前行缩进
                current_indent = len(line) - len(line.lstrip())
                
                # 如果缩进大于函数定义缩进，属于函数体
                if current_indent > base_indent:
                    function_lines.append(line)
                else:
                    # 缩进回到函数级别或更少，函数结束
                    break
        
        if function_lines:
            return self._final_cleanup('\n'.join(function_lines))
        
        return ""


# 使用示例和测试
def demo_bigcode_extraction():
    """演示BigCode风格的代码提取功能"""
    extractor = HumanEvalExtractor()
    
    # 模拟来自BigCode测试的真实LLM输出
    test_cases = [
        {
            "name": "标准HumanEval输出",
            "prompt": "def add(a, b):\n    \"\"\"Add two numbers\"\"\"\n    ",
            "llm_output": "def add(a, b):\n    \"\"\"Add two numbers\"\"\"\n    return a + b\n\nprint('Test passed')",
            "function_name": "add"
        },
        
        {
            "name": "带import语句的输出",
            "prompt": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    ",
            "llm_output": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    \"\"\"\n    for i in range(len(numbers) - 1):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n\nprint('Test case')\nassert has_close_elements([1.0, 2.0], 0.5) == False",
            "function_name": "has_close_elements"
        },
        
        {
            "name": "带停止词的输出",
            "prompt": "def multiply(x, y):\n    ",
            "llm_output": "def multiply(x, y):\n    result = x * y\n    return result\n\nclass TestCase:",
            "function_name": "multiply"
        },
        
        {
            "name": "markdown格式",
            "prompt": "",
            "llm_output": "```python\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n```\n\nThis implements the Fibonacci sequence.",
            "function_name": "fibonacci"
        },
        
        {
            "name": "复杂缩进问题", 
            "prompt": "",
            "llm_output": "    def solve_problem(nums):\n        result = []\n        for num in nums:\n            if num > 0:\n                result.append(num * 2)\n        return result\n\n    assert solve_problem([1, 2]) == [2, 4]",
            "function_name": "solve_problem"
        },
        
        {
            "name": "BigCode风格前缀",
            "prompt": "solutions/solution_1.py\n# Here is the correct implementation of the code exercise\n",
            "llm_output": "solutions/solution_1.py\n# Here is the correct implementation of the code exercise\ndef count_vowels(text):\n    vowels = 'aeiou'\n    return sum(1 for char in text.lower() if char in vowels)",
            "function_name": "count_vowels"
        },
        
        {
            "name": "import语句被错误移除的情况",
            "prompt": "",
            "llm_output": "from typing import List\n\ndef process_numbers(numbers: List[int]) -> List[int]:\n    return [x * 2 for x in numbers]\n\nfrom collections import Counter  # 这个import应该被移除",
            "function_name": "process_numbers"
        }
    ]
    
    print("BigCode风格代码提取测试（包含import语句保留）")
    print("=" * 80)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试用例 {i}: {case['name']}")
        print("-" * 60)
        
        print("原始LLM输出:")
        print(repr(case['llm_output'][:150] + "..." if len(case['llm_output']) > 150 else case['llm_output']))
        
        if case['prompt']:
            print(f"\nPrompt: {repr(case['prompt'])}")
        
        # 使用BigCode风格提取
        extracted = extractor.extract_solution(
            case['llm_output'], 
            case['prompt'], 
            case['function_name']
        )
        
        print(f"\n提取结果:")
        if extracted:
            print(extracted)
            is_valid = extractor._is_valid_python(extracted)
            print(f"\n语法检查: {'✓ 有效' if is_valid else '✗ 无效'}")
            
            # 检查是否包含目标函数
            if case['function_name'] and f"def {case['function_name']}" in extracted:
                print(f"函数匹配: ✓ 找到 '{case['function_name']}'")
            elif case['function_name']:
                print(f"函数匹配: ✗ 未找到 '{case['function_name']}'")
                
            # 检查import语句保留情况
            if 'import' in case['llm_output']:
                has_import = 'import' in extracted
                print(f"Import保留: {'✓ 已保留' if has_import else '✗ 丢失'}")
        else:
            print("未能提取到代码")


def test_import_preservation():
    """专门测试import语句保留功能"""
    print("\n" + "=" * 80)
    print("Import语句保留功能测试（使用真实BigCode停止词）")
    print("=" * 80)
    
    extractor = HumanEvalExtractor()
    
    test_cases = [
        {
            "name": "单个typing import",
            "input": "from typing import List\n\ndef func(nums: List[int]) -> int:\n    return sum(nums)\n\nprint('test')",
            "expected_imports": ["from typing import List"],
            "expected_stops": ["print"]  # print应该被停止词移除
        },
        {
            "name": "多个import语句",
            "input": "import math\nfrom typing import List, Dict\n\ndef calculate(data: List[float]) -> float:\n    return math.sqrt(sum(data))",
            "expected_imports": ["import math", "from typing import List, Dict"],
            "expected_stops": []
        },
        {
            "name": "第二个函数被移除（\\ndef停止词）",
            "input": "from typing import List\n\ndef func1(data: List[int]) -> int:\n    return sum(data)\n\ndef func2():\n    return 42",
            "expected_imports": ["from typing import List"],
            "expected_stops": ["func2"]  # 第二个函数应该被\\ndef停止词移除
        },
        {
            "name": "注释被移除（\\n#停止词）",
            "input": "from typing import List\n\ndef process(data: List[str]) -> List[str]:\n    return [x.upper() for x in data]\n# This is a comment that should be removed",
            "expected_imports": ["from typing import List"],
            "expected_stops": ["# This is a comment"]  # 注释应该被移除
        },
        {
            "name": "装饰器被移除（\\n@停止词）",
            "input": "from typing import List\n\ndef func(data: List[int]) -> int:\n    return sum(data)\n@property\ndef my_prop(self):",
            "expected_imports": ["from typing import List"],
            "expected_stops": ["@property"]  # 装饰器应该被移除
        },
        {
            "name": "复杂HumanEval实际场景",
            "input": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    \"\"\"\n    for i in range(len(numbers) - 1):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n\nprint('Test case')\nassert has_close_elements([1.0, 2.0], 0.5) == False",
            "expected_imports": ["from typing import List"],
            "expected_stops": ["print", "assert"]  # print和assert应该被移除
        }
    ]
    
    print(f"使用的BigCode停止词: {extractor.stop_words}")
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {case['name']}")
        print("-" * 50)
        print(f"输入: {repr(case['input'][:100])}{'...' if len(case['input']) > 100 else ''}")
        
        extracted = extractor.extract_code(case['input'])
        print(f"提取结果:\n{extracted}")
        
        # 检查期望的import是否存在
        for expected_import in case['expected_imports']:
            if expected_import in extracted:
                print(f"✓ 找到期望的import: {expected_import}")
            else:
                print(f"✗ 缺少期望的import: {expected_import}")
        
        # 检查停止词是否正确移除了内容
        for expected_stop in case.get('expected_stops', []):
            if expected_stop not in extracted:
                print(f"✓ 正确移除停止词内容: {expected_stop}")
            else:
                print(f"✗ 停止词内容未被移除: {expected_stop}")
        
        # 检查语法有效性
        is_valid = extractor._is_valid_python(extracted)
        print(f"语法检查: {'✓ 有效' if is_valid else '✗ 无效'}")


def test_bigcode_stop_words():
    """测试BigCode停止词的具体行为"""
    print("\n" + "=" * 80)
    print("BigCode停止词行为测试")
    print("=" * 80)
    
    extractor = HumanEvalExtractor()
    
    test_cases = [
        {
            "name": "\\ndef停止词测试",
            "input": "def func1():\n    return 1\n\ndef func2():\n    return 2",
            "description": "第二个函数应该被移除"
        },
        {
            "name": "\\n#停止词测试", 
            "input": "def func():\n    return 42\n# This comment should be removed",
            "description": "注释应该被移除"
        },
        {
            "name": "\\n@停止词测试",
            "input": "def func():\n    return 42\n@decorator\ndef other():\n    pass",
            "description": "装饰器及后续内容应该被移除"
        },
        {
            "name": "\\nclass停止词测试",
            "input": "def func():\n    return 42\nclass MyClass:\n    pass",
            "description": "类定义应该被移除"
        },
        {
            "name": "\\nprint停止词测试",
            "input": "def func():\n    return 42\nprint('test')",
            "description": "print语句应该被移除"
        },
        {
            "name": "\\nif停止词测试",
            "input": "def func():\n    return 42\nif __name__ == '__main__':\n    func()",
            "description": "if语句应该被移除"
        }
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {case['name']}")
        print(f"描述: {case['description']}")
        print("-" * 40)
        print(f"输入:\n{case['input']}")
        
        extracted = extractor.extract_code(case['input'])
        print(f"\n提取结果:\n{extracted}")
        
        # 检查语法有效性
        is_valid = extractor._is_valid_python(extracted)
        print(f"语法检查: {'✓ 有效' if is_valid else '✗ 无效'}")
        
        # 基本的停止词效果检查
        lines = extracted.split('\n')
        func_lines = [line for line in lines if line.strip().startswith('def ')]
        print(f"函数数量: {len(func_lines)} (期望: 1)")


if __name__ == "__main__":
    demo_bigcode_extraction()
    test_import_preservation()
    test_bigcode_stop_words() 