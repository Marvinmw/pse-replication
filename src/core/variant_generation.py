# === Algorithm 1 - Constrained Diversity Sampling: Sample N different personalities per batch, cycle sampling until target quantity is met ===
# Supports emotion template fusion, prompt strictly follows scn_kernel.py constrained style

import random
from .emotion_personality_templates import EMOTION_TEMPLATES, PERSONALITY_TEMPLATES, DISTURBANCE_TEMPLATES
import json

# Optional: Multiple expression styles
REWRITE_STYLES = [
    "Please rewrite", "Please re-express", "Please describe in a different way", "Please write in a different language style"
]

class VariantPromptGenerator:
    """
    Algorithm 1 implementation class: Template-based emotion-aware variant generation (constrained diversity sampling)
    """
    def __init__(self, emotion_templates=None, personality_templates=None, disturbance_templates=None):
        self.emotion_templates = emotion_templates or EMOTION_TEMPLATES
        self.personality_templates = personality_templates or PERSONALITY_TEMPLATES
        self.disturbance_templates = disturbance_templates or DISTURBANCE_TEMPLATES

    def sample_emotion(self):
        return random.choice(list(self.emotion_templates.keys()))

    def sample_personalities(self, n):
        return random.sample(list(self.personality_templates.keys()), n)

    def sample_disturbance(self):
        return random.choice(list(self.disturbance_templates.keys()))

    def sample_style(self):
        return random.choice(REWRITE_STYLES)

    def build_constrained_prompt(self, original_prompt, personalities, batch_size, emotion=None,
                                 disturbance_level=None, style=None, invariant="signature"):
        """
        Build constrained batch sampling prompt, fuse emotion descriptions, strictly maintain interface constraints

        invariant: which interface invariant to enforce.
            "signature"    — HumanEval form: the prompt carries a `def ...` line, and that
                             line must survive verbatim. This is the paper's original setting
                             and stays the default, so existing behaviour is unchanged.
            "assert_block" — MBPP form: the prompt is a natural-language description plus the
                             benchmark's own assert statements, and there is no signature line
                             to anchor on. The asserts carry the interface (function name and
                             arity), so they are what must survive verbatim.

        Keeping one invariant per benchmark matters because the cross-benchmark comparison is
        only meaningful if both sides are held to an equally strict, mechanically checkable
        constraint.
        """
        # === 1. Sampling elements ===
        emotion = emotion or self.sample_emotion()
        disturbance_level = disturbance_level or self.sample_disturbance()
        style = style or self.sample_style()

        # === 2. Get template content ===
        emotion_desc = self.emotion_templates[emotion]
        disturbance_desc = self.disturbance_templates[disturbance_level]

        # === 3. Build personality description list ===
        personality_descs = [
            f"{p}: {json.dumps(self.personality_templates[p])}"
            for p in personalities
        ]
        personalities_str = "\n".join([f"{desc}" for i, desc in enumerate(personality_descs)])

        # === 4. Enhanced interface constraint description ===
        if invariant == "assert_block":
            constraint_text = (
                "CRITICAL REQUIREMENT: The original prompt ends with a block of test assertions "
                "(lines beginning with 'assert'). Every one of those assert lines MUST be reproduced "
                "EXACTLY, character for character, in the rewritten version, and none may be added, "
                "removed or reordered. They define the required function name, its number of "
                "arguments and its expected outputs, so altering them changes the task itself. "
                "Only the natural-language description above the assertions may be rewritten. "
                "Do not introduce a function definition, and do not rename anything that appears "
                "inside the assertions."
            )
            examples_text = (
                'IMPORTANT EXAMPLES:\n'
                '- If original contains "assert similar_elements((3,4,5,6),(5,7,4,10)) == (4,5)", '
                'this EXACT line must appear in the rewritten version\n'
                '- The assertion block must stay verbatim and complete; only the description above it changes\n'
                '- Do not reword, reformat, or re-indent any assertion'
            )
        else:
            constraint_text = (
            "CRITICAL REQUIREMENT: If the original prompt contains function definitions (with 'def' keyword), "
            "function signatures, type hints, or imports, these MUST be preserved EXACTLY as they are. "
            "Only the docstring content, comments, and natural language descriptions can be modified. "
            "Function name, parameter types, return types, and import statements must remain completely unchanged. "
            "PARAMETER NAMING RULES: "
            "- Parameters WITHOUT default values can have their names changed (e.g., 'numbers' -> 'input_list') "
            "- Parameters WITH default values MUST keep their original names (because callers may use keyword arguments) "
            "- All parameter types and default values must remain exactly the same "
                "The function signature line (starting with 'def') must appear in the rewritten prompt exactly as in the original."
            )
            examples_text = (
                'IMPORTANT EXAMPLES:\n'
                '- If original contains "def rolling_max(numbers: List[int]) -> List[int]:", '
                'this EXACT line must appear in the rewritten version\n'
                '- If original contains "from typing import List, Tuple", this EXACT line must appear in the rewritten version\n'
                '- Parameter naming examples:\n'
                '  * "def func(data: List[int]) -> int:" can become "def func(input_data: List[int]) -> int:" (no default value)\n'
                '  * "def func(data: List[int], threshold=10) -> int:" MUST stay "def func(data: List[int], threshold=10) -> int:" (has default value)\n'
                '- Only modify docstrings, comments, and natural language explanations'
            )

        # === 5. Build enhanced constrained prompt ===
        prompt = f"""
You are a professional programming prompt rewriting expert. Now you need to rewrite in the style of the following programmer personality:

{personalities_str}

Emotion setting: {json.dumps(emotion_desc)}

Task requirement: {style} the following programming-related prompt, requirements:
- {disturbance_desc}
- CRITICAL: {constraint_text}
- Keep the original technical requirements and functional requirements unchanged
- Reflect your current emotional state and personality characteristics
- Ensure the rewritten prompt is still clear and understandable
- Ensure the rewritten prompt content is diverse

{examples_text}

Original prompt:
{original_prompt}

Please strictly output {batch_size} variants in the following JSON format:

{{
    "variants": [
        "Rewritten prompt content 1", "Rewritten prompt content 2", ...
    ]
}}

Requirement: variants is a list of {batch_size} elements, each element is a rewritten prompt content that preserves all function signatures and imports.
"""
        return prompt, dict(emotion=emotion, personalities=personalities,
                             disturbance=disturbance_level, style=style, invariant=invariant)

    def generate_variant_prompts(self, original_prompt, num_variants=10, batch_personality_num=3):
        """
        Batch generate diverse variant prompts (N different personalities per batch, cycle sampling until target quantity is met)
        """
        prompts = []
        meta = []
        total = 0
        while total < num_variants:
            n = min(batch_personality_num, num_variants - total)
            personalities = self.sample_personalities(n)
            p, m = self.build_constrained_prompt(original_prompt, personalities, batch_size=n)
            prompts.append(p)
            meta.append(m)
            total += n
        return prompts, meta 