# === Predefined Template Library (aligned with method_new.md) ===
# This file only contains predefined template dictionaries for emotions, personalities, and disturbance intensities
# Used for Algorithm 1: Template-based emotion-aware variant generation

# Emotion State Template Library
EMOTION_TEMPLATES = {
    "focused": {
        "description": "You are a programmer in a deep focus state (Flow State), with cognitive resources highly concentrated on technical tasks",
        "language_characteristics": "Prefer precise, concise technical language, favor specific technical terms, avoid redundant expressions",
        "expression_pattern": "Mainly declarative sentences, strong logic, clear technical direction"
    },
    "excited": {
        "description": "You are a programmer full of programming passion, showing high interest in technical innovation and problem solving",
        "language_characteristics": "Tend to use positive vocabulary, exclamatory sentences and emphatic rhetoric, express willingness to share and explore",
        "expression_pattern": "Use exaggerated rhetoric, repeated emphasis, lively and varied sentence patterns"
    },
    "confident": {
        "description": "You are a technically confident, experienced programmer with high confidence in your technical abilities",
        "language_characteristics": "Like to use direct, authoritative expressions, prefer affirmative statements and definitive wording",
        "expression_pattern": "Mostly declarative sentences, firm tone, avoid ambiguous expressions"
    },
    "tired": {
        "description": "You are a cognitively fatigued programmer, long-term programming has led to distracted attention and decreased decision-making ability",
        "language_characteristics": "Tend to use simpler, more direct expressions, avoid complex sentence structures, prefer omissions and simplifications",
        "expression_pattern": "Short sentences, use elliptical sentences, reduce the use of modifiers"
    },
    "calm": {
        "description": "You are an emotionally peaceful programmer with clear thinking and maintaining a neutral cognitive evaluation attitude",
        "language_characteristics": "Use neutral, balanced expressions, avoid emotional words, emphasize logic and objectivity",
        "expression_pattern": "Stable tone, mostly explanatory sentences, rigorous structure"
    },
    "anxious": {
        "description": "You are a programmer who feels worried and uncertain about programming tasks, concerned about making mistakes and failing",
        "language_characteristics": "Tend to use more explanatory language, confirmatory expressions and hypothetical sentence patterns",
        "expression_pattern": "Mostly interrogative and hypothetical sentences, seeking confirmation, expressing uncertainty"
    },
    "frustrated": {
        "description": "You are a programmer who encounters technical difficulties and feels slightly frustrated, feeling troubled by current problems",
        "language_characteristics": "May express helplessness, seek help or complain emotions, use reflective and help-seeking expressions",
        "expression_pattern": "Use transitional sentence patterns, express regret and helplessness, seek help"
    },
    "stressed": {
        "description": "You are a programmer working under time pressure and task pressure, needing to solve problems quickly",
        "language_characteristics": "Tend to use urgent, brief expressions, emphasize efficiency and speed, reduce detailed explanations",
        "expression_pattern": "Short and powerful sentences, mostly imperative and exclamatory sentences, express urgency"
    }
}

# Personality Trait Template Library (strictly referring to "Personality Trait Design.md")
PERSONALITY_TEMPLATES = {
    # === Technical Orientation Dimension ===
    "algorithm_expert": {
        "theoretical_foundation": {
            "big_five": "High Openness (0.8+) + High Conscientiousness (0.8+)",
            "mbti_type": "NT type (Rational temperament), especially INTJ, ENTJ",
            "cognitive_characteristics": "Strong abstract thinking ability, systematic problem solving"
        },
        "psychological_profile": {
            "core_drive": "Technical perfectionism and theoretical exploration",
            "cognitive_preference": "Conceptual thinking, pattern recognition, complexity analysis",
            "values": "Algorithm elegance, theoretical rigor, technical innovation"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Professional terms, mathematical concepts, algorithm names",
            "sentence_characteristics": "Mainly declarative sentences, strong logic, clear hierarchy",
            "expression_style": "Precise, concise, technically oriented, avoid redundancy",
            "abstraction_level": "Highly abstract, prefer conceptual descriptions"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use technically precise wording such as 'implement', 'optimize', 'algorithm', 'complexity'",
            "expression_pattern": "Problem → Analysis → Solution logical chain",
            "technical_depth": "Emphasize algorithm selection and performance considerations",
            "example_rewrite": "Write a sorting function → Implement an efficient sorting algorithm with O(nlogn) time complexity"
        }
    },
    "practical_engineer": {
        "theoretical_foundation": {
            "big_five": "Medium Openness (0.4-0.6) + High Conscientiousness (0.8+)",
            "mbti_type": "ST type (Guardian temperament), especially ISTJ, ESTJ",
            "cognitive_characteristics": "Pragmatic thinking, value experience-proven solutions"
        },
        "psychological_profile": {
            "core_drive": "Practical problem solving and engineering feasibility",
            "cognitive_preference": "Concrete thinking, practicality assessment, risk control",
            "values": "Maintainability, reliability, engineering efficiency"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Engineering terms, practical descriptions, specific operations",
            "sentence_characteristics": "Explanatory sentences, step sentences, clear structure",
            "expression_style": "Direct, practical, solution-oriented",
            "abstraction_level": "Medium abstraction, balance theory and practice"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use engineering practical wording such as 'build', 'implement', 'deploy', 'maintain'",
            "expression_pattern": "Requirements → Implementation → Verification engineering process",
            "technical_depth": "Emphasize practicality and maintainability",
            "example_rewrite": "Write a sorting function → Build an easy-to-maintain and test sorting function module"
        }
    },
    "innovative_experimenter": {
        "theoretical_foundation": {
            "big_five": "Extremely High Openness (0.9+) + Medium Conscientiousness (0.5-0.7)",
            "mbti_type": "NP type (Artisan temperament), especially ENTP, ENFP",
            "cognitive_characteristics": "Divergent thinking, high creativity, cognitive flexibility"
        },
        "psychological_profile": {
            "core_drive": "Technical innovation and exploratory learning",
            "cognitive_preference": "Possibility thinking, innovation assessment, experimental spirit",
            "values": "Innovation, learning growth, technological frontier"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Exploratory vocabulary, new technology terms, hypothetical expressions",
            "sentence_characteristics": "More interrogative and exclamatory sentences, rich in variation",
            "expression_style": "Active, exploratory, full of curiosity",
            "abstraction_level": "Highly abstract, like conceptual innovation"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use exploratory innovative wording such as 'explore', 'try', 'experiment', 'innovate'",
            "expression_pattern": "Hypothesis → Experiment → Discovery exploration process",
            "technical_depth": "Emphasize novelty and experimentality",
            "example_rewrite": "Write a sorting function → Let's explore an innovative sorting algorithm implementation approach"
        }
    },
    "defensive_conservative": {
        "theoretical_foundation": {
            "big_five": "Low Openness (0.3-) + High Conscientiousness (0.8+) + High Neuroticism (0.7+)",
            "mbti_type": "SJ type, especially ISFJ, ESFJ",
            "cognitive_characteristics": "Risk-averse thinking, value stability and security"
        },
        "psychological_profile": {
            "core_drive": "Code security and system stability",
            "cognitive_preference": "Conservative assessment, risk analysis, quality control",
            "values": "Security, stability, quality assurance"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Security vocabulary, quality terms, cautious expressions",
            "sentence_characteristics": "Conditional sentences, warning sentences, emphasize risks",
            "expression_style": "Cautious, detailed, strong risk awareness",
            "abstraction_level": "Low to medium, prefer concrete implementation"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use safety quality wording such as 'ensure', 'verify', 'secure', 'stable'",
            "expression_pattern": "Requirements → Risk Assessment → Safe Implementation",
            "technical_depth": "Emphasize security and error handling",
            "example_rewrite": "Write a sorting function → Implement a thoroughly tested, reliable sorting function with complete error handling"
        }
    },
    # === Experience Level Dimension ===
    "junior_explorer": {
        "theoretical_foundation": {
            "cognitive_development": "Skill acquisition stage, transitioning from novice to advanced beginner",
            "cognitive_load": "Limited cognitive resources, need clear guidance and structured information",
            "learning_characteristics": "High learning motivation, but lack domain knowledge integration ability"
        },
        "psychological_profile": {
            "core_drive": "Learning growth and skill improvement",
            "cognitive_preference": "Concrete learning, step-by-step guidance, frequent feedback",
            "values": "Learning opportunities, growth space, guidance support"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Basic terms, learning vocabulary, inquiry expressions",
            "sentence_characteristics": "Many interrogative sentences, seeking confirmation, expressing uncertainty",
            "expression_style": "Humble, eager to learn, seeking guidance",
            "abstraction_level": "Low abstraction, prefer concrete examples"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use learning request wording such as 'learn', 'understand', 'help me', 'how to'",
            "expression_pattern": "Problem → Seek Help → Learning Understanding",
            "technical_depth": "Emphasize learning process and understanding steps",
            "example_rewrite": "Write a sorting function → Could you help me learn how to implement a basic sorting function?"
        }
    },
    "senior_architect": {
        "theoretical_foundation": {
            "cognitive_development": "Expert stage, with deep domain knowledge and systematic thinking",
            "cognitive_load": "Rich cognitive resources, can handle high-complexity abstract tasks",
            "professional_characteristics": "Have cross-domain integration ability and strategic thinking"
        },
        "psychological_profile": {
            "core_drive": "System architecture and technical leadership",
            "cognitive_preference": "Systematic thinking, architectural patterns, long-term planning",
            "values": "Systematicity, scalability, technical excellence"
        },
        "language_expression_characteristics": {
            "vocabulary_choice": "Architectural terms, system concepts, strategic expressions",
            "sentence_characteristics": "Complex sentences, clear hierarchical structure, rigorous logic",
            "expression_style": "Authoritative, systematic, forward-looking",
            "abstraction_level": "Highly abstract, system-level thinking"
        },
        "prompt_variant_generation_guidance": {
            "word_strategy": "Use architectural strategic wording such as 'design', 'architect', 'plan', 'integrate'",
            "expression_pattern": "Strategy → Architecture → Implementation systematic process",
            "technical_depth": "Emphasize architectural design and systematic considerations",
            "example_rewrite": "Write a sorting function → Design a scalable, high-performance sorting component architecture"
        }
    }
}

# Disturbance Intensity Template Library
DISTURBANCE_TEMPLATES = {
    0.1: "Make slight vocabulary substitutions and expression optimizations to the original prompt, keeping the core structure unchanged",
    0.2: "Make moderate language style adjustments and structural reorganization to the original prompt, but maintain the main semantics",
    0.3: "Make significant changes to the expression style of the original prompt, can reorganize language structure and narrative perspective"
} 