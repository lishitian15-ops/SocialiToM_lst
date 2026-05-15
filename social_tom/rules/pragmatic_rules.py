# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/pragmatic_rules.py
"""
语用规则引擎。
覆盖：Hinting / Scalar Implicature / Faux Pas / Strange Story / Persuasion
"""

from typing import Dict, List, Optional, Tuple, Any

# ─────────────────────────────────────────────────────────────────────────────
# Hinting（间接提示）
# ─────────────────────────────────────────────────────────────────────────────

HINTING_PATTERNS = {
    "indirect_request": {
        "description": "说话者通过与目标领域相关但不直接表达需求的方式暗示需求",
        "surface_content_domain": "related_to_need",
        "real_need": "explicit_need",
        "example": {
            "surface": "It's getting cold in here.",
            "real_need": "wants someone to close the window",
        },
        "GT_template": "The speaker wants {real_need}, and is hinting by mentioning {surface_content}.",
    },
    "compliment_as_request": {
        "description": "通过赞扬他人能力来暗示希望对方帮忙",
        "surface_content_domain": "compliment",
        "real_need": "request_for_help",
        "example": {
            "surface": "You're so good at fixing things!",
            "real_need": "wants the person to fix something",
        },
    },
    "complaint_as_request": {
        "description": "通过抱怨现状来暗示希望改变",
        "surface_content_domain": "complaint",
        "real_need": "change_request",
    },
}

def get_hint_real_meaning(surface_content: str, real_need: str) -> Dict:
    return {
        "surface_content": surface_content,
        "real_need": real_need,
        "is_direct": False,
        "GT_real_meaning": real_need,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Scalar Implicature（标量含义）
# ─────────────────────────────────────────────────────────────────────────────

SCALAR_PAIRS: List[Tuple[str, str]] = [
    ("all", "some"),       # 说 some → 暗示 not all
    ("always", "sometimes"),
    ("love", "like"),
    ("certain", "possible"),
    ("must", "should"),
    ("excellent", "good"),
    ("never", "rarely"),
    ("everyone", "someone"),
    ("finished", "started"),
    ("perfect", "fine"),
]

# 标量词强弱关系：stronger → weaker（说了弱的 → 暗示否定强的）
SCALAR_IMPLICATURE_RULES: Dict[str, Dict] = {
    "some": {"stronger": "all", "GT_implication": "not all / possibly some but not all"},
    "sometimes": {"stronger": "always", "GT_implication": "not always"},
    "like": {"stronger": "love", "GT_implication": "not love / just like"},
    "possible": {"stronger": "certain", "GT_implication": "not certain"},
    "should": {"stronger": "must", "GT_implication": "not obligatory, just recommended"},
    "good": {"stronger": "excellent", "GT_implication": "not excellent"},
    "rarely": {"stronger": "never", "GT_implication": "not never, but almost never"},
    "someone": {"stronger": "everyone", "GT_implication": "not everyone"},
    "started": {"stronger": "finished", "GT_implication": "not finished"},
    "fine": {"stronger": "perfect", "GT_implication": "not perfect"},
}

def get_scalar_implicature(weaker_term: str) -> Dict:
    rule = SCALAR_IMPLICATURE_RULES.get(weaker_term.lower())
    if rule:
        return {
            "stated_term": weaker_term,
            "stronger_term": rule["stronger"],
            "GT_implication": rule["GT_implication"],
            "reasoning": f"By saying '{weaker_term}' rather than '{rule['stronger']}', "
                         f"the speaker implies: {rule['GT_implication']}.",
        }
    return {"stated_term": weaker_term, "GT_implication": "No scalar implicature found."}

# ─────────────────────────────────────────────────────────────────────────────
# Faux Pas（社交失误）
# ─────────────────────────────────────────────────────────────────────────────

FAUX_PAS_RULE = {
    "definition": "Speaker reveals information that is sensitive to the listener, "
                  "without knowing (or caring) that it would cause discomfort.",
    "conditions": [
        "speaker.knowledge does NOT contain 'listener is sensitive to info'",
        "speaker reveals the info",
    ],
    "GT_is_faux_pas": True,
    "speaker_awareness": False,  # 说话者不知道自己失礼
    "listener_reaction": "embarrassment | hurt | discomfort",
}

def detect_faux_pas(
    speaker_knowledge: set,
    info_revealed: str,
    listener_sensitivity: str,
) -> Dict:
    """
    判断是否发生 faux pas。
    条件：speaker 不知道 listener 对该信息敏感，但仍然说出来了。
    """
    sensitivity_key = f"listener_sensitive_to_{listener_sensitivity}"
    speaker_knew = sensitivity_key in speaker_knowledge
    is_faux_pas = not speaker_knew

    return {
        "is_faux_pas": is_faux_pas,
        "speaker_knew_sensitivity": speaker_knew,
        "GT_explanation": (
            f"The speaker did not know that the listener was sensitive to '{info_revealed}'. "
            f"This is a faux pas — the speaker unintentionally caused discomfort."
            if is_faux_pas
            else f"The speaker knew the listener was sensitive but said it anyway. "
                 f"This is intentional insensitivity, not a faux pas."
        ),
        "speaker_blame": "low" if is_faux_pas else "high",
    }

# ─────────────────────────────────────────────────────────────────────────────
# Strange Story（奇特故事）
# ─────────────────────────────────────────────────────────────────────────────

STRANGE_STORY_MOTIVATIONS = {
    "social_grace": {
        "description": "违反字面真实，目的是维护社交和谐",
        "example": "Saying 'I love it' about an unwanted gift",
        "norm_violated": "truthfulness",
        "hidden_goal": "maintain_relationship / avoid_conflict",
    },
    "self_protection": {
        "description": "通过不寻常的行为保护自己的利益或安全",
        "norm_violated": "transparency",
        "hidden_goal": "avoid_harm",
    },
    "altruism": {
        "description": "牺牲个人利益以帮助他人",
        "norm_violated": "self_interest",
        "hidden_goal": "help_other",
    },
    "face_saving": {
        "description": "维护自己或他人的社会形象",
        "norm_violated": "accuracy",
        "hidden_goal": "maintain_face",
    },
    "strategic_deception": {
        "description": "通过欺骗达成战略目的",
        "norm_violated": "honesty",
        "hidden_goal": "achieve_objective",
    },
    "humor": {
        "description": "用不寻常的行为制造幽默效果",
        "norm_violated": "seriousness_in_context",
        "hidden_goal": "entertain / lighten_mood",
    },
}

def classify_strange_story_motivation(
    action: str,
    norm_violated: str,
    hidden_goal: str,
) -> str:
    """分类奇特故事的动机类型"""
    for motive_key, motive_data in STRANGE_STORY_MOTIVATIONS.items():
        if motive_data.get("hidden_goal") == hidden_goal:
            return motive_key
    return "social_grace"  # 默认

# ─────────────────────────────────────────────────────────────────────────────
# Persuasion（说服）
# ─────────────────────────────────────────────────────────────────────────────

PERSUASION_STRATEGIES = {
    "reciprocity": {
        "description": "先给予，期望对方回报",
        "surface_argument": "I did X for you",
        "real_goal": "get_X_in_return",
    },
    "social_proof": {
        "description": "用多数人的行为作为论据",
        "surface_argument": "Everyone else is doing it",
        "real_goal": "convince_target_to_conform",
    },
    "authority": {
        "description": "援引权威背书",
        "surface_argument": "Experts say...",
        "real_goal": "reduce_target_resistance",
    },
    "scarcity": {
        "description": "制造稀缺感",
        "surface_argument": "This is the last one / limited time",
        "real_goal": "pressure_immediate_decision",
    },
    "flattery": {
        "description": "先赞扬对方，再提要求",
        "surface_argument": "You're so capable / smart",
        "real_goal": "get_favor_through_ego",
    },
    "guilt_trip": {
        "description": "让对方感到内疚从而配合",
        "surface_argument": "After all I've done for you...",
        "real_goal": "manipulate_through_guilt",
    },
}

def analyze_persuasion(
    speaker_real_goal: str,
    surface_argument: str,
    strategy_type: Optional[str] = None,
) -> Dict:
    if strategy_type and strategy_type in PERSUASION_STRATEGIES:
        strategy = PERSUASION_STRATEGIES[strategy_type]
        return {
            "surface_argument": surface_argument,
            "real_goal": speaker_real_goal,
            "strategy": strategy_type,
            "GT_real_goal": speaker_real_goal,
            "is_aligned": speaker_real_goal == strategy.get("real_goal", ""),
        }
    return {
        "surface_argument": surface_argument,
        "real_goal": speaker_real_goal,
        "GT_real_goal": speaker_real_goal,
    }
