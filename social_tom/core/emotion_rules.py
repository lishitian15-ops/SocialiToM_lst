# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/emotion_rules.py
"""
情绪规则引擎。
情绪 = f(目标结果 × 重要性 × 上下文) 的确定性函数。
"""

from typing import Optional, Tuple, Dict

# ─────────────────────────────────────────────────────────────────────────────
# 核心情绪规则表（25+ 条）
# key: (goal_outcome, importance, [causal_type], [context])
# value: emotion_label
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_RULES: Dict[Tuple, str] = {
    # ── 目标实现 ──────────────────────────────────────────────────────────────
    ("goal_achieved", "critical"):                              "elation",
    ("goal_achieved", "high"):                                  "happiness",
    ("goal_achieved", "medium"):                                "satisfaction",
    ("goal_achieved", "low"):                                   "mild_pleasure",

    # 公开认可 → 自豪
    ("goal_achieved", "high", "publicly_recognized"):           "pride",
    ("goal_achieved", "critical", "publicly_recognized"):       "elation_with_pride",

    # ── 目标受阻：被他人故意阻碍 ──────────────────────────────────────────────
    ("goal_blocked", "critical", "by_agent", "intentional"):    "anger",
    ("goal_blocked", "high", "by_agent", "intentional"):        "frustration",
    ("goal_blocked", "medium", "by_agent", "intentional"):      "annoyance",
    ("goal_blocked", "low", "by_agent", "intentional"):         "mild_annoyance",

    # ── 目标受阻：非故意（被他人无意阻碍）────────────────────────────────────
    ("goal_blocked", "critical", "by_agent", "unintentional"):  "disappointment",
    ("goal_blocked", "high", "by_agent", "unintentional"):      "mild_frustration",

    # ── 目标受阻：环境/情形原因 ──────────────────────────────────────────────
    ("goal_blocked", "critical", "by_circumstance"):            "despair",
    ("goal_blocked", "high", "by_circumstance"):                "disappointment",
    ("goal_blocked", "medium", "by_circumstance"):              "mild_disappointment",
    ("goal_blocked", "low", "by_circumstance"):                 "mild_annoyance",

    # ── 目标受阻：在众人面前 + 隐私需求 ─────────────────────────────────────
    ("goal_blocked", "witnessed_by_others", "wanted_privacy"):  "embarrassment",
    ("goal_blocked", "high", "by_agent", "intentional", "public"):  "humiliation",

    # ── 造成他人伤害 ─────────────────────────────────────────────────────────
    ("caused_harm", "unintentional", "close_relationship"):     "guilt",
    ("caused_harm", "unintentional", "any"):                    "regret",
    ("caused_harm", "intentional", "any"):                      "shame_or_satisfaction",  # 取决于道德倾向

    # ── 他人的不幸/成功 ──────────────────────────────────────────────────────
    ("others_failure", "rival", "high"):                        "schadenfreude",
    ("others_success", "close_other", "high"):                  "vicarious_joy",
    ("others_success", "same_domain_rival", "critical"):        "envy",

    # ── 威胁/风险 ────────────────────────────────────────────────────────────
    ("goal_threatened", "critical"):                            "anxiety",
    ("goal_threatened", "high"):                                "worry",

    # ── 期望落空 ─────────────────────────────────────────────────────────────
    ("expectation_violated", "high"):                           "surprise_negative",
    ("expectation_exceeded", "high"):                           "positive_surprise",

    # ── 信任背叛 ─────────────────────────────────────────────────────────────
    ("betrayal", "close_relationship"):                         "heartbreak",
    ("betrayal", "acquaintance"):                               "anger",
}

# V2 复合情绪规则（多目标冲突场景）
COMPOUND_EMOTION_RULES: Dict[Tuple, str] = {
    ("goal_A_achieved", "goal_B_blocked", "same_event"):        "bittersweet",
    ("helping_other", "sacrificing_self_goal", "critical"):     "noble_grief",  # caring_satisfaction + grief
    ("goal_achieved", "caused_incidental_harm"):                "guilty_happiness",
    ("goal_achieved_for_group", "personal_cost_high"):          "self_sacrifice_satisfaction",
    ("goal_achieved", "others_goal_blocked_by_same_event"):     "mixed_joy_guilt",
}


def get_emotion(
    goal_outcome: str,
    importance: str,
    causal_type: Optional[str] = None,
    context: Optional[str] = None,
    relationship: Optional[str] = None,
) -> str:
    """
    确定性情绪查询函数。
    按优先级（最长匹配优先）在规则表中查找对应情绪。
    """
    # 尝试最长键匹配（从4元素到1元素）
    keys_to_try = []
    if causal_type and context:
        keys_to_try.append((goal_outcome, importance, causal_type, context))
    if causal_type:
        keys_to_try.append((goal_outcome, importance, causal_type))
    if context:
        keys_to_try.append((goal_outcome, importance, context))
    keys_to_try.append((goal_outcome, importance))
    keys_to_try.append((goal_outcome,))

    for key in keys_to_try:
        if key in EMOTION_RULES:
            return EMOTION_RULES[key]

    # 关系特殊处理
    if relationship and (goal_outcome, relationship, importance) in EMOTION_RULES:
        return EMOTION_RULES[(goal_outcome, relationship, importance)]

    return "neutral"


def get_emotion_from_goal_event(
    goal_importance: str,
    event_outcome: str,   # "achieved" | "blocked" | "threatened"
    causal_agent: Optional[str] = None,    # None = circumstance, str = agent name
    intentional: bool = True,
    context: Optional[str] = None,
) -> str:
    """
    从目标事件参数计算情绪（更高层抽象）。
    """
    if event_outcome == "achieved":
        goal_outcome = "goal_achieved"
        causal_type = None
    elif event_outcome == "blocked":
        goal_outcome = "goal_blocked"
        if causal_agent:
            causal_type = "by_agent"
            context = "intentional" if intentional else "unintentional"
        else:
            causal_type = "by_circumstance"
    elif event_outcome == "threatened":
        goal_outcome = "goal_threatened"
        causal_type = None
    else:
        return "neutral"

    return get_emotion(goal_outcome, goal_importance, causal_type, context)
