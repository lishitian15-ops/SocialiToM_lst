# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/social_consequence_rules.py
"""
SocialIQA 9 维度规则引擎。
覆盖 xIntent / xReact / xWant / oReact / oEffect / xNeed / xEffect / xAttr / oWant
"""

from typing import Dict, List, Optional, Tuple, Any


# ─────────────────────────────────────────────────────────────────────────────
# 9 维度规则表
# ─────────────────────────────────────────────────────────────────────────────

# xIntent：行为者意图（"为什么X做了这件事"）
X_INTENT_RULES: Dict[Tuple, str] = {
    ("helped_other", "voluntary"):              "wanted to help",
    ("helped_other", "social_obligation"):      "felt obligated",
    ("harmed_other", "intentional"):            "wanted to hurt or gain advantage",
    ("harmed_other", "accidental"):             "did not intend harm",
    ("shared_good_news", "any"):                "wanted to share joy / inform others",
    ("asked_for_help", "goal_critical"):        "urgently needed assistance",
    ("refused_request", "personal_boundary"):  "needed to protect personal boundaries",
    ("missed_deadline", "unintentional"):       "unable to finish on time",
    ("gave_gift", "close_relationship"):        "wanted to express care",
    ("criticized_other", "honest_feedback"):    "wanted to help improve",
    ("criticized_other", "hostile"):            "wanted to put down or control",
    ("lied_to_other", "protect_listener"):      "wanted to protect the other person",
    ("lied_to_other", "self_benefit"):          "wanted personal gain",
}

# xReact：行为者自身反应情绪（→ EMOTION_RULES）
# 直接使用 emotion_rules.get_emotion_from_goal_event

# xWant：行为者之后想做什么
X_WANT_RULES: Dict[Tuple, str] = {
    ("goal_achieved", "high", "any"):           "celebrate or share the success",
    ("caused_harm", "unintentional", "close"):  "apologize and make amends",
    ("caused_harm", "unintentional", "any"):    "apologize",
    ("caused_harm", "intentional", "guilt"):    "hide or justify the action",
    ("goal_blocked", "by_agent", "high"):       "confront or address the blocker",
    ("goal_blocked", "by_circumstance", "high"): "find an alternative path",
    ("helped_other", "success"):                "feel good and continue helping",
    ("received_criticism", "valid"):            "improve and do better",
    ("received_criticism", "unfair"):           "defend oneself or distance",
    ("missed_deadline", "critical_goal"):       "apologize and promise to catch up",
    ("betrayed_by_other", "close"):             "confront and seek explanation",
}

# oReact：他人对行为者行为的情绪反应（→ EMOTION_RULES for other）
# 同样使用 emotion_rules，但切换到 oReact 视角

# oEffect：他人受到的实际影响
O_EFFECT_RULES: Dict[Tuple, str] = {
    ("helped", "high"):                         "feels supported and grateful",
    ("harmed_unintentionally", "critical"):      "is hurt but may forgive",
    ("harmed_intentionally", "any"):             "feels betrayed and angry",
    ("informed_of_good_news", "any"):            "feels happy and engaged",
    ("missed_commitment_to", "high"):            "must find alternative plan",
    ("received_gift", "appropriate"):            "feels appreciated and happy",
    ("received_criticism", "harsh"):             "feels hurt or defensive",
    ("lied_to", "discovered"):                   "feels betrayed",
    ("lied_to", "undiscovered"):                 "acts on false information",
}

# xNeed：行为者在事件前需要什么
X_NEED_RULES: Dict[Tuple, str] = {
    ("help_other", "any"):                      "know what the other person needs",
    ("give_presentation", "important"):         "prepare thoroughly beforehand",
    ("make_important_decision", "critical"):    "gather sufficient information",
    ("apologize", "any"):                       "acknowledge the wrongdoing first",
    ("achieve_goal", "competitive"):            "outperform others or meet criteria",
    ("maintain_relationship", "close"):         "consistent communication and care",
    ("complete_project", "deadline"):           "adequate time and resources",
}

# xEffect：行为对行为者自身的影响
X_EFFECT_RULES: Dict[Tuple, str] = {
    ("helped_other", "success"):                "gains trust and goodwill",
    ("harmed_other", "intentional"):            "damages relationships; risks retaliation",
    ("achieved_goal", "high"):                  "gains confidence and motivation",
    ("missed_deadline", "any"):                 "loses credibility; faces consequences",
    ("maintained_honesty", "difficult"):        "preserves integrity",
    ("lied_successfully", "self_benefit"):      "short-term gain; long-term trust risk",
}

# xAttr：他人对行为者的归因（品格评估）
X_ATTR_RULES: Dict[Tuple, str] = {
    ("helped_voluntarily", "any"):              "kind, generous, caring",
    ("harmed_intentionally", "any"):            "cruel, selfish, malicious",
    ("lied_to_protect", "discovered"):          "well-intentioned but dishonest",
    ("achieved_goal_ethically", "high"):        "competent, hardworking, principled",
    ("missed_commitment_repeatedly", "any"):    "unreliable, irresponsible",
    ("stood_up_for_principle", "any"):          "principled, brave",
    ("abandoned_principle_for_gain", "any"):    "opportunistic, untrustworthy",
}

# oWant：他人在事件后想做什么（基于 xWant 逻辑翻转）
O_WANT_RULES: Dict[Tuple, str] = {
    ("received_help", "significant"):           "express gratitude; reciprocate",
    ("harmed_by_other", "intentional"):         "seek justice or distance",
    ("harmed_by_other", "accidental"):          "seek apology; may forgive",
    ("praised_by_other", "genuine"):            "continue the praised behavior",
    ("criticized_by_other", "fair"):            "improve; learn from feedback",
    ("betrayed_by_other", "close"):             "seek explanation or end relationship",
    ("missed_commitment_by_other", "critical"): "find alternative; reduce reliance",
}


def get_social_consequence(
    dimension: str,
    event_type: str,
    context: str,
    relationship: Optional[str] = None,
    intentional: bool = True,
    importance: Optional[str] = None,
) -> str:
    """
    查询社会后果规则。
    dimension: xIntent | xReact | xWant | oReact | oEffect | xNeed | xEffect | xAttr | oWant
    """
    rule_tables = {
        "xIntent":  X_INTENT_RULES,
        "xWant":    X_WANT_RULES,
        "oEffect":  O_EFFECT_RULES,
        "xNeed":    X_NEED_RULES,
        "xEffect":  X_EFFECT_RULES,
        "xAttr":    X_ATTR_RULES,
        "oWant":    O_WANT_RULES,
    }

    if dimension in ("xReact", "oReact"):
        # 直接调用 emotion_rules
        from ..core.emotion_rules import get_emotion_from_goal_event
        if dimension == "xReact":
            return get_emotion_from_goal_event(
                goal_importance=importance or "medium",
                event_outcome="blocked" if "harm" in event_type or "fail" in event_type else "achieved",
                intentional=intentional,
            )
        else:
            # oReact: 从他人视角
            return get_emotion_from_goal_event(
                goal_importance=importance or "medium",
                event_outcome="blocked" if "harm" in event_type else "achieved",
                causal_agent="actor",
                intentional=intentional,
            )

    table = rule_tables.get(dimension, {})
    # 尝试匹配（带 context 和 relationship）
    keys_to_try = [
        (event_type, context, relationship) if relationship else None,
        (event_type, context),
        (event_type, "any"),
    ]
    for key in keys_to_try:
        if key and key in table:
            return table[key]

    return "None of the above"
