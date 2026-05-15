# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/ext_a_agent_profile.py
"""
Ext-A: 人物画像扩展（文化背景 / 情感依附 / 个人特质）。
覆盖 EmoBench cultural_value（282条）/ sentimental_value（274条）/ persona（272条）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal, Tuple
import random


@dataclass
class CulturalContext:
    background: str   # east_asian_collectivist | western_individualist | south_asian_hierarchical | latin_relational | nordic_egalitarian
    key_values: Dict[str, str] = field(default_factory=dict)


@dataclass
class SentimentalObject:
    object_id: str
    origin_story: str    # received_from_deceased_relative | symbol_of_first_achievement | gift_from_romantic_partner | last_memento_of_childhood
    emotional_weight: Literal["low", "medium", "high", "irreplaceable"]


@dataclass
class PersonaTrait:
    trait_type: Literal["phobia", "preference", "personality", "value"]
    trait_id: str          # phobia_enclosed_spaces | introvert | perfectionist | ...
    triggers: List[str] = field(default_factory=list)
    emotion_modifier: str = ""


@dataclass
class AgentProfile:
    """叠加在 AgentState 上的人物画像，激活 Ext-A 时使用"""
    cultural_context: Optional[CulturalContext] = None
    sentimental_objects: Dict[str, SentimentalObject] = field(default_factory=dict)
    persona_traits: List[PersonaTrait] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# 文化背景修正规则
# ─────────────────────────────────────────────────────────────────────────────

CULTURAL_MODIFIER_RULES: Dict[Tuple, str] = {
    # 东亚集体主义文化
    ("east_asian_collectivist", "public_failure"):
        "shame",
    ("east_asian_collectivist", "anger_toward_senior"):
        "suppressed_frustration",
    ("east_asian_collectivist", "goal_achieved_publicly"):
        "pride_with_modesty",
    ("east_asian_collectivist", "others_goal_achieved_in_group"):
        "vicarious_pride",

    # 西方个人主义文化
    ("western_individualist", "conflict_with_authority"):
        "indignation",
    ("western_individualist", "personal_boundary_violated"):
        "anger",

    # 高权力距离文化（南亚层级型）
    ("south_asian_hierarchical", "public_disagreement_with_senior"):
        "anxiety_plus_shame",
    ("south_asian_hierarchical", "goal_blocked_by_superior"):
        "resigned_disappointment",

    # 拉丁关系型文化
    ("latin_relational", "betrayal_by_close_friend"):
        "grief_plus_anger",
    ("latin_relational", "group_celebration"):
        "intense_communal_joy",

    # 北欧平等主义文化
    ("nordic_egalitarian", "status_display"):
        "discomfort_with_hierarchy",
    ("nordic_egalitarian", "direct_criticism"):
        "calm_receptiveness",
}

# ─────────────────────────────────────────────────────────────────────────────
# 情感依附规则
# ─────────────────────────────────────────────────────────────────────────────

SENTIMENTAL_VALUE_RULES: Dict[Tuple, str] = {
    ("loss", "irreplaceable"):          "grief",
    ("loss", "high"):                   "deep_sadness",
    ("loss", "medium"):                 "sadness",
    ("loss", "low"):                    "mild_annoyance",
    ("damaged", "irreplaceable"):       "distress_plus_grief",
    ("damaged", "high"):                "distress",
    ("threat_to", "high"):              "anxiety",
    ("threat_to", "irreplaceable"):     "intense_anxiety",
    ("recovery_of", "high"):            "relief_with_residual_anxiety",
    ("recovery_of", "irreplaceable"):   "overwhelming_relief",
    ("replacement_offered_for", "irreplaceable"):
        "indignation",
}

# ─────────────────────────────────────────────────────────────────────────────
# 个人特质规则
# ─────────────────────────────────────────────────────────────────────────────

PERSONA_TRAIT_RULES: Dict[str, Dict] = {
    "phobia_enclosed_spaces": {
        "trigger_keywords": ["small_room", "elevator", "locked", "confined"],
        "emotion_override":  "fear",
        "intensity":         "high",
        "overrides_normal_reaction": True,
    },
    "phobia_public_speaking": {
        "trigger_keywords": ["present_to_crowd", "speech", "performance"],
        "emotion_override":  "anxiety",
        "intensity":         "high",
        "overrides_normal_reaction": True,
    },
    "perfectionist": {
        "trigger_keywords": ["minor_mistake", "not_best_performance", "small_error"],
        "emotion_modifier":  "shame_disproportionate",
        "overrides_normal_reaction": False,
    },
    "introvert": {
        "trigger_keywords": ["large_social_gathering", "forced_socializing"],
        "emotion_modifier":  "adds_anxiety",
        "overrides_normal_reaction": False,
    },
    "high_achievement_orientation": {
        "trigger_keywords": ["peer_success_in_same_domain"],
        "emotion_modifier":  "adds_envy",
        "overrides_normal_reaction": False,
    },
    "conflict_avoidant": {
        "trigger_keywords": ["direct_confrontation", "argument"],
        "emotion_modifier":  "suppresses_anger_to_anxiety",
        "overrides_normal_reaction": False,
    },
    "strong_fairness_value": {
        "trigger_keywords": ["unfair_treatment", "rule_broken_by_others"],
        "emotion_modifier":  "amplifies_indignation",
        "overrides_normal_reaction": False,
    },
}


def apply_profile_modifier(
    base_emotion: str,
    agent_profile: AgentProfile,
    social_context: str,
    sentimental_event: Optional[str] = None,
    sentimental_object_id: Optional[str] = None,
    trigger_keyword: Optional[str] = None,
) -> str:
    """
    应用人物画像修正规则。
    优先级：PERSONA > SENTIMENTAL > CULTURAL > base_emotion
    """
    # 1. PERSONA_TRAIT_RULES（最高优先级）
    for trait in agent_profile.persona_traits:
        rule = PERSONA_TRAIT_RULES.get(trait.trait_id, {})
        if trigger_keyword and trigger_keyword in rule.get("trigger_keywords", []):
            if rule.get("overrides_normal_reaction"):
                return rule["emotion_override"]
            else:
                modifier = rule.get("emotion_modifier", "")
                if "adds_" in modifier:
                    added = modifier.replace("adds_", "")
                    return f"{base_emotion}+{added}"
                elif "suppresses" in modifier:
                    parts = modifier.split("_to_")
                    if len(parts) == 2:
                        return parts[1]
                elif "amplifies" in modifier:
                    return f"intense_{base_emotion}"
                elif "disproportionate" in modifier:
                    return f"{base_emotion}_disproportionate"

    # 2. SENTIMENTAL_VALUE_RULES
    if sentimental_event and sentimental_object_id:
        obj = agent_profile.sentimental_objects.get(sentimental_object_id)
        if obj:
            key = (sentimental_event, obj.emotional_weight)
            if key in SENTIMENTAL_VALUE_RULES:
                return SENTIMENTAL_VALUE_RULES[key]

    # 3. CULTURAL_MODIFIER_RULES
    if agent_profile.cultural_context:
        key = (agent_profile.cultural_context.background, social_context)
        if key in CULTURAL_MODIFIER_RULES:
            return CULTURAL_MODIFIER_RULES[key]

    return base_emotion


class AgentProfileExtension:
    """人物画像扩展，附加到 SocialBeliefTracker"""

    def __init__(self, tracker):
        self.tracker = tracker
        self.profiles: Dict[str, AgentProfile] = {}

    def set_agent_profile(
        self,
        agent: str,
        cultural_context: Optional[CulturalContext] = None,
        sentimental_objects: Optional[Dict[str, SentimentalObject]] = None,
        persona_traits: Optional[List[PersonaTrait]] = None,
    ):
        profile = AgentProfile(
            cultural_context=cultural_context,
            sentimental_objects=sentimental_objects or {},
            persona_traits=persona_traits or [],
        )
        self.profiles[agent] = profile
        return profile

    def get_modified_emotion(
        self,
        agent: str,
        base_emotion: str,
        social_context: str,
        sentimental_event: Optional[str] = None,
        sentimental_object_id: Optional[str] = None,
        trigger_keyword: Optional[str] = None,
    ) -> str:
        profile = self.profiles.get(agent)
        if profile is None:
            return base_emotion
        return apply_profile_modifier(
            base_emotion, profile, social_context,
            sentimental_event, sentimental_object_id, trigger_keyword
        )

    # ─────────────────────────────────────────────
    # Q23-Q27 问题类型
    # ─────────────────────────────────────────────

    def q_cultural_shift(self, agent: str, alt_culture: str, event: str) -> Optional[Dict]:
        """Q23: 文化背景切换"""
        profile = self.profiles.get(agent)
        if not profile or not profile.cultural_context:
            return None
        current_culture = profile.cultural_context.background
        emotions = self.tracker.get_agent_emotion(agent)
        current_emotion = emotions[0] if emotions else "neutral"
        # 查询 alt_culture 的反应
        alt_key = (alt_culture, event)
        alt_emotion = CULTURAL_MODIFIER_RULES.get(alt_key, "similar reaction")
        same = alt_emotion == current_emotion
        return {
            "question_type": "cultural_shift",
            "question": (
                f"If {agent} came from a {alt_culture} background instead, "
                f"would their reaction to {event} be the same?"
            ),
            "GT": (
                f"{'Possibly yes' if same else 'No'}. "
                f"Under {alt_culture}, the reaction would be {alt_emotion} "
                f"(vs. {current_emotion} under {current_culture})."
            ),
            "metadata": {
                "agent": agent,
                "current_culture": current_culture,
                "alt_culture": alt_culture,
                "current_emotion": current_emotion,
                "alt_emotion": alt_emotion,
            },
        }

    def q_cultural_reason(self, agent: str) -> Optional[Dict]:
        """Q24: 文化原因解释"""
        profile = self.profiles.get(agent)
        if not profile or not profile.cultural_context:
            return None
        culture = profile.cultural_context.background
        key_values = profile.cultural_context.key_values
        emotions = self.tracker.get_agent_emotion(agent)
        emotion = emotions[0] if emotions else "neutral"
        return {
            "question_type": "cultural_reason",
            "question": f"Why does {agent}'s reaction differ from a typical person?",
            "GT": (
                f"{agent}'s cultural background ({culture}) shapes their response. "
                f"Key values: {key_values}. "
                f"This leads to {emotion} rather than a more 'standard' reaction."
            ),
            "metadata": {"agent": agent, "culture": culture, "emotion": emotion},
        }

    def q_sentimental_inference(
        self, agent: str, obj_id: str, event_type: str
    ) -> Optional[Dict]:
        """Q25: 情感依附推断"""
        profile = self.profiles.get(agent)
        if not profile:
            return None
        obj = profile.sentimental_objects.get(obj_id)
        if not obj:
            return None
        modified = self.get_modified_emotion(
            agent, "disappointment", "loss",
            sentimental_event=event_type,
            sentimental_object_id=obj_id,
        )
        return {
            "question_type": "sentimental_inference",
            "question": (
                f"Why does {agent} react so strongly to the {event_type} of {obj_id}?"
            ),
            "GT": (
                f"Because {obj_id} is not ordinary to {agent}. "
                f"It was {obj.origin_story}, making it {obj.emotional_weight}. "
                f"This explains the intense reaction: {modified}."
            ),
            "metadata": {
                "agent": agent, "object": obj_id,
                "origin_story": obj.origin_story,
                "weight": obj.emotional_weight,
                "emotion": modified,
            },
        }

    def q_trait_driven_emotion(
        self, agent: str, situation: str, trigger_keyword: str
    ) -> Optional[Dict]:
        """Q26: 特质驱动的情绪"""
        profile = self.profiles.get(agent)
        if not profile or not profile.persona_traits:
            return None
        base = "neutral"
        modified = self.get_modified_emotion(
            agent, base, situation, trigger_keyword=trigger_keyword
        )
        trait_id = None
        for t in profile.persona_traits:
            rule = PERSONA_TRAIT_RULES.get(t.trait_id, {})
            if trigger_keyword in rule.get("trigger_keywords", []):
                trait_id = t.trait_id
                break
        if not trait_id:
            return None
        return {
            "question_type": "trait_driven_emotion",
            "question": (
                f"Given that {agent} has the trait '{trait_id}', "
                f"how would {agent} feel in the situation: {situation}?"
            ),
            "GT": modified,
            "metadata": {
                "agent": agent, "trait_id": trait_id,
                "situation": situation, "emotion": modified,
            },
        }

    def q_trait_vs_normal(
        self, agent: str, situation: str, trigger_keyword: str
    ) -> Optional[Dict]:
        """Q27: 特质 vs 普通人反应"""
        profile = self.profiles.get(agent)
        if not profile or not profile.persona_traits:
            return None
        normal_emotion = "neutral"
        agent_emotion = self.get_modified_emotion(
            agent, normal_emotion, situation, trigger_keyword=trigger_keyword
        )
        same = normal_emotion == agent_emotion
        return {
            "question_type": "trait_vs_normal",
            "question": (
                f"Would someone without {agent}'s traits react the same way "
                f"in the situation: {situation}?"
            ),
            "GT": (
                f"{'Yes, similarly.' if same else 'No. '}"
                + (f"A typical person would feel {normal_emotion}, "
                   f"but {agent} feels {agent_emotion} due to their traits." if not same else "")
            ),
            "metadata": {
                "agent": agent, "normal_emotion": normal_emotion,
                "agent_emotion": agent_emotion, "same": same,
            },
        }
