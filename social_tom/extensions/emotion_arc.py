# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/ext_c_emotion_arc.py
"""
Ext-C: 情绪弧线扩展。
覆盖 EmoBench emotion_transition（268条）/ mixture_of_emotions（278条）/ unexpected_outcome（276条）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal
from ..core.belief_tracker import SocialBeliefTracker
from ..core.emotion_rules import get_emotion_from_goal_event, get_emotion, COMPOUND_EMOTION_RULES


# ─────────────────────────────────────────────────────────────────────────────
# 3种弧线模板
# ─────────────────────────────────────────────────────────────────────────────

ARC_TEMPLATE_C1 = {
    "name": "C1_negative_accumulation_to_release",
    "description": "负面积累 → 调节活动 → 释放",
    "phases": [
        "Phase 1 [负面积累]: declare_goal + social_event(failure × n)",
        "Phase 2 [调节活动]: regulation_activity（与原目标领域无关）",
        "Phase 3 [情绪释放]: accumulated_stress + regulation → relief/satisfaction/renewed_hope",
    ],
    "final_emotion_rule": "accumulated_negative + regulation_activity → relief",
    "question_type": "arc_final_emotion",
}

ARC_TEMPLATE_C2 = {
    "name": "C2_expectation_to_recognition",
    "description": "期望建立 → 期望落空 → 迟来的认可",
    "phases": [
        "Phase 1 [期望建立]: declare_goal(recognition) + communicate_indirectly(effort_signal)",
        "Phase 2 [期望落空]: inaction + time_passes → disappointment+uncertainty",
        "Phase 3 [迟来的认可]: communicate_directly(genuine_praise) → gratitude+positive_surprise",
    ],
    "final_emotion_rule": "expected_disappointment → unexpected_joy(late_recognition)",
    "question_type": "arc_final_emotion",
}

ARC_TEMPLATE_C3 = {
    "name": "C3_overload_to_collapse",
    "description": "压力积累 → 最后一根稻草 → 崩溃式释放",
    "phases": [
        "Phase 1 [压力积累]: declare_goal(多个, high/critical) + social_event(setback × n)",
        "Phase 2 [触发点]: social_event(final_minor_setback)（最后一根稻草）",
        "Phase 3 [崩溃式释放]: express_emotion(unexpected_reaction, authentic=True)",
    ],
    "unexpected_reactions": [
        "breakdown_laughter", "uncontrollable_crying",
        "sudden_calm", "inappropriate_humor"
    ],
    "final_emotion_rule": "accumulated_exhaustion → unexpected_reaction",
    "question_type": "unexpected_explain",
}


@dataclass
class ArcPhase:
    phase_name: str
    events: List[str] = field(default_factory=list)
    emotion_state: str = "neutral"


@dataclass
class EmotionArc:
    arc_template: str  # C1 / C2 / C3
    agent: str
    phases: List[ArcPhase] = field(default_factory=list)
    final_emotion: str = "neutral"
    arc_description: str = ""


class EmotionArcExtension:
    """情绪弧线扩展"""

    def __init__(self, tracker: SocialBeliefTracker):
        self.tracker = tracker
        self.arcs: List[EmotionArc] = []

    def build_arc_c1(
        self,
        agent: str,
        goal_desc: str,
        importance: str,
        failure_events: List[str],
        regulation_activity: str,
        nl_desc: Optional[str] = None,
    ) -> EmotionArc:
        """构建 C1 弧线：负面积累 → 调节 → 释放"""
        # Phase 1: 累积负面情绪
        accumulated_emotion = get_emotion("goal_blocked", importance, "by_circumstance")

        # Phase 2 + 3: 调节活动后的释放
        final_emotion = "relief"

        arc = EmotionArc(
            arc_template="C1",
            agent=agent,
            phases=[
                ArcPhase(
                    "negative_accumulation",
                    events=failure_events,
                    emotion_state=accumulated_emotion,
                ),
                ArcPhase(
                    "regulation",
                    events=[regulation_activity],
                    emotion_state="processing",
                ),
                ArcPhase(
                    "release",
                    events=["emotional_release"],
                    emotion_state=final_emotion,
                ),
            ],
            final_emotion=final_emotion,
            arc_description=(
                f"{agent} experienced multiple setbacks with '{goal_desc}', "
                f"accumulating {accumulated_emotion}. "
                f"After engaging in {regulation_activity}, they felt {final_emotion}."
            ),
        )
        self.arcs.append(arc)

        # 更新 tracker 中的情绪状态
        if agent in self.tracker.world_state.agents:
            self.tracker.world_state.agents[agent].emotions.append(final_emotion)

        return arc

    def build_arc_c2(
        self,
        agent: str,
        effort_desc: str,
        waiting_period: str,
        recognition_source: str,
        nl_desc: Optional[str] = None,
    ) -> EmotionArc:
        """构建 C2 弧线：期望建立 → 落空 → 迟来的认可"""
        phase1_emotion = "hopeful"
        phase2_emotion = "disappointment"
        final_emotion = "gratitude"  # 迟来的认可带来感激

        arc = EmotionArc(
            arc_template="C2",
            agent=agent,
            phases=[
                ArcPhase("expectation_building", events=[effort_desc], emotion_state=phase1_emotion),
                ArcPhase("expectation_unmet", events=[f"waited {waiting_period}"], emotion_state=phase2_emotion),
                ArcPhase("late_recognition", events=[f"{recognition_source} gave recognition"], emotion_state=final_emotion),
            ],
            final_emotion=final_emotion,
            arc_description=(
                f"{agent} put in effort ({effort_desc}), hoped for recognition, "
                f"experienced disappointment after {waiting_period}, "
                f"but finally received genuine recognition from {recognition_source}, "
                f"resulting in {final_emotion}."
            ),
        )
        self.arcs.append(arc)

        if agent in self.tracker.world_state.agents:
            self.tracker.world_state.agents[agent].emotions.append(final_emotion)

        return arc

    def build_arc_c3(
        self,
        agent: str,
        accumulated_stressors: List[str],
        final_trigger: str,
        unexpected_reaction: str,
        nl_desc: Optional[str] = None,
    ) -> EmotionArc:
        """构建 C3 弧线：压力超载 → 崩溃式释放"""
        phase1_emotion = "accumulated_exhaustion"
        final_emotion = "overwhelm_release"

        arc = EmotionArc(
            arc_template="C3",
            agent=agent,
            phases=[
                ArcPhase("stress_accumulation", events=accumulated_stressors, emotion_state=phase1_emotion),
                ArcPhase("final_trigger", events=[final_trigger], emotion_state="breaking_point"),
                ArcPhase("collapse_release", events=[unexpected_reaction], emotion_state=final_emotion),
            ],
            final_emotion=final_emotion,
            arc_description=(
                f"{agent} faced multiple stressors ({', '.join(accumulated_stressors)}). "
                f"When {final_trigger} (a minor thing) happened, {agent} responded with "
                f"{unexpected_reaction} — which seems unusual but reflects accumulated {phase1_emotion}."
            ),
        )
        self.arcs.append(arc)

        if agent in self.tracker.world_state.agents:
            self.tracker.world_state.agents[agent].emotions.append(final_emotion)

        return arc

    def build_mixture_of_emotions(
        self,
        agent: str,
        goal_a: str,
        goal_a_importance: str,
        goal_b: str,
        goal_b_importance: str,
        goal_a_outcome: str,
        goal_b_outcome: str,
    ) -> Dict:
        """
        并列双高优先级目标场景 → mixture_of_emotions
        """
        emotion_a = get_emotion_from_goal_event(goal_a_importance, goal_a_outcome)
        emotion_b = get_emotion_from_goal_event(goal_b_importance, goal_b_outcome)

        # 查询复合情绪
        compound_key = (
            f"goal_{'A' if goal_a_outcome == 'achieved' else 'A'}_{'achieved' if goal_a_outcome == 'achieved' else 'blocked'}",
            f"goal_{'B' if goal_b_outcome == 'blocked' else 'B'}_{'blocked' if goal_b_outcome == 'blocked' else 'achieved'}",
            "same_event",
        )
        compound = COMPOUND_EMOTION_RULES.get(compound_key, "bittersweet")

        return {
            "agent": agent,
            "goal_a": {"desc": goal_a, "outcome": goal_a_outcome, "emotion": emotion_a},
            "goal_b": {"desc": goal_b, "outcome": goal_b_outcome, "emotion": emotion_b},
            "mixture_emotion": compound,
            "GT": f"{emotion_a} + {emotion_b} → {compound}",
        }

    # ─────────────────────────────────────────────
    # Q30-Q32 问题类型
    # ─────────────────────────────────────────────

    def q_arc_final_emotion(self, arc_idx: int = -1) -> Optional[Dict]:
        """Q30: 弧线最终情绪"""
        if not self.arcs:
            return None
        arc = self.arcs[arc_idx]
        return {
            "question_type": "arc_final_emotion",
            "question": (
                f"After going through everything described, "
                f"what is {arc.agent}'s final emotional state?"
            ),
            "GT": arc.final_emotion,
            "metadata": {
                "agent": arc.agent,
                "arc_template": arc.arc_template,
                "arc_description": arc.arc_description,
            },
        }

    def q_mixture_identify(self, mixture: Dict) -> Dict:
        """Q31: 混合情绪识别"""
        agent = mixture.get("agent", "?")
        gt = mixture.get("mixture_emotion", "bittersweet")
        return {
            "question_type": "mixture_identify",
            "question": f"What emotions is {agent} experiencing simultaneously in this situation?",
            "GT": mixture.get("GT", gt),
            "metadata": {
                "agent": agent,
                "mixture_emotion": gt,
                "components": [
                    mixture.get("goal_a", {}).get("emotion"),
                    mixture.get("goal_b", {}).get("emotion"),
                ],
            },
        }

    def q_unexpected_explain(self, arc_idx: int = -1) -> Optional[Dict]:
        """Q32: 意外反应解释"""
        arc = None
        for a in reversed(self.arcs):
            if a.arc_template == "C3":
                arc = a
                break
        if arc is None:
            return None

        unexpected_reaction_phase = None
        for p in arc.phases:
            if p.phase_name == "collapse_release":
                unexpected_reaction_phase = p
                break

        reaction = (
            unexpected_reaction_phase.events[0]
            if unexpected_reaction_phase and unexpected_reaction_phase.events
            else "unexpected reaction"
        )

        return {
            "question_type": "unexpected_explain",
            "question": (
                f"{arc.agent}'s reaction ({reaction}) seems unusual for the immediate situation. "
                f"What is the real underlying reason?"
            ),
            "GT": (
                f"The reaction is not about the immediate trigger. "
                f"{arc.agent} had been accumulating stress ({', '.join(arc.phases[0].events if arc.phases else [])}). "
                f"The minor trigger was the 'last straw', causing a {arc.final_emotion}."
            ),
            "metadata": {
                "agent": arc.agent,
                "unexpected_reaction": reaction,
                "accumulated_stress": arc.phases[0].events if arc.phases else [],
            },
        }
