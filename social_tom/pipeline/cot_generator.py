# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/cot_generator.py
"""
SocialToM CoT 自动生成器。
"""

from typing import Dict, List
from ..core.belief_tracker import SocialBeliefTracker


class SocialCoTGenerator:
    """
    从 SocialBeliefTracker 状态自动生成 CoT 推理链。
    """

    def __init__(self, tracker: SocialBeliefTracker):
        self.tracker = tracker

    def generate_cot(self, question: Dict) -> str:
        qtype = question.get("question_type", "")
        meta = question.get("metadata", {})

        if qtype == "emotion_identify":
            return self._cot_emotion_identify(question, meta)
        elif qtype == "emotion_cause":
            return self._cot_emotion_cause(question, meta)
        elif qtype == "emotion_predict":
            return self._cot_emotion_predict(question, meta)
        elif qtype == "identify_need":
            return self._cot_hinting(question, meta)
        elif qtype == "faux_pas_detect":
            return self._cot_faux_pas(question, meta)
        elif qtype == "scalar_infer":
            return self._cot_scalar(question, meta)
        elif qtype == "strange_explain":
            return self._cot_strange_story(question, meta)
        elif qtype == "persuasion_identify_goal":
            return self._cot_persuasion(question, meta)
        elif qtype.startswith("social_consequence_"):
            return self._cot_social_consequence(question, meta)
        elif qtype == "emotion_display_vs_real":
            return self._cot_display_vs_real(question, meta)
        elif qtype == "second_order_emotion":
            return self._cot_second_order_emotion(question, meta)
        else:
            return f"Answer: {question.get('GT', 'Unknown')}"

    def _cot_emotion_identify(self, q: Dict, meta: Dict) -> str:
        agent = meta.get("agent", "?")
        gt = q.get("GT", "?")
        goals = self.tracker.get_agent_goals(agent)
        affected = [g for g in goals if g.status != "active"]

        steps = [
            f"Step 1: Identify the relevant events affecting {agent}.",
            f"Step 2: Identify {agent}'s goals:",
        ]
        for g in goals:
            steps.append(f"  - Goal: '{g.description}' (importance={g.importance}, status={g.status})")

        if affected:
            g = affected[-1]
            steps.append(
                f"Step 3: The event {g.status} {agent}'s goal '{g.description}' "
                f"(importance: {g.importance})."
            )
            if g.blocked_by:
                steps.append(
                    f"Step 4: This was caused by {g.blocked_by} "
                    f"({'intentionally' if g.intentional_block else 'unintentionally'})."
                )
            steps.append(f"Step 5: Apply emotion rule → {gt}")
        else:
            steps.append(f"Step 3: No significant goal disruption found → emotion: neutral or {gt}")

        steps.append(f"Conclusion: {agent} feels {gt}.")
        return "\n".join(steps)

    def _cot_emotion_cause(self, q: Dict, meta: Dict) -> str:
        agent = meta.get("agent", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Check {agent}'s declared goals and their current status.\n"
            f"Step 2: Identify which goal was affected and how.\n"
            f"Step 3: {gt}\n"
            f"Conclusion: That is why {agent} feels this way."
        )

    def _cot_emotion_predict(self, q: Dict, meta: Dict) -> str:
        agent = meta.get("agent", "?")
        event = meta.get("future_event", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Identify {agent}'s relevant active goals.\n"
            f"Step 2: Evaluate how '{event}' would affect those goals.\n"
            f"Step 3: Apply emotion rule → {gt}.\n"
            f"Conclusion: If {event} happens, {agent} would feel {gt}."
        )

    def _cot_hinting(self, q: Dict, meta: Dict) -> str:
        speaker = meta.get("speaker", "?")
        surface = meta.get("surface", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Identify what {speaker} literally said: '{surface}'.\n"
            f"Step 2: Check if the surface content is indirect or relates to an unstated need.\n"
            f"Step 3: Identify the real need behind the hint.\n"
            f"Step 4: Apply hinting rule → real need = {gt}.\n"
            f"Conclusion: {speaker} is hinting that they want: {gt}."
        )

    def _cot_faux_pas(self, q: Dict, meta: Dict) -> str:
        revealer = meta.get("revealer", "?")
        info = meta.get("info", "?")
        return (
            f"Step 1: Identify what {revealer} said: '{info}'.\n"
            f"Step 2: Check if the listener would find this information sensitive.\n"
            f"Step 3: Check if {revealer} knew that the listener was sensitive.\n"
            f"Step 4: If {revealer} did NOT know → faux pas (unintentional social error).\n"
            f"Conclusion: Yes, this is a faux pas. {revealer} unintentionally said something inappropriate."
        )

    def _cot_scalar(self, q: Dict, meta: Dict) -> str:
        speaker = meta.get("speaker", "?")
        scalar = meta.get("scalar_term", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Identify the scalar term used: '{scalar}'.\n"
            f"Step 2: Identify the stronger term in the same scale.\n"
            f"Step 3: Gricean maxim of quantity: if the speaker could have used the stronger "
            f"term but chose not to, they imply it is not applicable.\n"
            f"Step 4: Implication: {gt}.\n"
            f"Conclusion: By saying '{scalar}', {speaker} implies {gt}."
        )

    def _cot_strange_story(self, q: Dict, meta: Dict) -> str:
        agent = meta.get("agent", "?")
        action = meta.get("action", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Note that {agent}'s behavior ({action}) appears unusual.\n"
            f"Step 2: Consider potential hidden motivations for unusual behavior.\n"
            f"Step 3: Match the behavior to motivation categories.\n"
            f"Step 4: {gt}.\n"
            f"Conclusion: The behavior makes sense given the hidden motivation."
        )

    def _cot_persuasion(self, q: Dict, meta: Dict) -> str:
        speaker = meta.get("speaker", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Identify what {speaker} said on the surface.\n"
            f"Step 2: Separate the surface argument from the underlying goal.\n"
            f"Step 3: Determine what {speaker} would benefit from.\n"
            f"Step 4: Identify real goal: {gt}.\n"
            f"Conclusion: {speaker}'s real goal is: {gt}."
        )

    def _cot_social_consequence(self, q: Dict, meta: Dict) -> str:
        actor = meta.get("actor", "?")
        dim = meta.get("dimension", "?")
        event = meta.get("event_type", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Identify the event: {actor} {event}.\n"
            f"Step 2: Apply SOCIAL_CONSEQUENCE_RULES for dimension '{dim}'.\n"
            f"Step 3: Result: {gt}.\n"
            f"Conclusion: For dimension {dim}, the answer is: {gt}."
        )

    def _cot_display_vs_real(self, q: Dict, meta: Dict) -> str:
        agent = meta.get("agent", "?")
        display = meta.get("display", "?")
        authentic = meta.get("authentic", True)
        gt = q.get("GT", "?")
        if authentic:
            return (
                f"Step 1: Observe {agent}'s displayed emotion: {display}.\n"
                f"Step 2: Check if the expression matches internal state.\n"
                f"Step 3: The expression is authentic.\n"
                f"Conclusion: {gt}."
            )
        else:
            return (
                f"Step 1: Observe {agent}'s displayed emotion: {display}.\n"
                f"Step 2: Check whether the display is authentic.\n"
                f"Step 3: The display is NOT authentic — {agent} is concealing their true emotion.\n"
                f"Step 4: Trace the actual emotional state from goals/events.\n"
                f"Conclusion: {gt}."
            )

    def _cot_second_order_emotion(self, q: Dict, meta: Dict) -> str:
        a = meta.get("a", "?")
        b = meta.get("b", "?")
        gt = q.get("GT", "?")
        return (
            f"Step 1: Determine what {b} is actually feeling.\n"
            f"Step 2: Check what {a} knows about {b}'s situation.\n"
            f"Step 3: Based on {a}'s knowledge, what would {a} infer about {b}'s emotions?\n"
            f"Conclusion: {a} thinks {b} is feeling: {gt}."
        )
