"""
SocialToM 故事 NL 实例化器。
支持 normal mode 和 cue mode（Ext-B）。
"""

from typing import Dict, List, Optional
from ..core.belief_tracker import SocialBeliefTracker


class SocialStoryInfiller:
    """
    将 SocialBeliefTracker 的结构化脚本转化为自然语言故事。
    """

    def __init__(self, llm_client=None, mode: str = "template", cue_mode: bool = False):
        self.llm_client = llm_client
        self.mode = mode if llm_client else "template"
        self.cue_mode = cue_mode

    def fill(self, tracker: SocialBeliefTracker, context: Dict = None) -> str:
        if self.mode == "llm" and self.llm_client:
            return self._fill_with_llm(tracker, context)
        return self._fill_template(tracker, context)

    def _fill_template(self, tracker: SocialBeliefTracker, context: Dict = None) -> str:
        if not tracker.story_script:
            return "No social events recorded."
        scenario = (context or {}).get("scenario", "")
        scene_theme = (context or {}).get("scene_theme", "")
        parts = []
        if scenario:
            parts.append(f"Setting: {scenario}.")
        if scene_theme:
            parts.append(f"Theme: {scene_theme}.")
        parts.extend(tracker.story_script)
        return " ".join(parts)

    def _fill_with_llm(self, tracker: SocialBeliefTracker, context: Dict = None) -> str:
        script_text = "\n".join(f"- {s}" for s in tracker.story_script)
        people = ", ".join(tracker.people)
        scenario = (context or {}).get("scenario", "a social setting")
        scene_theme = (context or {}).get("scene_theme", "")
        topic_pool = (context or {}).get("topic_pool", [])
        cultural_background = (context or {}).get("cultural_background", "")
        variant = (context or {}).get("story_variant", "")

        cue_instruction = ""
        if self.cue_mode:
            cue_instruction = (
                "\nIMPORTANT: Do NOT use any direct emotion words "
                "(happy, sad, angry, etc.). Instead, describe characters' "
                "facial expressions, vocal patterns, and body language."
            )

        prompt = (
            f"Rewrite these events as a natural narrative. "
            f"Characters: {people}. Setting: {scenario}. "
            f"Theme: {scene_theme}. Variant: {variant}. "
            f"Cultural background: {cultural_background}. "
            f"Key topics: {', '.join(topic_pool)}.\n\n"
            f"Events:\n{script_text}\n\n"
            f"Write in third person, past tense. Keep all facts accurate. "
            f"Use concrete details and avoid sounding like a template.{cue_instruction}"
        )

        try:
            return self.llm_client.generate(prompt)
        except Exception:
            return self._fill_template(tracker, context)


def verify_social_story(story_text: str, tracker: SocialBeliefTracker) -> Dict:
    """
    三层验证（简化版）。
    """
    results = {
        "structure_check": True,
        "surface_check": True,
        "fidelity_check": True,
        "issues": [],
    }

    for person in tracker.people:
        if person not in story_text:
            results["structure_check"] = False
            results["issues"].append(f"Person '{person}' not mentioned.")

    if len(story_text.strip()) < 20:
        results["surface_check"] = False
        results["issues"].append("Story is too short.")

    return results
