# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/distractor_generator.py
"""
SocialToM 干扰项生成器。
"""

from typing import Dict, List, Optional
import random
from ..core.belief_tracker import SocialBeliefTracker


class SocialDistractorGenerator:

    def __init__(self, tracker: SocialBeliefTracker):
        self.tracker = tracker

    COMMON_EMOTIONS = [
        "happiness", "sadness", "anger", "fear", "anxiety",
        "disappointment", "relief", "surprise_negative", "guilt", "pride",
        "frustration", "satisfaction", "neutral", "despair", "elation",
        "embarrassment", "jealousy", "gratitude", "hope", "regret",
    ]

    def generate(self, question: Dict) -> List[str]:
        qtype = question.get("question_type", "")
        gt = question.get("GT")

        if "emotion" in qtype:
            return self._d_emotion(gt)
        elif qtype in ("faux_pas_detect", "first_order_belief_binary"):
            return ["No" if gt == "Yes" else "Yes"]
        elif qtype == "strange_motivation":
            return question.get("distractors", [])
        elif "social_consequence" in qtype:
            return []  # 开放题，不需要干扰项
        return []

    def _d_emotion(self, correct: str) -> List[str]:
        candidates = [e for e in self.COMMON_EMOTIONS if e != correct]
        random.shuffle(candidates)
        return candidates[:3]
