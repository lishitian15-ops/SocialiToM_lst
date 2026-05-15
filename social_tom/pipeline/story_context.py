"""
SocialToM 上下文池生成器。
Phase 1: 生成人物名/场景/关系等上下文。
"""

import random
from typing import Dict, List, Optional


PERSON_NAMES = [
    "Alice", "Bob", "Carol", "David", "Emma",
    "Frank", "Grace", "Henry", "Iris", "Jack",
    "Kate", "Liam", "Mia", "Noah", "Olivia",
    "Kenji", "Sarah", "Tom", "Lily", "Ben",
]

SOCIAL_SCENARIOS = [
    "a workplace setting",
    "a family gathering",
    "a school environment",
    "a social event",
    "a community meeting",
    "a competitive context",
    "a close friendship",
    "a romantic relationship",
    "a mentor-student relationship",
    "a collaborative project",
]

GOAL_TEMPLATES = {
    "achievement": [
        "get a promotion", "win the competition", "pass the exam",
        "complete the project", "receive recognition for hard work",
    ],
    "relationship": [
        "maintain a close friendship", "repair a damaged relationship",
        "gain someone's trust", "express care for a loved one",
    ],
    "social_face": [
        "avoid public embarrassment", "maintain reputation",
        "be seen as competent", "keep a secret",
    ],
    "security": [
        "keep the job", "ensure financial stability",
        "protect personal information", "avoid conflict",
    ],
}

EVENT_TEMPLATES = {
    "blocking": [
        "missed_deadline", "received_rejection", "lost_competition",
        "was_criticized_publicly", "accidentally_revealed_secret",
    ],
    "achieving": [
        "won_award", "received_praise", "completed_successfully",
        "received_promotion", "achieved_goal",
    ],
    "interpersonal": [
        "helped_colleague", "betrayed_trust", "gave_honest_feedback",
        "revealed_sensitive_info", "made_unconventional_choice",
    ],
}


class SocialContextGenerator:
    """
    为 SocialToM 故事生成上下文参数。
    """

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def generate(
        self,
        num_people: int = 2,
        task_type: str = "emotion_attribution",
        seed: Optional[int] = None,
    ) -> Dict:
        if seed is not None:
            random.seed(seed)

        people = random.sample(PERSON_NAMES, min(num_people, len(PERSON_NAMES)))
        scenario = random.choice(SOCIAL_SCENARIOS)

        # 根据 task_type 选择合适的目标类型
        if task_type in ("emotion_attribution", "social_consequence"):
            goal_type = random.choice(list(GOAL_TEMPLATES.keys()))
        elif task_type == "faux_pas":
            goal_type = "social_face"
        elif task_type == "hinting":
            goal_type = "relationship"
        else:
            goal_type = random.choice(list(GOAL_TEMPLATES.keys()))

        goals = {
            people[0]: random.choice(GOAL_TEMPLATES[goal_type]),
        }
        if len(people) > 1:
            goals[people[1]] = random.choice(GOAL_TEMPLATES[goal_type])

        # 关系类型
        rel_types = ["colleague", "friend", "family", "acquaintance", "rival"]
        relationships = {}
        if len(people) >= 2:
            relationships[(people[0], people[1])] = {
                "type": random.choice(rel_types),
                "closeness": random.choice(["acquaintance", "friend", "close"]),
            }

        return {
            "people": people,
            "scenario": scenario,
            "goals": goals,
            "relationships": relationships,
            "task_type": task_type,
        }
