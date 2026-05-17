"""
SocialToM 上下文池生成器。
Phase 1: 生成人物名/场景/关系/目标/事件种子等上下文。
"""

import random
from typing import Dict, List, Optional, Tuple


PERSON_NAMES = [
    "Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
    "Iris", "Jack", "Kate", "Liam", "Mia", "Noah", "Olivia", "Kenji",
    "Sarah", "Tom", "Lily", "Ben", "Nina", "Owen", "Paula", "Quinn",
    "Rita", "Sofia", "Tara", "Uma", "Vera", "Will", "Xena", "Yuki", "Zane",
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
    "a group chat conversation",
    "a medical appointment",
    "a team planning session",
    "a public ceremony",
    "a quiet evening at home",
    "a crowded restaurant",
    "a neighborhood gathering",
    "a travel situation",
]

RELATIONSHIP_TYPES = [
    "colleague", "friend", "family", "acquaintance", "rival",
    "romantic", "mentor", "student", "neighbor", "teammate",
]

RELATIONSHIP_CLOSENESS = ["stranger", "acquaintance", "friend", "close", "intimate"]

POWER_DYNAMICS = ["equal", "a_over_b", "b_over_a"]

GOAL_TEMPLATES = {
    "achievement": [
        "get a promotion", "win the competition", "pass the exam",
        "complete the project", "receive recognition for hard work",
        "present well in front of the group", "finish the report before the deadline",
    ],
    "relationship": [
        "maintain a close friendship", "repair a damaged relationship",
        "gain someone's trust", "express care for a loved one",
        "avoid hurting someone's feelings", "keep the peace in the group",
    ],
    "social_face": [
        "avoid public embarrassment", "maintain reputation",
        "be seen as competent", "keep a secret",
        "avoid looking rude", "save face in front of others",
    ],
    "security": [
        "keep the job", "ensure financial stability",
        "protect personal information", "avoid conflict",
        "stay safe during the trip", "avoid being blamed",
    ],
    "wellbeing": [
        "rest and recover", "reduce stress", "feel supported",
        "stay calm", "protect personal boundaries",
    ],
}

EVENT_TEMPLATES = {
    "blocking": [
        "missed_deadline", "received_rejection", "lost_competition",
        "was_criticized_publicly", "accidentally_revealed_secret",
        "was_left_out", "was_ignored", "had_plans_canceled",
    ],
    "achieving": [
        "won_award", "received_praise", "completed_successfully",
        "received_promotion", "achieved_goal", "got_thanked",
        "was_publicly_recognized", "made_progress",
    ],
    "interpersonal": [
        "helped_colleague", "betrayed_trust", "gave_honest_feedback",
        "revealed_sensitive_info", "made_unconventional_choice",
        "shared_good_news", "asked_for_help", "refused_request",
    ],
    "threat": [
        "was_warned_about_risk", "lost_access", "received_bad_news",
        "heard_unexpected_criticism", "noticed_a_problem",
    ],
}

SCENARIO_TO_GOAL_TYPES: Dict[str, List[str]] = {
    "a workplace setting": ["achievement", "security"],
    "a family gathering": ["relationship", "social_face"],
    "a school environment": ["achievement", "social_face"],
    "a social event": ["relationship", "social_face"],
    "a community meeting": ["security", "relationship"],
    "a competitive context": ["achievement", "social_face"],
    "a close friendship": ["relationship", "wellbeing"],
    "a romantic relationship": ["relationship", "wellbeing"],
    "a mentor-student relationship": ["achievement", "relationship"],
    "a collaborative project": ["achievement", "relationship"],
    "a group chat conversation": ["relationship", "social_face"],
    "a medical appointment": ["security", "wellbeing"],
    "a team planning session": ["achievement", "relationship"],
    "a public ceremony": ["social_face", "achievement"],
    "a quiet evening at home": ["wellbeing", "relationship"],
    "a crowded restaurant": ["social_face", "wellbeing"],
    "a neighborhood gathering": ["relationship", "social_face"],
    "a travel situation": ["security", "wellbeing"],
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
        scene_theme = self._scene_theme_for_task(task_type, scenario)

        goal_type = self._choose_goal_type(task_type, scenario)
        event_group = self._choose_event_group(task_type)
        main_event = random.choice(EVENT_TEMPLATES[event_group])
        story_variant = self._choose_story_variant(task_type)

        goals = self._build_goals(people, goal_type, task_type)

        relationships = self._build_relationships(people, task_type)

        cultural_background = self._choose_cultural_background(task_type)
        topic_pool = self._topic_pool_for_task(task_type, scenario, goal_type)
        polarity = random.choice(["positive", "negative", "mixed"])
        stakes = random.choice(["low", "medium", "high"])
        tension = random.choice(["low", "medium", "high"])

        return {
            "people": people,
            "scenario": scenario,
            "scene_theme": scene_theme,
            "goals": goals,
            "relationships": relationships,
            "event_group": event_group,
            "main_event": main_event,
            "story_variant": story_variant,
            "topic_pool": topic_pool,
            "cultural_background": cultural_background,
            "polarity": polarity,
            "stakes": stakes,
            "tension": tension,
            "task_type": task_type,
        }

    def _choose_goal_type(self, task_type: str, scenario: str) -> str:
        if task_type == "faux_pas":
            return "social_face"
        if task_type == "hinting":
            return "relationship"
        if task_type == "scalar_implicature":
            return "achievement"
        if task_type == "strange_story":
            return "social_face"
        if task_type == "persuasion":
            return "achievement"
        if task_type == "social_consequence":
            return random.choice(["achievement", "relationship", "security"])
        if task_type == "emotion_attribution":
            return random.choice(SCENARIO_TO_GOAL_TYPES.get(scenario, list(GOAL_TEMPLATES.keys())))
        return random.choice(list(GOAL_TEMPLATES.keys()))

    def _scene_theme_for_task(self, task_type: str, scenario: str) -> str:
        themes = {
            "emotion_attribution": [
                "competitive pressure", "public recognition", "private disappointment",
                "unexpected support", "goal conflict",
            ],
            "faux_pas": [
                "private information disclosure", "social sensitivity", "awkward dinner talk",
                "oversharing", "wrong audience",
            ],
            "hinting": [
                "indirect request", "subtle complaint", "polite hint",
                "shared routine", "unspoken need",
            ],
            "social_consequence": [
                "help and reciprocity", "fairness and feedback", "gift exchange",
                "harm and repair", "information sharing",
            ],
            "scalar_implicature": [
                "careful wording", "strength of certainty", "quantity and inference",
                "evaluation by implication", "graded statements",
            ],
            "strange_story": [
                "odd behavior with hidden reason", "polite inconsistency", "socially unusual action",
                "face-saving behavior", "strategic kindness",
            ],
            "persuasion": [
                "social pressure", "flattery", "authority appeal",
                "limited opportunity", "guilt and obligation",
            ],
        }
        return random.choice(themes.get(task_type, [scenario]))

    def _choose_event_group(self, task_type: str) -> str:
        mapping = {
            "emotion_attribution": ["blocking", "achieving", "interpersonal", "threat"],
            "social_consequence": ["interpersonal", "achieving", "blocking", "threat"],
            "faux_pas": ["interpersonal", "blocking"],
            "hinting": ["interpersonal", "blocking"],
            "scalar_implicature": ["interpersonal"],
            "strange_story": ["interpersonal", "achieving"],
            "persuasion": ["interpersonal", "achieving"],
        }
        return random.choice(mapping.get(task_type, ["interpersonal"]))

    def _choose_story_variant(self, task_type: str) -> str:
        variants = {
            "emotion_attribution": [
                "goal_blocked_by_person",
                "goal_blocked_by_circumstance",
                "goal_achieved_publicly",
                "goal_threatened_then_relieved",
                "mixed_social_outcome",
            ],
            "faux_pas": [
                "sensitive_disclosure",
                "mistaken_assumption",
                "taboo_topic",
            ],
            "hinting": [
                "indirect_request",
                "complaint_as_request",
                "compliment_as_request",
            ],
            "social_consequence": [
                "helping_scene",
                "criticism_scene",
                "gift_scene",
                "harm_scene",
                "information_scene",
            ],
            "scalar_implicature": [
                "some_to_all",
                "sometimes_to_always",
                "good_to_excellent",
                "possible_to_certain",
            ],
            "strange_story": [
                "polite_lie",
                "unexpected_kindness",
                "odd_but_helpful_action",
            ],
            "persuasion": [
                "social_proof",
                "flattery",
                "authority",
                "scarcity",
                "guilt_trip",
            ],
        }
        return random.choice(variants.get(task_type, ["generic"]))

    def _choose_cultural_background(self, task_type: str) -> str:
        pools = {
            "emotion_attribution": ["western_individualist", "east_asian_collectivist", "nordic_egalitarian"],
            "faux_pas": ["east_asian_collectivist", "south_asian_hierarchical", "latin_relational"],
            "hinting": ["east_asian_collectivist", "latin_relational", "nordic_egalitarian"],
            "social_consequence": ["western_individualist", "east_asian_collectivist", "latin_relational"],
            "scalar_implicature": ["western_individualist", "nordic_egalitarian"],
            "strange_story": ["western_individualist", "latin_relational"],
            "persuasion": ["western_individualist", "south_asian_hierarchical", "latin_relational"],
        }
        choices = pools.get(task_type, ["culture-neutral", "western_individualist"])
        return random.choice(choices)

    def _topic_pool_for_task(self, task_type: str, scenario: str, goal_type: str) -> List[str]:
        base = {
            "emotion_attribution": ["deadline", "feedback", "recognition", "loss", "support"],
            "faux_pas": ["private health detail", "family issue", "salary", "relationship status", "secret"],
            "hinting": ["window", "ride home", "help with task", "favor", "company"],
            "social_consequence": ["project", "favor", "mistake", "help", "apology"],
            "scalar_implicature": ["progress", "completion", "certainty", "likelihood", "quality"],
            "strange_story": ["public praise", "odd behavior", "social norm", "hidden motive", "image"],
            "persuasion": ["group choice", "deadline", "plan", "policy", "support"],
        }
        pool = list(base.get(task_type, ["general social interaction"]))
        pool.extend([scenario, goal_type])
        return pool

    def _build_goals(self, people: List[str], goal_type: str, task_type: str) -> Dict[str, str]:
        goals = {}
        if not people:
            return goals

        first_goal = random.choice(GOAL_TEMPLATES[goal_type])
        goals[people[0]] = first_goal
        if len(people) > 1:
            secondary_goal_type = goal_type
            if task_type in ("emotion_attribution", "social_consequence") and goal_type != "achievement":
                secondary_goal_type = random.choice(["achievement", "relationship", "social_face"])
            goals[people[1]] = random.choice(GOAL_TEMPLATES[secondary_goal_type])
        if len(people) > 2:
            for person in people[2:]:
                goals[person] = random.choice(GOAL_TEMPLATES[random.choice(list(GOAL_TEMPLATES.keys()))])
        return goals

    def _build_relationships(self, people: List[str], task_type: str) -> Dict[Tuple[str, str], Dict]:
        relationships: Dict[Tuple[str, str], Dict] = {}
        if len(people) < 2:
            return relationships

        if task_type == "faux_pas":
            rel_type = random.choice(["friend", "family", "colleague", "romantic"])
            closeness = random.choice(["close", "intimate"])
        elif task_type == "hinting":
            rel_type = random.choice(["friend", "colleague", "family", "romantic"])
            closeness = random.choice(["friend", "close"])
        elif task_type == "social_consequence":
            rel_type = random.choice(["colleague", "friend", "family", "teammate"])
            closeness = random.choice(["acquaintance", "friend", "close"])
        else:
            rel_type = random.choice(RELATIONSHIP_TYPES)
            closeness = random.choice(RELATIONSHIP_CLOSENESS)

        power = random.choice(POWER_DYNAMICS)
        relationships[(people[0], people[1])] = {
            "type": rel_type,
            "closeness": closeness,
            "power_dynamic": power,
        }

        if len(people) > 2:
            for idx, person in enumerate(people[2:], start=2):
                other = people[random.randint(0, idx - 1)]
                relationships[(other, person)] = {
                    "type": random.choice(RELATIONSHIP_TYPES),
                    "closeness": random.choice(RELATIONSHIP_CLOSENESS),
                    "power_dynamic": random.choice(POWER_DYNAMICS),
                }
        return relationships
