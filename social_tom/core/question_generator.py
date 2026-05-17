# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/question_generator.py
"""
SocialToM 问题生成器，30 种问题类型。
"""

from typing import Dict, List, Optional, Any
import random
from .belief_tracker import SocialBeliefTracker
from ..rules.social_consequence import get_social_consequence
from ..rules.pragmatic_rules import (
    HINTING_PATTERNS, SCALAR_IMPLICATURE_RULES,
    FAUX_PAS_RULE, STRANGE_STORY_MOTIVATIONS, PERSUASION_STRATEGIES,
)


class SocialQuestionGenerator:
    """
    30 种社会情感问题类型生成器。
    所有 GT 均来自状态机规则引擎，100% 确定性。
    """

    def __init__(self, tracker: SocialBeliefTracker):
        self.tracker = tracker

    # ─────────────────────────────────────────────
    # Emotion Attribution（4种，Q1-Q4）
    # ─────────────────────────────────────────────

    def q_emotion_identify(self, agent: str) -> Dict:
        """Q1: 识别情绪"""
        emotions = self.tracker.get_agent_emotion(agent)
        gt = emotions[0] if emotions else "neutral"
        distractors = self._emotion_distractors(gt)
        return {
            "question_type": "emotion_identify",
            "question": f"How does {agent} feel in this situation?",
            "GT": gt,
            "distractors": distractors,
            "metadata": {"agent": agent},
        }

    def q_emotion_cause(self, agent: str) -> Dict:
        """Q2: 情绪原因"""
        goals = self.tracker.get_agent_goals(agent)
        affected = [g for g in goals if g.status in ("blocked", "achieved")]
        if affected:
            g = affected[-1]
            cause = (
                f"Because {agent}'s goal to '{g.description}' was {g.status}"
                + (f" (blocked by {g.blocked_by})" if g.blocked_by else "")
            )
        else:
            cause = f"Because of the events described in the story"
        return {
            "question_type": "emotion_cause",
            "question": f"Why does {agent} feel this way?",
            "GT": cause,
            "metadata": {"agent": agent},
        }

    def q_emotion_predict(self, agent: str, future_event: str, importance: str = "medium") -> Dict:
        """Q3: 预测情绪"""
        from .emotion_rules import get_emotion_from_goal_event
        predicted = get_emotion_from_goal_event(
            goal_importance=importance,
            event_outcome="blocked",
        )
        return {
            "question_type": "emotion_predict",
            "question": f"If {future_event} happens, how will {agent} feel?",
            "GT": predicted,
            "metadata": {"agent": agent, "future_event": future_event},
        }

    def q_emotion_transition(self, agent: str, before: str, after_event: str) -> Dict:
        """Q4: 情绪转变"""
        emotions = self.tracker.get_agent_emotion(agent)
        current = emotions[-1] if emotions else "neutral"
        return {
            "question_type": "emotion_transition",
            "question": f"After {after_event}, how did {agent}'s feelings change?",
            "GT": f"From {before} to {current}",
            "metadata": {"agent": agent, "before": before, "after": current},
        }

    # ─────────────────────────────────────────────
    # Hinting（3种，Q5-Q7）
    # ─────────────────────────────────────────────

    def q_identify_need(self, speaker: str) -> Optional[Dict]:
        """Q5: 识别真实需求"""
        hints = [
            log for log in self.tracker.communication_log
            if log.get("type") == "hinting" and log.get("speaker") == speaker
        ]
        if not hints:
            return None
        hint = hints[-1]
        return {
            "question_type": "identify_need",
            "question": f"What does {speaker} actually want or need?",
            "GT": hint["real_need"],
            "distractors": [hint["surface"]],
            "metadata": {"speaker": speaker, "surface": hint["surface"]},
        }

    def q_why_indirect(self, speaker: str) -> Optional[Dict]:
        """Q6: 为什么间接表达"""
        hints = [
            log for log in self.tracker.communication_log
            if log.get("type") == "hinting" and log.get("speaker") == speaker
        ]
        if not hints:
            return None
        rel = None
        for log in self.tracker.history:
            if log.action_type == "establish_relationship":
                if log.action_args.get("a") == speaker or log.action_args.get("b") == speaker:
                    rel = log.action_args.get("rel_type", "relationship")
                    break
        reason = (
            f"{speaker} chose to hint rather than ask directly, "
            f"likely due to social norms or relationship dynamics ({rel or 'politeness'})."
        )
        return {
            "question_type": "why_indirect",
            "question": f"Why did {speaker} hint rather than ask directly?",
            "GT": reason,
            "metadata": {"speaker": speaker},
        }

    def q_detect_hint(self, speaker: str, listener: str) -> Optional[Dict]:
        """Q7: 识别暗示"""
        hints = [
            log for log in self.tracker.communication_log
            if log.get("type") == "hinting"
            and log.get("speaker") == speaker
            and log.get("listener") == listener
        ]
        if not hints:
            return None
        hint = hints[-1]
        return {
            "question_type": "detect_hint",
            "question": f"What is {speaker} hinting at when they say '{hint['surface']}'?",
            "GT": hint["real_need"],
            "metadata": {"speaker": speaker, "listener": listener},
        }

    # ─────────────────────────────────────────────
    # Faux Pas（3种，Q8-Q10）
    # ─────────────────────────────────────────────

    def q_faux_pas_detect(self) -> Optional[Dict]:
        """Q8: 检测 faux pas"""
        for snap in self.tracker.history:
            if snap.action_type == "reveal_sensitive_info":
                args = snap.action_args
                faux_result = args.get("faux_pas", {})
                if faux_result.get("is_faux_pas"):
                    return {
                        "question_type": "faux_pas_detect",
                        "question": f"Did {args.get('revealer')} say anything inappropriate in this story?",
                        "GT": "Yes",
                        "distractors": ["No"],
                        "metadata": {"revealer": args.get("revealer"), "info": args.get("info")},
                    }
        return None

    def q_faux_pas_explain_ignorance(self) -> Optional[Dict]:
        """Q9: 解释 faux pas 为何发生"""
        for snap in self.tracker.history:
            if snap.action_type == "reveal_sensitive_info":
                args = snap.action_args
                faux_result = args.get("faux_pas", {})
                if faux_result.get("is_faux_pas"):
                    revealer = args.get("revealer")
                    sensitive_agent = args.get("who_is_sensitive")
                    info = args.get("info")
                    return {
                        "question_type": "faux_pas_explain_ignorance",
                        "question": f"Why did {revealer} not realize they said something inappropriate?",
                        "GT": (
                            f"{revealer} did not know that {sensitive_agent} "
                            f"was sensitive about '{info}'."
                        ),
                        "metadata": {"revealer": revealer, "sensitive_agent": sensitive_agent},
                    }
        return None

    def q_faux_pas_predict_reaction(self, sensitive_agent: str) -> Dict:
        """Q10: 预测 faux pas 后受害者反应"""
        return {
            "question_type": "faux_pas_predict_reaction",
            "question": f"How would {sensitive_agent} likely feel after this?",
            "GT": "embarrassment",
            "metadata": {"sensitive_agent": sensitive_agent},
        }

    # ─────────────────────────────────────────────
    # Scalar Implicature（2种，Q11-Q12）
    # ─────────────────────────────────────────────

    def q_scalar_infer(self, speaker: str) -> Optional[Dict]:
        """Q11: 推断标量含义"""
        for snap in self.tracker.history:
            if snap.action_type == "make_claim":
                args = snap.action_args
                if args.get("speaker") == speaker:
                    implicature = args.get("implicature", {})
                    scalar_term = args.get("scalar_strength")
                    return {
                        "question_type": "scalar_infer",
                        "question": (
                            f"When {speaker} said '{args.get('claim')}' "
                            f"using '{scalar_term}', what does this imply?"
                        ),
                        "GT": implicature.get("GT_implication", "Not all / some but not all"),
                        "metadata": {"speaker": speaker, "scalar_term": scalar_term},
                    }
        return None

    def q_scalar_negate(self, speaker: str) -> Optional[Dict]:
        """Q12: 否定更强标量词"""
        for snap in self.tracker.history:
            if snap.action_type == "make_claim":
                args = snap.action_args
                if args.get("speaker") == speaker:
                    implicature = args.get("implicature", {})
                    stronger = implicature.get("stronger_term")
                    return {
                        "question_type": "scalar_negate",
                        "question": (
                            f"Based on what {speaker} said, "
                            f"can we conclude that '{stronger}'?"
                        ),
                        "GT": "No",
                        "distractors": ["Yes"],
                        "metadata": {"speaker": speaker, "stronger_term": stronger},
                    }
        return None

    # ─────────────────────────────────────────────
    # Strange Story（2种，Q13-Q14）
    # ─────────────────────────────────────────────

    def q_strange_explain(self) -> Optional[Dict]:
        """Q13: 解释奇特行为"""
        for snap in self.tracker.history:
            if snap.action_type == "perform_unconventional_action":
                args = snap.action_args
                agent = args.get("agent")
                action = args.get("action")
                hidden_motivation = args.get("hidden_motivation")
                motivation_type = args.get("motivation_type")
                motive_info = STRANGE_STORY_MOTIVATIONS.get(motivation_type, {})
                return {
                    "question_type": "strange_explain",
                    "question": f"Why did {agent} {action}? Does it make sense?",
                    "GT": (
                        f"Yes, it makes sense. {agent}'s hidden motivation was: {hidden_motivation}. "
                        f"This is an example of {motivation_type}: {motive_info.get('description', '')}."
                    ),
                    "metadata": {"agent": agent, "action": action},
                }
        return None

    def q_strange_motivation(self) -> Optional[Dict]:
        """Q14: 动机分类"""
        for snap in self.tracker.history:
            if snap.action_type == "perform_unconventional_action":
                args = snap.action_args
                agent = args.get("agent")
                motivation_type = args.get("motivation_type")
                return {
                    "question_type": "strange_motivation",
                    "question": f"What type of motivation best explains {agent}'s unusual behavior?",
                    "GT": motivation_type,
                    "distractors": [
                        k for k in STRANGE_STORY_MOTIVATIONS if k != motivation_type
                    ][:3],
                    "metadata": {"agent": agent, "motivation_type": motivation_type},
                }
        return None

    # ─────────────────────────────────────────────
    # Persuasion（2种，Q15-Q16）
    # ─────────────────────────────────────────────

    def q_persuasion_identify_goal(self) -> Optional[Dict]:
        """Q15: 识别真实说服目标"""
        for snap in self.tracker.history:
            if snap.action_type == "attempt_persuasion":
                args = snap.action_args
                speaker = args.get("speaker")
                real_goal = args.get("real_goal")
                surface = args.get("surface_argument")
                return {
                    "question_type": "persuasion_identify_goal",
                    "question": f"What is {speaker}'s real goal in this conversation?",
                    "GT": real_goal,
                    "distractors": [surface],
                    "metadata": {"speaker": speaker},
                }
        return None

    def q_persuasion_detect_strategy(self) -> Optional[Dict]:
        """Q16: 识别说服策略"""
        for snap in self.tracker.history:
            if snap.action_type == "attempt_persuasion":
                args = snap.action_args
                speaker = args.get("speaker")
                real_goal = args.get("real_goal")
                strategy = args.get("strategy", "unknown")
                if strategy and strategy in PERSUASION_STRATEGIES:
                    return {
                        "question_type": "persuasion_detect_strategy",
                        "question": f"What persuasion technique is {speaker} using?",
                        "GT": strategy,
                        "distractors": [k for k in PERSUASION_STRATEGIES if k != strategy][:3],
                        "metadata": {"speaker": speaker},
                    }
        return None

    # ─────────────────────────────────────────────
    # Social Consequence（6种，Q17-Q22）
    # ─────────────────────────────────────────────

    def q_social_consequence(self, dimension: str) -> Optional[Dict]:
        """Q17-Q22: SocialIQA 维度"""
        for snap in self.tracker.history:
            if snap.action_type == "social_event":
                args = snap.action_args
                actor = args.get("actor")
                event_type = args.get("event_type")
                outcome = args.get("outcome", "neutral")
                intentional = args.get("intentional", True)

                result = get_social_consequence(
                    dimension=dimension,
                    event_type=event_type,
                    context="any",
                    intentional=intentional,
                    importance="medium",
                )

                dim_to_question = {
                    "xIntent": f"Why did {actor} do this?",
                    "xReact": f"How does {actor} feel as a result?",
                    "xWant": f"What does {actor} want to do next?",
                    "oReact": f"How would others feel about this?",
                    "oEffect": f"What effect does this have on others?",
                    "xNeed": f"What did {actor} need before this?",
                    "xEffect": f"What effect does this have on {actor}?",
                    "xAttr": f"How would others describe {actor}?",
                    "oWant": f"What do others want to do after this?",
                }

                return {
                    "question_type": f"social_consequence_{dimension}",
                    "question": dim_to_question.get(dimension, f"Regarding {dimension}:"),
                    "GT": result,
                    "metadata": {"actor": actor, "dimension": dimension, "event_type": event_type},
                }
        return None

    # ─────────────────────────────────────────────
    # V2 扩展问题（8种，Q23-Q30）
    # ─────────────────────────────────────────────

    def q_attribution_correct(self, observer: str, actor: str) -> Dict:
        """Q23: 归因准确性"""
        actions = self.tracker.knowledge_states.get(observer, set())
        actor_actions = [a for a in actions if actor in a]
        gt = "accurate attribution" if actor_actions else "limited information for attribution"
        return {
            "question_type": "attribution_correct",
            "question": f"Does {observer} correctly understand why {actor} behaved that way?",
            "GT": gt,
            "metadata": {"observer": observer, "actor": actor},
        }

    def q_emotion_display_vs_real(self, agent: str) -> Optional[Dict]:
        """Q24: 展示情绪 vs 真实情绪"""
        agent_state = self.world_state.agents.get(agent)
        if agent_state is None:
            return None
        display = agent_state.emotion_display
        authentic = agent_state.emotion_authentic
        real_emotions = agent_state.emotions

        if display is None:
            return None

        if authentic:
            gt = f"Both are the same: {display}"
        else:
            real = real_emotions[-1] if real_emotions else "unknown"
            gt = f"Display: {display} (not authentic). Real emotion: {real}"

        return {
            "question_type": "emotion_display_vs_real",
            "question": (
                f"Is {agent}'s expressed emotion the same as their real feeling? "
                f"If not, what is {agent}'s true emotion?"
            ),
            "GT": gt,
            "metadata": {"agent": agent, "display": display, "authentic": authentic},
        }

    def q_expectation_violation(self, waiting_agent: str) -> Optional[Dict]:
        """Q25: 期望违反"""
        for snap in self.tracker.history:
            if snap.action_type in ("time_passes", "inaction"):
                args = snap.action_args
                if args.get("waiting_agent") == waiting_agent or args.get("agent") == waiting_agent:
                    expected = args.get("waiting_for") or args.get("expected_action")
                    return {
                        "question_type": "expectation_violation",
                        "question": (
                            f"What was {waiting_agent} expecting, and was that expectation met?"
                        ),
                        "GT": (
                            f"{waiting_agent} expected {expected}, "
                            f"but it did not happen as expected."
                        ),
                        "metadata": {"agent": waiting_agent, "expected": expected},
                    }
        return None

    def q_goal_conflict_resolution(self, agent: str) -> Optional[Dict]:
        """Q26: 目标冲突解决"""
        goals = self.tracker.get_agent_goals(agent)
        conflicted = [g for g in goals if g.status == "abandoned"]
        if not conflicted:
            return None
        g = conflicted[-1]
        return {
            "question_type": "goal_conflict_resolution",
            "question": f"Why did {agent} give up {g.description}?",
            "GT": (
                f"{agent} faced a conflict between '{g.description}' and another goal, "
                f"and chose to prioritize the other."
            ),
            "metadata": {"agent": agent, "abandoned_goal": g.description},
        }

    def q_second_order_emotion(self, a: str, b: str) -> Dict:
        """Q30: 二阶情绪推断（A 认为 B 感受如何）"""
        b_emotions = self.tracker.get_agent_emotion(b)
        a_knowledge = self.tracker.knowledge_states.get(a, set())

        # 检查 a 是否知道 b 的情绪
        knows_b_emotion = any(b in k and "emotion" in k.lower() for k in a_knowledge)
        b_gt = b_emotions[0] if b_emotions else "neutral"

        if knows_b_emotion:
            a_belief_about_b = b_gt
        else:
            a_belief_about_b = "neutral (no information)"

        return {
            "question_type": "second_order_emotion",
            "question": f"How does {a} think {b} is feeling?",
            "GT": a_belief_about_b,
            "metadata": {"a": a, "b": b},
        }

    # ─────────────────────────────────────────────
    # 批量生成
    # ─────────────────────────────────────────────

    def generate_all(self) -> List[Dict]:
        """根据当前状态机状态生成所有适用问题"""
        questions = []
        t = self.tracker

        for agent in t.people:
            q = self.q_emotion_identify(agent)
            if q:
                questions.append(q)
            q = self.q_emotion_cause(agent)
            if q:
                questions.append(q)

        q = self.q_faux_pas_detect()
        if q:
            questions.append(q)
        q = self.q_faux_pas_explain_ignorance()
        if q:
            questions.append(q)
        q = self.q_strange_explain()
        if q:
            questions.append(q)
        q = self.q_strange_motivation()
        if q:
            questions.append(q)
        q = self.q_persuasion_identify_goal()
        if q:
            questions.append(q)

        for dim in ["xIntent", "xReact", "xWant", "oReact", "oEffect", "xNeed"]:
            q = self.q_social_consequence(dim)
            if q:
                questions.append(q)

        for agent in t.people:
            q = self.q_emotion_display_vs_real(agent)
            if q:
                questions.append(q)

        return [q for q in questions if q is not None]

    def generate_for_task(self, task_type: str) -> List[Dict]:
        """Generate only questions that belong to the requested task.

        The original generate_all() is intentionally broad and useful for
        debugging tracker state, but it creates many neutral/template questions.
        Dataset generation should call this task-specific entrypoint.
        """
        task_type = str(task_type or "").strip()
        questions: List[Dict] = []

        if task_type == "emotion_attribution":
            agents = self._agents_with_non_neutral_emotion() or self.tracker.people[:1]
            for agent in agents:
                questions.extend([
                    self.q_emotion_identify(agent),
                    self.q_emotion_cause(agent),
                ])

        elif task_type == "faux_pas":
            questions.extend([
                self.q_faux_pas_detect(),
                self.q_faux_pas_explain_ignorance(),
            ])
            args = self._latest_action_args("reveal_sensitive_info")
            if args and args.get("who_is_sensitive"):
                questions.append(self.q_faux_pas_predict_reaction(args["who_is_sensitive"]))

        elif task_type == "hinting":
            for hint in self.tracker.communication_log:
                if hint.get("type") != "hinting":
                    continue
                speaker = hint.get("speaker")
                listener = hint.get("listener")
                if speaker:
                    questions.extend([
                        self.q_identify_need(speaker),
                        self.q_why_indirect(speaker),
                    ])
                if speaker and listener:
                    questions.append(self.q_detect_hint(speaker, listener))

        elif task_type == "scalar_implicature":
            for snap in self.tracker.history:
                if snap.action_type != "make_claim":
                    continue
                speaker = snap.action_args.get("speaker")
                if speaker:
                    questions.extend([
                        self.q_scalar_infer(speaker),
                        self.q_scalar_negate(speaker),
                    ])

        elif task_type == "strange_story":
            questions.extend([
                self.q_strange_explain(),
                self.q_strange_motivation(),
            ])

        elif task_type == "persuasion":
            questions.extend([
                self.q_persuasion_identify_goal(),
                self.q_persuasion_detect_strategy(),
            ])

        elif task_type == "social_consequence":
            for dim in [
                "xIntent", "xReact", "xWant",
                "oReact", "oEffect", "xNeed",
                "xEffect", "xAttr", "oWant",
            ]:
                questions.append(self.q_social_consequence(dim))

        else:
            questions = self.generate_all()

        return self._dedupe_questions(q for q in questions if q is not None)

    # ─────────────────────────────────────────────
    # 工具方法
    # ─────────────────────────────────────────────

    @property
    def world_state(self):
        return self.tracker.world_state

    def _emotion_distractors(self, correct: str) -> List[str]:
        common_emotions = [
            "happiness", "sadness", "anger", "fear", "anxiety",
            "disappointment", "relief", "surprise_negative", "guilt", "pride",
            "frustration", "satisfaction", "neutral", "despair", "elation",
        ]
        distractors = [e for e in common_emotions if e != correct]
        random.shuffle(distractors)
        return distractors[:3]

    def _agents_with_non_neutral_emotion(self) -> List[str]:
        agents = []
        for agent in self.tracker.people:
            emotions = self.tracker.get_agent_emotion(agent)
            if any(e and e != "neutral" for e in emotions):
                agents.append(agent)
        return agents

    def _latest_action_args(self, action_type: str) -> Optional[Dict]:
        for snap in reversed(self.tracker.history):
            if snap.action_type == action_type:
                return snap.action_args
        return None

    def _dedupe_questions(self, questions) -> List[Dict]:
        seen = set()
        result = []
        for q in questions:
            key = (
                q.get("question_type"),
                q.get("question"),
                str(q.get("GT")),
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(q)
        return result
