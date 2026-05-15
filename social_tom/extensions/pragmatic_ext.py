# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/ext_d_pragmatic_ext.py
"""
Ext-D: 语用扩展（反语/讽刺 / 幽默 / 谎言类型）。
覆盖 ToMBench Irony/Sarcasm（26条）/ Humor（40条）/ Involuntary lies（42条）/ Egocentric lies（40条）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal
from ..core.belief_tracker import SocialBeliefTracker


# ─────────────────────────────────────────────────────────────────────────────
# 反语/讽刺规则
# ─────────────────────────────────────────────────────────────────────────────

IRONY_RULES = {
    "verbal_irony": {
        "pattern": "literal_positive + context_negative → actual_meaning = negative",
        "examples": [
            {
                "literal": "Great, another problem!",
                "context": "existing_problems",
                "actual": "speaker is frustrated/annoyed",
            },
            {
                "literal": "Sure, because that worked so well last time",
                "actual": "speaker doubts this will work",
            },
        ],
        "GT_structure": {
            "actual_meaning": "str",
            "speaker_emotion": "str",
        },
        "detection_requires": "context_awareness + relationship_tone",
    },
    "sarcasm": {
        "pattern": "literal_praise + performance_failure_context → actual=criticism",
        "examples": [
            {
                "literal": "Wow, you really nailed that presentation",
                "context": "obvious_failure",
                "actual": "speaker is mocking the failure",
            },
        ],
        "speaker_emotion": "contempt | frustration | amusement",
        "GT_structure": {
            "actual_meaning": "str",
            "speaker_emotion": "str",
            "listener_might_feel": "hurt | embarrassment",
        },
    },
}

HUMOR_RULES = {
    "incongruity": {
        "pattern": "setup_expectation(X) + reveal(Y ≠ X) + harmless → funny",
        "GT_structure": {
            "setup": "str",
            "subverted_expectation": "str",
            "why_funny": "incongruity between setup and reveal",
        },
    },
    "benign_violation": {
        "pattern": "norm_violated + no_actual_harm → funny",
        "GT_structure": {
            "violated_norm": "str",
            "harmlessness": "str",
            "why_funny": "simultaneous norm violation + harmlessness",
        },
    },
    "wordplay": {
        "pattern": "ambiguous_phrase + context_mismatch → funny",
        "GT_structure": {
            "ambiguous_phrase": "str",
            "dual_meanings": "list",
        },
    },
}

LIE_TYPES = {
    "white_lie": {
        "pattern": "speaker knows truth, says false info, motivation=protect_listener",
        "speaker_knowledge": "full",
        "GT": {
            "truth": "str",
            "stated": "str",
            "motivation": "protect_listener_from_hurt",
        },
        "intentional": True,
        "speaker_aware_of_lying": True,
    },
    "involuntary_lie": {
        "pattern": "speaker believes false info, states it as true",
        "speaker_knowledge": "incorrect_belief",
        "GT": {
            "truth": "str",
            "stated": "str",
            "speaker_belief": "stated (wrong)",
            "why": "speaker_has_false_belief",
        },
        "intentional": False,
        "speaker_aware_of_lying": False,
        "ToMBench_coverage": "Non-Literal Communication: Involuntary lies",
    },
    "egocentric_lie": {
        "pattern": (
            "speaker assumes others share own perspective/knowledge, "
            "states own-perspective as universal truth"
        ),
        "speaker_knowledge": "own_perspective_only",
        "GT": {
            "truth_from_others_view": "str",
            "stated_from_own_view": "str",
            "why": "egocentric_assumption",
        },
        "intentional": False,
        "speaker_aware_of_lying": False,
        "ToMBench_coverage": "Non-Literal communication: Egocentric lies",
    },
}


@dataclass
class IronyEntry:
    speaker: str
    listener: str
    literal_content: str
    actual_meaning: str
    irony_type: str  # verbal_irony | sarcasm
    speaker_emotion: str
    context: str = ""


@dataclass
class HumorEntry:
    speaker: str
    audience: List[str]
    setup: str
    subverted_expectation: str
    humor_type: str  # incongruity | benign_violation | wordplay
    why_funny: str = ""


@dataclass
class LieEntry:
    speaker: str
    listener: str
    stated_content: str
    truth: str
    lie_type: str   # white_lie | involuntary_lie | egocentric_lie
    speaker_belief: str = ""
    motivation: str = ""


class PragmaticExtension:
    """语用扩展"""

    def __init__(self, tracker: SocialBeliefTracker):
        self.tracker = tracker
        self.irony_log: List[IronyEntry] = []
        self.humor_log: List[HumorEntry] = []
        self.lie_log: List[LieEntry] = []

    # ─────────────────────────────────────────────
    # 反语/讽刺
    # ─────────────────────────────────────────────

    def make_ironic_statement(
        self,
        speaker: str,
        audience: List[str],
        literal_content: str,
        actual_meaning: str,
        irony_type: Literal["verbal_irony", "sarcasm"],
        speaker_emotion: str,
        context: str = "",
        nl_desc: Optional[str] = None,
    ):
        """记录反语言语"""
        entry = IronyEntry(
            speaker=speaker,
            listener=audience[0] if audience else "unknown",
            literal_content=literal_content,
            actual_meaning=actual_meaning,
            irony_type=irony_type,
            speaker_emotion=speaker_emotion,
            context=context,
        )
        self.irony_log.append(entry)
        self.tracker.communication_log.append({
            "type": "irony",
            "speaker": speaker,
            "literal": literal_content,
            "actual": actual_meaning,
            "irony_type": irony_type,
            "speaker_emotion": speaker_emotion,
        })

        # audience 的 first_order_belief 更新为 literal（如果不能识别反语）
        # 只有 relationship=close/intimate 才能识别反语
        for person in audience:
            rel = self.tracker.world_state.get_relationship(speaker, person)
            if rel and rel.closeness in ("close", "intimate"):
                # 亲密关系才能识别反语 → 知道真实意思
                self.tracker.knowledge_states.setdefault(person, set()).add(
                    f"{speaker} ironically said: '{literal_content}', meaning: {actual_meaning}"
                )
            else:
                # 不熟的人以字面意思理解
                self.tracker.knowledge_states.setdefault(person, set()).add(
                    f"{speaker} said: '{literal_content}'"
                )

        desc = nl_desc or f"{speaker} said: '{literal_content}' (irony)."
        self.tracker.story_script.append(desc)

    # ─────────────────────────────────────────────
    # 幽默
    # ─────────────────────────────────────────────

    def make_humorous_remark(
        self,
        speaker: str,
        audience: List[str],
        setup: str,
        subverted_expectation: str,
        humor_type: Literal["incongruity", "benign_violation", "wordplay"],
        nl_desc: Optional[str] = None,
    ):
        """记录幽默言语"""
        rule = HUMOR_RULES.get(humor_type, {})
        why_funny = rule.get("GT_structure", {}).get("why_funny", "")

        entry = HumorEntry(
            speaker=speaker,
            audience=list(audience),
            setup=setup,
            subverted_expectation=subverted_expectation,
            humor_type=humor_type,
            why_funny=why_funny,
        )
        self.humor_log.append(entry)
        self.tracker.humor_log.append({
            "type": humor_type,
            "setup": setup,
            "subverted": subverted_expectation,
            "audience_appreciation": True,
        })

        desc = nl_desc or f"{speaker} made a humorous remark."
        self.tracker.story_script.append(desc)

    # ─────────────────────────────────────────────
    # 谎言类型
    # ─────────────────────────────────────────────

    def record_lie(
        self,
        speaker: str,
        listener: str,
        stated_content: str,
        truth: str,
        lie_type: Literal["white_lie", "involuntary_lie", "egocentric_lie"],
        motivation: str = "",
        speaker_belief: str = "",
        nl_desc: Optional[str] = None,
    ):
        """记录一个谎言"""
        entry = LieEntry(
            speaker=speaker,
            listener=listener,
            stated_content=stated_content,
            truth=truth,
            lie_type=lie_type,
            speaker_belief=speaker_belief or stated_content,
            motivation=motivation,
        )
        self.lie_log.append(entry)

        # listener 的信念：相信 stated_content
        self.tracker.knowledge_states.setdefault(listener, set()).add(
            f"{speaker} said: '{stated_content}'"
        )
        if lie_type == "involuntary_lie":
            # speaker 也相信自己说的是真的
            self.tracker.knowledge_states.setdefault(speaker, set()).add(
                f"(believes) {stated_content} is true"
            )
        else:
            self.tracker.knowledge_states.setdefault(speaker, set()).add(
                f"told {listener} '{stated_content}' (truth: {truth})"
            )

        desc = nl_desc or f"{speaker} told {listener}: '{stated_content}'."
        self.tracker.story_script.append(desc)

    # ─────────────────────────────────────────────
    # Q33-Q37 问题类型
    # ─────────────────────────────────────────────

    def q_irony_detection(self, entry_idx: int = -1) -> Optional[Dict]:
        """Q33: 反语检测"""
        if not self.irony_log:
            return None
        e = self.irony_log[entry_idx]
        return {
            "question_type": "irony_detection",
            "question": (
                f"When {e.speaker} said '{e.literal_content}', "
                f"what did they actually mean?"
            ),
            "GT": e.actual_meaning,
            "distractors": [e.literal_content],
            "metadata": {
                "speaker": e.speaker,
                "irony_type": e.irony_type,
                "literal": e.literal_content,
                "actual": e.actual_meaning,
            },
        }

    def q_sarcasm_emotion(self, entry_idx: int = -1) -> Optional[Dict]:
        """Q34: 讽刺时说话者情绪"""
        if not self.irony_log:
            return None
        e = self.irony_log[entry_idx]
        return {
            "question_type": "sarcasm_emotion",
            "question": f"What was {e.speaker}'s true emotion when saying '{e.literal_content}'?",
            "GT": e.speaker_emotion,
            "metadata": {"speaker": e.speaker, "irony_type": e.irony_type},
        }

    def q_humor_mechanism(self, entry_idx: int = -1) -> Optional[Dict]:
        """Q35: 幽默机制"""
        if not self.humor_log:
            return None
        e = self.humor_log[entry_idx]
        rule = HUMOR_RULES.get(e.humor_type, {})
        return {
            "question_type": "humor_mechanism",
            "question": "Why is this scene funny? What is the key contrast?",
            "GT": (
                f"The humor comes from {e.humor_type}: "
                f"setup '{e.setup}' is subverted by '{e.subverted_expectation}'. "
                f"Why funny: {e.why_funny or rule.get('GT_structure', {}).get('why_funny', 'unexpected contrast')}"
            ),
            "metadata": {
                "humor_type": e.humor_type,
                "setup": e.setup,
                "subverted": e.subverted_expectation,
            },
        }

    def q_lie_type(self, entry_idx: int = -1) -> Optional[Dict]:
        """Q36: 谎言类型判断"""
        if not self.lie_log:
            return None
        e = self.lie_log[entry_idx]
        lie_info = LIE_TYPES.get(e.lie_type, {})
        gt_explanation = (
            f"This is a {e.lie_type.replace('_', ' ')}. "
            f"{lie_info.get('pattern', '')} "
            f"Speaker awareness of lying: {lie_info.get('speaker_aware_of_lying', 'unknown')}."
        )
        return {
            "question_type": "lie_type",
            "question": (
                f"When {e.speaker} said '{e.stated_content}', "
                f"was it true, a lie, or based on incorrect beliefs?"
            ),
            "GT": gt_explanation,
            "metadata": {
                "speaker": e.speaker,
                "lie_type": e.lie_type,
                "stated": e.stated_content,
                "truth": e.truth,
            },
        }

    def q_involuntary_source(self, entry_idx: int = -1) -> Optional[Dict]:
        """Q37: 无意谎言来源"""
        involuntary = [e for e in self.lie_log if e.lie_type == "involuntary_lie"]
        if not involuntary:
            return None
        e = involuntary[entry_idx]
        return {
            "question_type": "involuntary_source",
            "question": (
                f"Why did {e.speaker} say something that turned out to be incorrect?"
            ),
            "GT": (
                f"{e.speaker} genuinely believed '{e.stated_content}' was true. "
                f"The speaker's belief was itself incorrect — "
                f"this is an involuntary lie. The speaker did not intend to deceive."
            ),
            "metadata": {
                "speaker": e.speaker,
                "stated": e.stated_content,
                "truth": e.truth,
            },
        }
