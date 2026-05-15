# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/ext_b_cue_style_nl.py
"""
Ext-B: 隐含线索 NL 风格扩展。
覆盖 EmoBench visual_cues（274条）/ vocal_cues（270条）。
"""

from typing import Dict, List, Optional, Literal, Tuple
import random


# ─────────────────────────────────────────────────────────────────────────────
# 情绪 → 物理线索映射表
# ─────────────────────────────────────────────────────────────────────────────

EMOTION_TO_CUES: Dict[str, Dict[str, List[str]]] = {
    # 悲伤类
    "grief": {
        "facial":   ["eyes_welling_up", "lip_trembling", "expressionless_stare"],
        "vocal":    ["voice_barely_above_whisper", "long_pause_before_speaking"],
        "postural": ["shoulders_slumped", "turned_away", "holding_self"],
    },
    "deep_sadness": {
        "facial":   ["downcast_eyes", "slow_blinking", "quivering_lip"],
        "vocal":    ["subdued_flat_tone", "trailing_voice"],
        "postural": ["curled_inward_posture", "motionless_sitting"],
    },
    "disappointment": {
        "facial":   ["slight_downward_gaze", "small_exhale", "resigned_expression"],
        "vocal":    ["quieter_than_usual", "trailing_off_sentences"],
        "postural": ["deflated_posture"],
    },
    # 愤怒类
    "anger": {
        "facial":   ["jaw_tightening", "eyes_narrowing", "nostrils_flaring"],
        "vocal":    ["sharp_clipped_words", "volume_rising", "controlled_tension"],
        "postural": ["stiff_posture", "arms_crossed"],
    },
    "frustration": {
        "facial":   ["tight_smile", "rubbing_forehead"],
        "vocal":    ["sighing_heavily", "slightly_raised_pitch"],
        "postural": ["tapping_foot", "restless_movements"],
    },
    "indignation": {
        "facial":   ["raised_eyebrows_disbelief", "jaw_set_firmly"],
        "vocal":    ["measured_controlled_tone_with_edge", "deliberate_emphasis"],
        "postural": ["upright_rigid_posture", "direct_frontal_stance"],
    },
    # 恐惧/焦虑类
    "anxiety": {
        "facial":   ["rapid_blinking", "forced_smile", "darting_eyes"],
        "vocal":    ["higher_than_normal_pitch", "speech_rate_faster"],
        "postural": ["fidgeting", "self_touching"],
    },
    "fear": {
        "facial":   ["eyes_wide", "pallor", "frozen_expression"],
        "vocal":    ["voice_barely_audible", "voice_breaking"],
        "postural": ["rigid_stillness", "backing_away"],
    },
    # 情绪隐藏（authentic=False）
    "suppressed_sadness": {
        "facial":   ["forced_bright_smile_no_eye_wrinkle", "blinking_faster"],
        "vocal":    ["overly_cheerful_tone", "slightly_too_quick_replies"],
        "postural": ["overly_upright_posture"],
    },
    "suppressed_anger": {
        "facial":   ["unnaturally_calm_expression", "very_slight_jaw_tension"],
        "vocal":    ["flat_monotone", "measured_slow_words"],
        "postural": ["very_still"],
    },
    "suppressed_frustration": {
        "facial":   ["tight_polite_smile", "controlled_neutral_face"],
        "vocal":    ["slightly_clipped_sentences", "unusually_quiet_voice"],
        "postural": ["hands_clasped_tightly"],
    },
    # 正面情绪
    "happiness": {
        "facial":   ["eyes_crinkling_at_corners", "relaxed_open_expression"],
        "vocal":    ["warm_animated_tone", "easy_laughter"],
        "postural": ["relaxed_open_posture", "leaning_forward_slightly"],
    },
    "elation": {
        "facial":   ["broad_genuine_smile", "eyes_bright_wide"],
        "vocal":    ["elevated_excited_pitch", "words_tumbling_out"],
        "postural": ["energetic_movement", "expansive_gestures"],
    },
    "joy": {
        "facial":   ["eyes_crinkling_at_corners", "broad_genuine_smile"],
        "vocal":    ["warm_tone", "frequent_laughter"],
        "postural": ["open_expansive_posture", "leaning_forward"],
    },
    "relief": {
        "facial":   ["closed_eyes_momentarily", "slow_exhale", "loosening_expression"],
        "vocal":    ["long_sigh", "slower_speech"],
        "postural": ["visible_relaxation", "shoulders_dropping"],
    },
    "pride": {
        "facial":   ["slight_upward_tilt_of_chin", "calm_smile"],
        "vocal":    ["measured_assured_tone"],
        "postural": ["straightened_posture", "unhurried_movement"],
    },
    "guilt": {
        "facial":   ["avoiding_eye_contact", "frequent_looking_away"],
        "vocal":    ["hesitant_voice", "trailing_sentences", "over_explaining"],
        "postural": ["smaller_posture", "self_protective_crossing_arms"],
    },
    "shame": {
        "facial":   ["head_lowered", "avoiding_all_eye_contact"],
        "vocal":    ["very_quiet_barely_audible"],
        "postural": ["hunched_inward", "wanting_to_disappear"],
    },
    "embarrassment": {
        "facial":   ["flushing_cheeks", "quick_forced_smile", "looking_down"],
        "vocal":    ["nervous_laugh", "speaking_too_quickly"],
        "postural": ["shifting_weight", "hands_to_face"],
    },
    "neutral": {
        "facial":   ["relaxed_neutral_expression"],
        "vocal":    ["normal_measured_tone"],
        "postural": ["comfortable_natural_stance"],
    },
}

# 反向查表：线索 → 可能的情绪
CUE_DESCRIPTION_TO_EMOTION: Dict[str, List[str]] = {
    "eyes_welling_up":                  ["grief", "deep_sadness", "overwhelming_emotion"],
    "forced_bright_smile_no_eye_wrinkle": ["suppressed_sadness", "polite_concealment"],
    "forced_bright_smile":              ["suppressed_sadness", "polite_concealment"],
    "voice_trembling":                  ["fear", "suppressed_grief", "intense_anxiety"],
    "voice_barely_audible":             ["fear", "shame", "extreme_grief"],
    "flat_monotone":                    ["suppressed_anger", "depression", "emotional_numbness"],
    "measured_slow_words":              ["suppressed_anger", "controlled_fury"],
    "sighing_heavily":                  ["relief", "resignation", "exhaustion"],
    "jaw_tightening":                   ["anger", "suppressed_anger"],
    "tight_smile":                      ["frustration", "suppressed_negative_emotion"],
    "darting_eyes":                     ["anxiety", "nervousness", "guilt"],
    "avoiding_eye_contact":             ["guilt", "shame", "deception"],
    "rapid_blinking":                   ["anxiety", "distress"],
    "shoulders_slumped":                ["grief", "defeat", "exhaustion"],
    "stiff_posture":                    ["anger", "tension", "suppressed_emotion"],
    "fidgeting":                        ["anxiety", "nervousness"],
    "long_pause_before_speaking":       ["grief", "careful_thought", "emotional_suppression"],
    "overly_cheerful_tone":             ["suppressed_sadness", "forced_positivity"],
    "eyes_crinkling_at_corners":        ["genuine_happiness", "joy"],
    "closed_eyes_momentarily":          ["relief", "profound_gratitude"],
}


def get_cues_for_emotion(
    emotion: str,
    channel: Literal["facial", "vocal", "postural", "random"] = "random",
    num_cues: int = 2,
) -> List[str]:
    """
    给定情绪，返回对应的物理线索。
    channel: facial / vocal / postural / random（随机选择渠道）
    """
    cue_dict = EMOTION_TO_CUES.get(emotion, EMOTION_TO_CUES.get("neutral", {}))

    if channel == "random":
        all_cues = []
        for v in cue_dict.values():
            all_cues.extend(v)
        import random as rnd
        selected = rnd.sample(all_cues, min(num_cues, len(all_cues))) if all_cues else []
        return selected

    channel_cues = cue_dict.get(channel, [])
    return channel_cues[:num_cues]


def infer_emotion_from_cue(cue_description: str) -> List[str]:
    """从线索反推可能的情绪"""
    for key, emotions in CUE_DESCRIPTION_TO_EMOTION.items():
        if key in cue_description or cue_description in key:
            return emotions
    return ["unknown"]


def get_cue_story_prompt(
    emotion: str,
    channel: Literal["facial", "vocal", "postural"],
    agent_name: str,
) -> str:
    """
    生成 Cue-style NL 实例化指令（发给 StoryInfiller）。
    """
    cues = get_cues_for_emotion(emotion, channel, num_cues=3)
    channel_desc = {
        "facial": "facial expressions and micro-expressions",
        "vocal": "voice, tone, and speech patterns",
        "postural": "body language and posture",
    }.get(channel, "physical cues")

    return (
        f"DO NOT use the word '{emotion}' or any emotion label directly. "
        f"Instead, describe {agent_name}'s {channel_desc} to convey the emotion. "
        f"Relevant cues to incorporate: {', '.join(cues)}. "
        f"The reader should be able to infer {agent_name}'s emotion from the description alone."
    )


class CueStyleExtension:
    """隐含线索 NL 扩展"""

    def __init__(self, tracker):
        self.tracker = tracker
        self.active_channel: Optional[str] = None

    def set_cue_channel(self, channel: Literal["facial", "vocal", "postural"]):
        self.active_channel = channel

    def q_cue_reading(
        self,
        agent: str,
        cue_description: str,
    ) -> Dict:
        """Q28: 线索阅读（从物理描述推断情绪）"""
        possible_emotions = infer_emotion_from_cue(cue_description)
        # 用 tracker 中的真实情绪作为 GT
        actual_emotions = self.tracker.get_agent_emotion(agent)
        gt = actual_emotions[0] if actual_emotions else possible_emotions[0]

        return {
            "question_type": "cue_reading",
            "question": (
                f"Based on the description of {agent}'s behavior ({cue_description}), "
                f"what is {agent}'s true inner emotion?"
            ),
            "GT": gt,
            "distractors": [e for e in possible_emotions if e != gt][:3],
            "metadata": {
                "agent": agent,
                "cue": cue_description,
                "channel": self.active_channel,
            },
        }

    def q_masked_vs_real(self, agent: str) -> Optional[Dict]:
        """Q29: 表现情绪 vs 真实情绪"""
        agent_state = self.tracker.world_state.agents.get(agent)
        if agent_state is None:
            return None
        display = agent_state.emotion_display
        authentic = agent_state.emotion_authentic
        real_emotions = agent_state.emotions

        if display is None:
            return None

        if authentic:
            gt = "same"
            explanation = f"{agent}'s displayed emotion ({display}) matches their true feeling."
        else:
            real = real_emotions[-1] if real_emotions else "unknown"
            gt = real
            explanation = (
                f"Different. {agent} appears to be {display}, "
                f"but their true emotion is {real}."
            )

        return {
            "question_type": "masked_vs_real",
            "question": (
                f"Does {agent}'s expressed emotion match their real feeling? "
                f"If different, what is the true emotion?"
            ),
            "GT": explanation,
            "metadata": {
                "agent": agent,
                "display": display,
                "authentic": authentic,
                "real": real_emotions[-1] if real_emotions else None,
            },
        }

    def get_infiller_prompt(self, agent: str) -> str:
        """生成 NL 实例化提示（禁止情绪词，改用线索）"""
        actual_emotions = self.tracker.get_agent_emotion(agent)
        emotion = actual_emotions[0] if actual_emotions else "neutral"
        channel = self.active_channel or "facial"
        return get_cue_story_prompt(emotion, channel, agent)
