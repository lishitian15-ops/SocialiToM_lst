"""
SocialToM 统一 pipeline 入口。
generate_story() → {story_text, questions, GT_answers, CoT, metadata}
"""

import random
from typing import Dict, List, Optional

from ..core.belief_tracker import SocialBeliefTracker
from ..core.question_generator import SocialQuestionGenerator
from .cot_generator import SocialCoTGenerator
from .distractor_generator import SocialDistractorGenerator
from .story_context import SocialContextGenerator
from .story_infiller import SocialStoryInfiller, verify_social_story
from .output_adapter import SocialToMOutputAdapter


def generate_story(
    task_type: str = "emotion_attribution",
    extensions: Optional[List[str]] = None,
    difficulty: str = "medium",
    context: Optional[Dict] = None,
    llm_client=None,
    seed: Optional[int] = None,
) -> Dict:
    """
    SocialToM 统一生成入口。

    Args:
        task_type: emotion_attribution / faux_pas / hinting / social_consequence /
                   scalar_implicature / strange_story / persuasion
        extensions: agent_profile / cue_style_nl / emotion_arc / pragmatic_ext
        difficulty: easy / medium / hard
        context: 自定义上下文
        llm_client: LLM 客户端
        seed: 随机种子

    Returns:
        {story_text, questions, GT_answers, CoT, metadata, extension_data}
    """
    extensions = extensions or []

    if seed is not None:
        random.seed(seed)

    # ─────────────────────────────────────────────
    # Phase 1：上下文生成
    # ─────────────────────────────────────────────
    ctx_gen = SocialContextGenerator(llm_client=llm_client)
    num_people = {"easy": 2, "medium": 3, "hard": 4}.get(difficulty, 2)
    if context is None:
        context = ctx_gen.generate(
            num_people=num_people,
            task_type=task_type,
            seed=seed,
        )

    people = context["people"]

    # ─────────────────────────────────────────────
    # Phase 2：故事结构采样（状态机）
    # ─────────────────────────────────────────────
    tracker = SocialBeliefTracker(people=people)
    _execute_social_story(tracker, task_type, context, difficulty)

    # 扩展模块
    ext_data = {}

    if "agent_profile" in extensions:
        from .ext_a_agent_profile import AgentProfileExtension, CulturalContext, AgentProfile
        profile_ext = AgentProfileExtension(tracker)
        if people:
            profile_ext.set_agent_profile(
                people[0],
                cultural_context=CulturalContext("east_asian_collectivist", {"face_consciousness": "high"}),
            )
        ext_data["agent_profile"] = profile_ext

    if "emotion_arc" in extensions:
        from .ext_c_emotion_arc import EmotionArcExtension
        arc_ext = EmotionArcExtension(tracker)
        _build_emotion_arc(arc_ext, task_type, people, context)
        ext_data["emotion_arc"] = arc_ext

    if "pragmatic_ext" in extensions:
        from .ext_d_pragmatic_ext import PragmaticExtension
        prag_ext = PragmaticExtension(tracker)
        _add_pragmatic_content(prag_ext, task_type, people)
        ext_data["pragmatic_ext"] = prag_ext

    # ─────────────────────────────────────────────
    # Phase 3：生成问题 + CoT
    # ─────────────────────────────────────────────
    qgen = SocialQuestionGenerator(tracker)
    cot_gen = SocialCoTGenerator(tracker)

    all_questions = qgen.generate_all()

    # 扩展问题
    if "agent_profile" in ext_data:
        profile_ext = ext_data["agent_profile"]
        if people:
            q = profile_ext.q_cultural_reason(people[0])
            if q:
                all_questions.append(q)

    if "cue_style_nl" in extensions:
        from .ext_b_cue_style_nl import CueStyleExtension
        cue_ext = CueStyleExtension(tracker)
        cue_ext.set_cue_channel("facial")
        for p in people:
            q = cue_ext.q_masked_vs_real(p)
            if q:
                all_questions.append(q)
        ext_data["cue_style_nl"] = cue_ext

    if "emotion_arc" in ext_data:
        arc_ext = ext_data["emotion_arc"]
        q = arc_ext.q_arc_final_emotion()
        if q:
            all_questions.append(q)

    if "pragmatic_ext" in ext_data:
        prag_ext = ext_data["pragmatic_ext"]
        q = prag_ext.q_irony_detection()
        if q:
            all_questions.append(q)
        q = prag_ext.q_lie_type()
        if q:
            all_questions.append(q)

    # 生成 CoT
    cot_map = {}
    for q in all_questions:
        cot_text = cot_gen.generate_cot(q)
        cot_map[q.get("question_type", "unknown")] = cot_text

    # ─────────────────────────────────────────────
    # Phase 3（续）：NL 实例化
    # ─────────────────────────────────────────────
    cue_mode = "cue_style_nl" in extensions
    infiller = SocialStoryInfiller(llm_client=llm_client, cue_mode=cue_mode)
    story_text = infiller.fill(tracker, context)

    # ─────────────────────────────────────────────
    # 整理输出
    # ─────────────────────────────────────────────
    gt_answers = {
        q.get("question_type", f"q_{i}"): q.get("GT")
        for i, q in enumerate(all_questions)
    }

    return {
        "story_text": story_text,
        "questions": all_questions,
        "GT_answers": gt_answers,
        "CoT": cot_map,
        "metadata": {
            "task_type": task_type,
            "extensions": extensions,
            "people": people,
            "difficulty": difficulty,
            "tracker_summary": tracker.summary(),
        },
        "extension_data": {k: "active" for k in ext_data},
    }


def _execute_social_story(
    tracker: SocialBeliefTracker,
    task_type: str,
    context: Dict,
    difficulty: str,
):
    """根据 task_type 执行对应的动作序列"""
    people = context.get("people", [])
    goals = context.get("goals", {})
    relationships = context.get("relationships", {})

    if not people:
        return

    a = people[0]
    b = people[1] if len(people) > 1 else people[0]

    # 建立关系
    for (p1, p2), rel_info in relationships.items():
        tracker.establish_relationship(
            p1, p2,
            rel_type=rel_info.get("type", "acquaintance"),
            closeness=rel_info.get("closeness", "acquaintance"),
        )

    # 声明目标
    for person, goal_desc in goals.items():
        tracker.declare_goal(person, goal_desc, importance="high")

    if task_type == "emotion_attribution":
        tracker.social_event(
            b, "missed_deadline", a,
            goals.get(a, "meet_expectations"),
            intentional=False,
            outcome="goal_blocked",
            causal_type="by_agent",
        )

    elif task_type == "faux_pas":
        tracker.reveal_sensitive_info(
            b, [a], "personal_medical_condition", who_is_sensitive=a
        )

    elif task_type == "hinting":
        tracker.communicate_indirectly(
            a, b,
            surface_content="It's quite cold in here today.",
            real_need="wants someone to close the window",
        )

    elif task_type == "social_consequence":
        tracker.social_event(
            a, "helped_colleague_with_project", b,
            goals.get(b, "complete_project"),
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
        )

    elif task_type == "strange_story":
        tracker.perform_unconventional_action(
            a,
            action="praised_competitor_publicly",
            hidden_motivation="build_positive_reputation",
            norm_violated="self_promotion_expected",
            motivation_type="social_grace",
        )

    elif task_type == "persuasion":
        tracker.attempt_persuasion(
            a, b,
            surface_argument="Everyone on the team is doing it",
            real_goal="get_compliance_with_own_plan",
            strategy_type="social_proof",
        )

    elif task_type == "scalar_implicature":
        tracker.make_claim(
            a, [b],
            claim="I finished some of the work",
            scalar_strength="some",
        )


def _build_emotion_arc(arc_ext, task_type: str, people: List[str], context: Dict):
    """构建情绪弧线（Ext-C）"""
    if not people:
        return
    goals = context.get("goals", {})
    a = people[0]
    goal = goals.get(a, "achieve_success")
    arc_ext.build_arc_c1(
        agent=a,
        goal_desc=goal,
        importance="high",
        failure_events=["project_rejected", "proposal_denied"],
        regulation_activity="went_for_a_long_walk",
    )


def _add_pragmatic_content(prag_ext, task_type: str, people: List[str]):
    """添加语用内容（Ext-D）"""
    if len(people) < 2:
        return
    a, b = people[0], people[1]
    prag_ext.make_ironic_statement(
        speaker=a, audience=[b],
        literal_content="Oh, that was a brilliant idea.",
        actual_meaning="That was actually a poor decision.",
        irony_type="sarcasm",
        speaker_emotion="frustration",
        context="after_failed_decision",
    )
