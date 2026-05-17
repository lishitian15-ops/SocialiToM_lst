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
from .story_judge import SocialStoryJudge
from .output_adapter import SocialToMOutputAdapter


def generate_story(
    task_type: str = "emotion_attribution",
    extensions: Optional[List[str]] = None,
    difficulty: str = "medium",
    context: Optional[Dict] = None,
    llm_client=None,
    seed: Optional[int] = None,
    judge: bool = True,
    judge_with_llm: bool = False,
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
        judge: 是否运行质量检测
        judge_with_llm: 是否调用 LLM judge 做语义质检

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
        from ..extensions.agent_profile import AgentProfileExtension, CulturalContext
        profile_ext = AgentProfileExtension(tracker)
        if people:
            profile_ext.set_agent_profile(
                people[0],
                cultural_context=CulturalContext("east_asian_collectivist", {"face_consciousness": "high"}),
            )
        ext_data["agent_profile"] = profile_ext

    if "emotion_arc" in extensions:
        from ..extensions.emotion_arc import EmotionArcExtension
        arc_ext = EmotionArcExtension(tracker)
        _build_emotion_arc(arc_ext, task_type, people, context)
        ext_data["emotion_arc"] = arc_ext

    if "pragmatic_ext" in extensions:
        from ..extensions.pragmatic_ext import PragmaticExtension
        prag_ext = PragmaticExtension(tracker)
        _add_pragmatic_content(prag_ext, task_type, people)
        ext_data["pragmatic_ext"] = prag_ext

    # ─────────────────────────────────────────────
    # Phase 3：生成问题 + CoT
    # ─────────────────────────────────────────────
    qgen = SocialQuestionGenerator(tracker)
    cot_gen = SocialCoTGenerator(tracker)

    all_questions = qgen.generate_for_task(task_type)

    # 扩展问题
    if "agent_profile" in ext_data:
        profile_ext = ext_data["agent_profile"]
        if people:
            q = profile_ext.q_cultural_reason(people[0])
            if q:
                all_questions.append(q)

    if "cue_style_nl" in extensions:
        from ..extensions.cue_style_nl import CueStyleExtension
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
    infiller = SocialStoryInfiller(
        llm_client=llm_client,
        mode="llm" if llm_client else "template",
        cue_mode=cue_mode,
    )
    story_text = infiller.fill(tracker, context)

    # ─────────────────────────────────────────────
    # 整理输出
    # ─────────────────────────────────────────────
    gt_answers = {
        q.get("question_type", f"q_{i}"): q.get("GT")
        for i, q in enumerate(all_questions)
    }

    result = {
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

    if judge:
        qc = SocialStoryJudge(
            llm_client=llm_client,
            use_llm=judge_with_llm,
        ).judge(result, tracker=tracker, context=context)
        result["quality"] = qc
        result["metadata"]["quality"] = {
            "accept": qc.get("accept", False),
            "difficulty": qc.get("difficulty"),
            "scores": qc.get("scores", {}),
            "critical_issues": qc.get("critical_issues", []),
            "minor_issues": qc.get("minor_issues", []),
        }

    return result


def _execute_social_story(
    tracker: SocialBeliefTracker,
    task_type: str,
    context: Dict,
    difficulty: str,
):
    """根据 task_type + story_variant 执行对应的动作序列"""
    people = context.get("people", [])
    goals = context.get("goals", {})
    relationships = context.get("relationships", {})
    variant = context.get("story_variant", "generic")
    scenario = context.get("scenario", "a social event")
    main_event = context.get("main_event", "social_event")
    topic_pool = context.get("topic_pool", [])
    polarity = context.get("polarity", "mixed")
    stakes = context.get("stakes", "medium")
    tension = context.get("tension", "medium")

    if not people:
        return

    a = people[0]
    b = people[1] if len(people) > 1 else people[0]
    c = people[2] if len(people) > 2 else (people[0] if people else None)

    # 建立关系
    for (p1, p2), rel_info in relationships.items():
        tracker.establish_relationship(
            p1, p2,
            rel_type=rel_info.get("type", "acquaintance"),
            closeness=rel_info.get("closeness", "acquaintance"),
            power=rel_info.get("power_dynamic", "equal"),
        )

    # 声明目标
    for person, goal_desc in goals.items():
        importance = "critical" if task_type == "emotion_attribution" and person == a and tension == "high" else "high"
        if task_type == "social_consequence" and stakes == "low":
            importance = "medium"
        tracker.declare_goal(person, goal_desc, importance=importance)

    if task_type == "emotion_attribution":
        _build_emotion_story(tracker, variant, a, b, c, goals, scenario, main_event, polarity, tension)

    elif task_type == "faux_pas":
        _build_faux_pas_story(tracker, variant, a, b, c, goals, topic_pool)

    elif task_type == "hinting":
        _build_hinting_story(tracker, variant, a, b, c, goals, topic_pool)

    elif task_type == "social_consequence":
        _build_social_consequence_story(tracker, variant, a, b, c, goals, topic_pool, polarity, stakes)

    elif task_type == "strange_story":
        _build_strange_story(tracker, variant, a, b, c, goals)

    elif task_type == "persuasion":
        _build_persuasion_story(tracker, variant, a, b, c, goals)

    elif task_type == "scalar_implicature":
        _build_scalar_story(tracker, variant, a, b, c, goals)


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


def _build_emotion_story(tracker, variant, a, b, c, goals, scenario, main_event, polarity, tension):
    target_goal = goals.get(a, "achieve_success")
    if variant == "goal_blocked_by_person":
        tracker.social_event(
            b, main_event, a, target_goal,
            intentional=True,
            outcome="goal_blocked",
            causal_type="by_agent",
            publicity="semi_public" if tension == "high" else "private",
        )
        tracker.observe_social_action(c, b, f"{main_event} affecting {a}")
    elif variant == "goal_blocked_by_circumstance":
        tracker.social_event(
            b, main_event, a, target_goal,
            intentional=False,
            outcome="goal_blocked",
            causal_type="by_circumstance",
            publicity="private",
        )
        tracker.time_passes("a while", a, target_goal, outcome="expectation_violated", observers=[b])
    elif variant == "goal_achieved_publicly":
        tracker.social_event(
            a, main_event, b, goals.get(b, target_goal),
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
            publicity="public",
            witnesses=[b, c] if c and c != a else [b],
        )
        tracker.observe_social_action(c, a, main_event)
    elif variant == "goal_threatened_then_relieved":
        tracker.social_event(
            b, "was_warned_about_risk", a, target_goal,
            intentional=False,
            outcome="goal_threatened",
            causal_type="by_circumstance",
        )
        tracker.time_passes("some time", a, target_goal, outcome="expectation_violated", observers=[b])
        tracker.social_event(
            c or b, "helped_colleague", a, target_goal,
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
            witnesses=[b] if b != a else None,
        )
    elif variant == "mixed_social_outcome":
        tracker.social_event(
            b, "helped_colleague", a, target_goal,
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
        )
        other_goal = goals.get(b, "complete_project")
        tracker.social_event(
            a, "accidentally_revealed_secret", b, other_goal,
            intentional=False,
            outcome="goal_blocked",
            causal_type="by_circumstance",
        )
    else:
        tracker.social_event(
            b, main_event, a, target_goal,
            intentional=(polarity != "negative"),
            outcome="goal_blocked" if "block" in variant or polarity == "negative" else "goal_achieved",
            causal_type="by_agent" if polarity == "negative" else "by_circumstance",
        )


def _build_faux_pas_story(tracker, variant, a, b, c, goals, topic_pool):
    sensitive_topic = topic_pool[0] if topic_pool else "private matter"
    if variant == "mistaken_assumption":
        tracker.declare_goal(a, goals.get(a, "avoid public embarrassment"), importance="high")
        tracker.declare_goal(b, goals.get(b, "tell the truth"), importance="high")
        tracker.reveal_sensitive_info(
            b, [a], sensitive_topic, who_is_sensitive=a,
            nl_desc=f"{b} mentioned {sensitive_topic} in front of {a}.",
        )
    elif variant == "taboo_topic":
        tracker.reveal_sensitive_info(
            b, [a], sensitive_topic, who_is_sensitive=a,
            nl_desc=f"{b} brought up {sensitive_topic} at an awkward moment.",
        )
        tracker.observe_social_action(c, b, f"mention {sensitive_topic}")
    else:
        tracker.reveal_sensitive_info(
            b, [a], sensitive_topic, who_is_sensitive=a,
            nl_desc=f"{b} accidentally mentioned {sensitive_topic} to {a}.",
        )


def _build_hinting_story(tracker, variant, a, b, c, goals, topic_pool):
    need = topic_pool[0] if topic_pool else "help"
    if variant == "complaint_as_request":
        tracker.communicate_indirectly(
            a, b,
            surface_content=f"I guess I'll have to handle this alone again.",
            real_need=f"wants {b} to help with {need}",
        )
    elif variant == "compliment_as_request":
        tracker.communicate_indirectly(
            a, b,
            surface_content=f"You're always so good at dealing with {need}.",
            real_need=f"wants {b} to help with {need}",
        )
    else:
        tracker.communicate_indirectly(
            a, b,
            surface_content="It's getting a little difficult to manage everything today.",
            real_need=f"wants someone to help with {need}",
        )
    tracker.observe_social_action(c, a, "hinting")


def _build_social_consequence_story(tracker, variant, a, b, c, goals, topic_pool, polarity, stakes):
    target_goal = goals.get(b, "complete_project")
    if variant == "helping_scene":
        tracker.social_event(
            a, "helped_colleague_with_project", b, target_goal,
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
        )
    elif variant == "criticism_scene":
        tracker.social_event(
            a, "gave_honest_feedback", b, target_goal,
            intentional=True,
            outcome="goal_blocked",
            causal_type="by_agent",
        )
    elif variant == "gift_scene":
        tracker.social_event(
            a, "shared_good_news", b, target_goal,
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
        )
    elif variant == "harm_scene":
        tracker.social_event(
            a, "betrayed_trust", b, target_goal,
            intentional=True,
            outcome="goal_blocked",
            causal_type="by_agent",
        )
    elif variant == "information_scene":
        tracker.social_event(
            a, "shared_good_news", b, target_goal,
            intentional=True,
            outcome="goal_achieved",
            causal_type="by_agent",
        )
        tracker.communicate_directly(a, b, f"I wanted you to know about {topic_pool[0] if topic_pool else 'this'}", truthful=True)
    else:
        tracker.social_event(
            a, "helped_colleague_with_project", b, target_goal,
            intentional=(polarity != "negative"),
            outcome="goal_achieved" if stakes != "high" else "goal_blocked",
            causal_type="by_agent" if polarity == "negative" else "by_circumstance",
        )


def _build_strange_story(tracker, variant, a, b, c, goals):
    if variant == "polite_lie":
        tracker.perform_unconventional_action(
            a,
            action="praised_competitor_publicly",
            hidden_motivation="build_positive_reputation",
            norm_violated="truthfulness",
            motivation_type="social_grace",
        )
    elif variant == "unexpected_kindness":
        tracker.perform_unconventional_action(
            a,
            action="helped_a_rival_prepare",
            hidden_motivation="maintain_relationship",
            norm_violated="competitive_behavior",
            motivation_type="altruism",
        )
    else:
        tracker.perform_unconventional_action(
            a,
            action="smiled_after_bad_news",
            hidden_motivation="avoid_worrying_others",
            norm_violated="expected_emotional_reaction",
            motivation_type="face_saving",
        )
        tracker.observe_social_action(c, a, "odd behavior")


def _build_persuasion_story(tracker, variant, a, b, c, goals):
    if variant == "flattery":
        tracker.attempt_persuasion(
            a, b,
            surface_argument="You're the only one who can do this well.",
            real_goal="get_compliance_with_own_plan",
            strategy_type="flattery",
        )
    elif variant == "authority":
        tracker.attempt_persuasion(
            a, b,
            surface_argument="The expert recommendation is to follow this approach.",
            real_goal="reduce_target_resistance",
            strategy_type="authority",
        )
    elif variant == "scarcity":
        tracker.attempt_persuasion(
            a, b,
            surface_argument="This opportunity won't last long.",
            real_goal="pressure_immediate_decision",
            strategy_type="scarcity",
        )
    elif variant == "guilt_trip":
        tracker.attempt_persuasion(
            a, b,
            surface_argument="After everything I did for you, I hoped you'd say yes.",
            real_goal="manipulate_through_guilt",
            strategy_type="guilt_trip",
        )
    else:
        tracker.attempt_persuasion(
            a, b,
            surface_argument="Everyone on the team is doing it.",
            real_goal="convince_target_to_conform",
            strategy_type="social_proof",
        )
    if c and c != b:
        tracker.observe_social_action(c, a, "persuasion attempt")


def _build_scalar_story(tracker, variant, a, b, c, goals):
    if variant == "sometimes_to_always":
        claim = "I sometimes finish the work early"
        scalar = "sometimes"
    elif variant == "good_to_excellent":
        claim = "The report is good"
        scalar = "good"
    elif variant == "possible_to_certain":
        claim = "It is possible we will go"
        scalar = "possible"
    else:
        claim = "I finished some of the work"
        scalar = "some"
    tracker.make_claim(a, [b], claim=claim, scalar_strength=scalar)
    if c and c != b:
        tracker.observe_social_action(c, a, f"claimed {claim}")
