# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/social_belief_tracker.py
"""
SocialToM 信念追踪器。
14 个原子动作，追踪知识不对称 → 社会 false belief。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Any, Tuple
import copy

from .world_state import (
    AgentState, Goal, RelationshipState, SocialEvent, SocialWorldState
)
from .emotion_rules import get_emotion_from_goal_event, get_emotion
from ..rules.social_consequence import get_social_consequence
from ..rules.pragmatic_rules import (
    detect_faux_pas, get_hint_real_meaning, get_scalar_implicature,
    classify_strange_story_motivation, analyze_persuasion,
    STRANGE_STORY_MOTIVATIONS,
)


@dataclass
class SocialSnapshot:
    timestamp: int
    action_type: str
    action_args: Dict[str, Any]
    world_state: SocialWorldState
    first_order_beliefs: Dict[str, SocialWorldState]
    aware_agents: Set[str]


class SocialBeliefTracker:
    """
    社会情感信念追踪器。
    追踪目标状态机 + 知识不对称 → 确定性情绪推导。
    """

    def __init__(self, people: Optional[List[str]] = None):
        self.people: List[str] = list(people or [])
        self._timestamp = 0

        # Ground truth world state
        self.world_state = SocialWorldState()

        # 一阶信念：X 认为社会世界如何
        self.first_order_beliefs: Dict[str, SocialWorldState] = {}

        # 二阶信念：X 认为 Y 认为社会世界如何
        self.second_order_beliefs: Dict[str, Dict[str, SocialWorldState]] = {}

        # 知识状态：X 知道哪些社会事实
        self.knowledge_states: Dict[str, Set[str]] = {}

        # 故事脚本
        self.story_script: List[str] = []
        self.story_script_tuple: List[Tuple] = []

        # 历史记录
        self.history: List[SocialSnapshot] = []

        # 扩展日志（Ext-B/D）
        self.communication_log: List[Dict] = []
        self.humor_log: List[Dict] = []

        # 初始化已声明的人
        for p in self.people:
            self._init_agent(p)

    # ─────────────────────────────────────────────
    # 初始化工具
    # ─────────────────────────────────────────────

    def _init_agent(self, name: str):
        """初始化一个 agent"""
        if name not in self.world_state.agents:
            self.world_state.agents[name] = AgentState(name=name)
        if name not in self.first_order_beliefs:
            self.first_order_beliefs[name] = self.world_state.copy()
        if name not in self.second_order_beliefs:
            self.second_order_beliefs[name] = {}
        if name not in self.knowledge_states:
            self.knowledge_states[name] = set()
        if name not in self.people:
            self.people.append(name)

    def _ensure_agent(self, name: str):
        if name not in self.world_state.agents:
            self._init_agent(name)

    # ─────────────────────────────────────────────
    # 内部工具
    # ─────────────────────────────────────────────

    def _compute_aware_agents(
        self,
        direct_participants: Set[str],
        observers: Optional[Set[str]] = None,
    ) -> Set[str]:
        """
        aware_agents = 直接参与者 + observe_social_action 的观察者
        """
        aware = set(direct_participants)
        if observers:
            aware |= observers
        return aware

    def _update_knowledge(self, agent: str, fact: str):
        self.knowledge_states.setdefault(agent, set()).add(fact)
        if agent in self.first_order_beliefs:
            self.first_order_beliefs[agent].agents.get(agent, AgentState(name=agent))
            # 在信念世界中也记录知识
            if agent in self.first_order_beliefs[agent].agents:
                self.first_order_beliefs[agent].agents[agent].knowledge.add(fact)

    def _update_second_order_beliefs(self, aware_agents: Set[str]):
        """aware_agents 更新对其他 aware_agents 的二阶信念"""
        for a in aware_agents:
            for b in aware_agents:
                if a != b:
                    self.second_order_beliefs.setdefault(a, {})[b] = (
                        self.first_order_beliefs[b].copy()
                    )

    def _save_snapshot(
        self, action_type: str, action_args: Dict, aware_agents: Set[str]
    ):
        snap = SocialSnapshot(
            timestamp=self._timestamp,
            action_type=action_type,
            action_args=dict(action_args),
            world_state=self.world_state.copy(),
            first_order_beliefs={p: ws.copy() for p, ws in self.first_order_beliefs.items()},
            aware_agents=set(aware_agents),
        )
        self.history.append(snap)
        self._timestamp += 1

    # ─────────────────────────────────────────────
    # 14 个原子动作（V1：动作1-10，V2：动作11-14）
    # ─────────────────────────────────────────────

    def establish_relationship(
        self,
        a: str,
        b: str,
        rel_type: str = "acquaintance",
        closeness: str = "acquaintance",
        power: str = "equal",
        trust: str = "medium",
        nl_desc: Optional[str] = None,
    ):
        """动作1：建立两人关系"""
        self._ensure_agent(a)
        self._ensure_agent(b)

        rel = RelationshipState(
            type=rel_type,
            closeness=closeness,
            power_dynamic=power,
            trust_level=trust,
        )
        self.world_state.add_relationship(a, b, rel)

        # 双方都知道关系存在
        fact = f"{a} and {b} have a {rel_type} relationship (closeness={closeness})"
        for person in [a, b]:
            self._update_knowledge(person, fact)

        aware = {a, b}
        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{a} and {b} are {rel_type}s with {closeness} closeness."
        self.story_script.append(desc)
        self.story_script_tuple.append(("establish_relationship", a, b, rel_type, closeness))
        self._save_snapshot("establish_relationship", {"a": a, "b": b, "rel_type": rel_type}, aware)

    def declare_goal(
        self,
        agent: str,
        goal_desc: str,
        importance: str = "medium",
        stakeholder: str = "self",
        nl_desc: Optional[str] = None,
        audience: Optional[List[str]] = None,
    ):
        """动作2：声明目标"""
        self._ensure_agent(agent)

        goal = Goal(
            description=goal_desc,
            importance=importance,
            stakeholder=stakeholder,
        )
        self.world_state.agents[agent].add_goal(goal)

        # 谁知道这个目标？
        knowers = {agent}
        if audience:
            knowers |= set(audience)

        for k in knowers:
            self._ensure_agent(k)
            fact = f"{agent}'s goal: {goal_desc} (importance={importance})"
            self._update_knowledge(k, fact)
            if k in self.first_order_beliefs:
                if agent in self.first_order_beliefs[k].agents:
                    self.first_order_beliefs[k].agents[agent].add_goal(copy.copy(goal))

        self._update_second_order_beliefs(knowers)

        desc = nl_desc or f"{agent} wants to {goal_desc} (importance: {importance})."
        self.story_script.append(desc)
        self.story_script_tuple.append(("declare_goal", agent, goal_desc, importance))
        self._save_snapshot(
            "declare_goal",
            {"agent": agent, "goal_desc": goal_desc, "importance": importance},
            knowers,
        )

    def social_event(
        self,
        actor: str,
        event_type: str,
        target: Optional[str],
        affected_goal_desc: Optional[str],
        intentional: bool = True,
        outcome: str = "goal_blocked",
        causal_type: str = "by_agent",
        publicity: str = "semi_public",
        nl_desc: Optional[str] = None,
        witnesses: Optional[List[str]] = None,
    ):
        """动作3：社会事件（影响目标状态）"""
        self._ensure_agent(actor)
        if target:
            self._ensure_agent(target)

        # 更新 GT 目标状态
        if target and affected_goal_desc:
            for g in self.world_state.agents.get(target, AgentState(name=target)).goals:
                if g.description == affected_goal_desc:
                    normalized_outcome = (outcome or "").lower()
                    if "blocked" in normalized_outcome:
                        g.status = "blocked"
                        g.blocked_by = actor
                        g.intentional_block = intentional
                    elif "achieved" in normalized_outcome:
                        g.status = "achieved"
                        g.blocked_by = None
                        g.intentional_block = False
                    else:
                        g.status = "active"
                        g.blocked_by = None
                        g.intentional_block = False

        # 记录事件
        event = SocialEvent(
            event_type=event_type,
            actor=actor,
            target=target,
            affected_goal_desc=affected_goal_desc,
            intentional=intentional,
            outcome=outcome,
            causal_type=causal_type,
            publicity=publicity,
            timestamp=self._timestamp,
        )
        self.world_state.event_log.append(event)

        # 计算情绪（如果有 target 和 affected goal）
        if target and affected_goal_desc:
            affected_goals = [
                g for g in self.world_state.agents.get(target, AgentState(name=target)).goals
                if g.description == affected_goal_desc
            ]
            if affected_goals:
                g = affected_goals[0]
                normalized_outcome = (outcome or "").lower()
                if "threat" in normalized_outcome:
                    event_outcome = "threatened"
                elif "blocked" in normalized_outcome:
                    event_outcome = "blocked"
                else:
                    event_outcome = "achieved"
                emotion = get_emotion_from_goal_event(
                    goal_importance=g.importance,
                    event_outcome=event_outcome,
                    causal_agent=actor if causal_type == "by_agent" else None,
                    intentional=intentional,
                )
                self.world_state.agents[target].emotions.append(emotion)

        # aware_agents 基于 publicity
        aware: Set[str] = {actor}
        if target:
            aware.add(target)
        if witnesses:
            aware |= set(witnesses)

        # 更新一阶信念
        fact = f"{actor} {event_type} (target={target}, outcome={outcome})"
        for a in aware:
            self._ensure_agent(a)
            self._update_knowledge(a, fact)

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{actor} {event_type}" + (f" affecting {target}" if target else "") + "."
        self.story_script.append(desc)
        self.story_script_tuple.append(("social_event", actor, event_type, target, outcome))
        self._save_snapshot(
            "social_event",
            {
                "actor": actor, "event_type": event_type, "target": target,
                "outcome": outcome, "intentional": intentional
            },
            aware,
        )

    def communicate_directly(
        self,
        speaker: str,
        listener: str,
        content: str,
        truthful: bool = True,
        nl_desc: Optional[str] = None,
    ):
        """动作4：直接沟通（真话 or 谎话）"""
        self._ensure_agent(speaker)
        self._ensure_agent(listener)

        fact_for_listener = f"{speaker} said: '{content}'"

        # listener 更新信念（相信所听到的）
        self._update_knowledge(listener, fact_for_listener)
        if truthful:
            # 真话：也记录为知识
            self._update_knowledge(listener, f"fact: {content}")
        else:
            # 谎话：listener 的信念被误导
            self._update_knowledge(listener, f"[misleading belief] {content}")

        self._update_knowledge(speaker, f"told {listener}: '{content}' (truthful={truthful})")

        aware = {speaker, listener}
        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{speaker} told {listener}: '{content}'."
        self.story_script.append(desc)
        self.story_script_tuple.append(("communicate_directly", speaker, listener, content, truthful))
        self._save_snapshot(
            "communicate_directly",
            {"speaker": speaker, "listener": listener, "content": content, "truthful": truthful},
            aware,
        )

    def communicate_indirectly(
        self,
        speaker: str,
        listener: str,
        surface_content: str,
        real_need: str,
        nl_desc: Optional[str] = None,
    ):
        """动作5：间接沟通（暗示/hinting）"""
        self._ensure_agent(speaker)
        self._ensure_agent(listener)

        hint = get_hint_real_meaning(surface_content, real_need)

        # listener 只知道 surface content
        self._update_knowledge(listener, f"{speaker} said: '{surface_content}'")

        # speaker 知道 real_need
        self._update_knowledge(speaker, f"real intent: {real_need}")

        aware = {speaker, listener}
        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{speaker} hinted to {listener} (surface: '{surface_content}', real need: '{real_need}')."
        self.story_script.append(desc)
        self.story_script_tuple.append(("communicate_indirectly", speaker, listener, surface_content, real_need))
        self._save_snapshot(
            "communicate_indirectly",
            {
                "speaker": speaker, "listener": listener,
                "surface_content": surface_content, "real_need": real_need,
            },
            aware,
        )

        # 记录到 communication_log（供 Ext-D 使用）
        self.communication_log.append({
            "type": "hinting",
            "speaker": speaker,
            "listener": listener,
            "surface": surface_content,
            "real_need": real_need,
            "hint_data": hint,
        })

    def reveal_sensitive_info(
        self,
        revealer: str,
        audience: List[str],
        info: str,
        who_is_sensitive: str,
        nl_desc: Optional[str] = None,
    ):
        """动作6：透露敏感信息（可能产生 faux pas）"""
        self._ensure_agent(revealer)
        for a in audience:
            self._ensure_agent(a)
        self._ensure_agent(who_is_sensitive)

        # 检测是否 faux pas
        revealer_knowledge = self.knowledge_states.get(revealer, set())
        faux_result = detect_faux_pas(
            speaker_knowledge=revealer_knowledge,
            info_revealed=info,
            listener_sensitivity=who_is_sensitive,
        )

        aware = {revealer} | set(audience)

        # 所有观众都知道了这个信息
        for a in audience:
            self._update_knowledge(a, f"{revealer} revealed: {info}")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{revealer} revealed '{info}' to {', '.join(audience)}."
        self.story_script.append(desc)
        self.story_script_tuple.append(("reveal_sensitive_info", revealer, info, who_is_sensitive))
        self._save_snapshot(
            "reveal_sensitive_info",
            {
                "revealer": revealer, "info": info,
                "who_is_sensitive": who_is_sensitive, "faux_pas": faux_result,
            },
            aware,
        )

    def make_claim(
        self,
        speaker: str,
        audience: List[str],
        claim: str,
        scalar_strength: str,
        nl_desc: Optional[str] = None,
    ):
        """动作7：发表含有标量词的声明（scalar implicature）"""
        self._ensure_agent(speaker)
        for a in audience:
            self._ensure_agent(a)

        implicature = get_scalar_implicature(scalar_strength)

        aware = {speaker} | set(audience)
        for a in audience:
            self._update_knowledge(a, f"{speaker} claimed: '{claim}' (using '{scalar_strength}')")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{speaker} claimed '{claim}' (using scalar term: {scalar_strength})."
        self.story_script.append(desc)
        self.story_script_tuple.append(("make_claim", speaker, claim, scalar_strength))
        self._save_snapshot(
            "make_claim",
            {"speaker": speaker, "claim": claim, "scalar_strength": scalar_strength,
             "implicature": implicature},
            aware,
        )

    def perform_unconventional_action(
        self,
        agent: str,
        action: str,
        hidden_motivation: str,
        norm_violated: str,
        motivation_type: Optional[str] = None,
        nl_desc: Optional[str] = None,
        witnesses: Optional[List[str]] = None,
    ):
        """动作8：违反社会规范的行为（strange story）"""
        self._ensure_agent(agent)
        if witnesses:
            for w in witnesses:
                self._ensure_agent(w)

        motive_type = motivation_type or classify_strange_story_motivation(
            action, norm_violated, hidden_motivation
        )

        aware = {agent} | (set(witnesses) if witnesses else set())

        fact = f"{agent} performed unconventional action: {action} (hidden motive: {hidden_motivation})"
        for a in aware:
            self._update_knowledge(a, fact)

        # 只有 agent 知道真正动机
        self._update_knowledge(agent, f"true_motivation: {hidden_motivation}")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{agent} did {action} (unusual behavior)."
        self.story_script.append(desc)
        self.story_script_tuple.append(("perform_unconventional_action", agent, action, hidden_motivation))
        self._save_snapshot(
            "perform_unconventional_action",
            {
                "agent": agent, "action": action,
                "hidden_motivation": hidden_motivation,
                "norm_violated": norm_violated,
                "motivation_type": motive_type,
            },
            aware,
        )

    def attempt_persuasion(
        self,
        speaker: str,
        target: str,
        surface_argument: str,
        real_goal: str,
        strategy_type: Optional[str] = None,
        nl_desc: Optional[str] = None,
    ):
        """动作9：说服尝试"""
        self._ensure_agent(speaker)
        self._ensure_agent(target)

        persuasion = analyze_persuasion(real_goal, surface_argument, strategy_type)

        aware = {speaker, target}

        # speaker 知道 real_goal，target 只知道 surface_argument
        self._update_knowledge(speaker, f"real persuasion goal: {real_goal}")
        self._update_knowledge(target, f"{speaker} argued: '{surface_argument}'")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{speaker} tried to persuade {target} by saying '{surface_argument}'."
        self.story_script.append(desc)
        self.story_script_tuple.append(("attempt_persuasion", speaker, target, surface_argument, real_goal))
        self._save_snapshot(
            "attempt_persuasion",
            {"speaker": speaker, "target": target,
             "surface_argument": surface_argument, "real_goal": real_goal,
             "strategy": persuasion.get("strategy", strategy_type)},
            aware,
        )

    def observe_social_action(
        self,
        observer: str,
        actor: str,
        action_observed: str,
        nl_desc: Optional[str] = None,
    ):
        """动作10：观察社会行为（第三者获取信息）"""
        self._ensure_agent(observer)
        self._ensure_agent(actor)

        fact = f"{observer} observed {actor} doing: {action_observed}"
        self._update_knowledge(observer, fact)
        self._update_knowledge(observer, f"{actor} performed: {action_observed}")

        aware = {observer, actor}
        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{observer} observed {actor} {action_observed}."
        self.story_script.append(desc)
        self.story_script_tuple.append(("observe_social_action", observer, actor, action_observed))
        self._save_snapshot(
            "observe_social_action",
            {"observer": observer, "actor": actor, "action_observed": action_observed},
            aware,
        )

    # ─────────────────── V2 动作（11-14）─────────────────────────────────────

    def inaction(
        self,
        agent: str,
        expected_action: str,
        reason: str,
        conflicting_goal: Optional[str] = None,
        nl_desc: Optional[str] = None,
        observers: Optional[List[str]] = None,
    ):
        """动作11：不行动（期望落空）"""
        self._ensure_agent(agent)
        if observers:
            for o in observers:
                self._ensure_agent(o)

        aware = {agent} | (set(observers) if observers else set())

        fact = f"{agent} did NOT do: {expected_action} (reason: {reason})"
        for a in aware:
            self._update_knowledge(a, fact)

        if conflicting_goal:
            self._update_knowledge(agent, f"conflicting goal prevented action: {conflicting_goal}")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{agent} did not {expected_action} (reason: {reason})."
        self.story_script.append(desc)
        self.story_script_tuple.append(("inaction", agent, expected_action, reason, conflicting_goal))
        self._save_snapshot(
            "inaction",
            {
                "agent": agent, "expected_action": expected_action,
                "reason": reason, "conflicting_goal": conflicting_goal,
            },
            aware,
        )

    def express_emotion(
        self,
        agent: str,
        expression: str,
        audience: List[str],
        authentic: bool = True,
        nl_desc: Optional[str] = None,
    ):
        """动作12：情绪表达（authentic=False 时为表演/隐藏）"""
        self._ensure_agent(agent)
        for a in audience:
            self._ensure_agent(a)

        # 更新 agent 的情绪展示状态
        self.world_state.agents[agent].emotion_display = expression
        self.world_state.agents[agent].emotion_authentic = authentic

        aware = {agent} | set(audience)

        # audience 知道 agent 展示了 expression
        for a in audience:
            self._update_knowledge(a, f"{agent} expressed: {expression}")

        # 只有 agent 自己知道是否是真实情绪
        if not authentic:
            self._update_knowledge(agent, f"true_emotion_hidden: {expression} is not authentic")
        else:
            self._update_knowledge(agent, f"expressed authentic emotion: {expression}")

        self._update_second_order_beliefs(aware)

        desc = nl_desc or (
            f"{agent} expressed {expression}."
            if authentic
            else f"{agent} appeared to be {expression} (not authentic)."
        )
        self.story_script.append(desc)
        self.story_script_tuple.append(("express_emotion", agent, expression, authentic))
        self._save_snapshot(
            "express_emotion",
            {"agent": agent, "expression": expression, "authentic": authentic},
            aware,
        )

    def set_expectation(
        self,
        relationship_pair: Tuple[str, str],
        norm_desc: str,
        strength: str = "medium",
        nl_desc: Optional[str] = None,
    ):
        """动作13：建立社会期望/规范"""
        a, b = relationship_pair
        self._ensure_agent(a)
        self._ensure_agent(b)

        rel = self.world_state.get_relationship(a, b)

        aware = {a, b}

        fact = f"Expectation between {a} and {b}: {norm_desc} (strength={strength})"
        for person in [a, b]:
            self._update_knowledge(person, fact)
            self.world_state.agents[person].expectations[norm_desc] = strength

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"There is an expectation between {a} and {b}: {norm_desc}."
        self.story_script.append(desc)
        self.story_script_tuple.append(("set_expectation", a, b, norm_desc, strength))
        self._save_snapshot(
            "set_expectation",
            {"a": a, "b": b, "norm_desc": norm_desc, "strength": strength},
            aware,
        )

    def time_passes(
        self,
        duration: str,
        waiting_agent: str,
        waiting_for: str,
        outcome: str = "expectation_violated",
        nl_desc: Optional[str] = None,
        observers: Optional[List[str]] = None,
    ):
        """动作14：时间流逝（期望等待场景）"""
        self._ensure_agent(waiting_agent)
        if observers:
            for o in observers:
                self._ensure_agent(o)

        aware = {waiting_agent} | (set(observers) if observers else set())

        fact = f"{waiting_agent} waited {duration} for {waiting_for}, but {outcome}"
        for a in aware:
            self._update_knowledge(a, fact)

        # 计算等待者的情绪
        if outcome == "expectation_violated":
            emotion = get_emotion("expectation_violated", "high")
            self.world_state.agents[waiting_agent].emotions.append(emotion)

        self._update_second_order_beliefs(aware)

        desc = nl_desc or f"{duration} passed while {waiting_agent} waited for {waiting_for}."
        self.story_script.append(desc)
        self.story_script_tuple.append(("time_passes", waiting_agent, duration, waiting_for, outcome))
        self._save_snapshot(
            "time_passes",
            {
                "waiting_agent": waiting_agent, "duration": duration,
                "waiting_for": waiting_for, "outcome": outcome,
            },
            aware,
        )

    # ─────────────────────────────────────────────
    # 查询方法
    # ─────────────────────────────────────────────

    def get_agent_emotion(self, agent: str) -> List[str]:
        """返回 agent 的当前情绪列表"""
        return list(self.world_state.agents.get(agent, AgentState(name=agent)).emotions)

    def get_agent_goals(self, agent: str) -> List[Goal]:
        return self.world_state.agents.get(agent, AgentState(name=agent)).goals

    def agent_knows(self, agent: str, fact: str) -> bool:
        return fact in self.knowledge_states.get(agent, set())

    def get_social_false_belief(self, observer: str, actor: str, aspect: str) -> bool:
        """检查 observer 是否对 actor 的某个方面有错误信念"""
        observer_belief = self.first_order_beliefs.get(observer, SocialWorldState())
        gt_state = self.world_state

        observer_agent_state = observer_belief.agents.get(actor)
        gt_agent_state = gt_state.agents.get(actor)

        if observer_agent_state is None or gt_agent_state is None:
            return False

        if aspect == "emotion":
            return set(observer_agent_state.emotions) != set(gt_agent_state.emotions)
        elif aspect == "goal_status":
            obs_goals = {g.description: g.status for g in observer_agent_state.goals}
            gt_goals = {g.description: g.status for g in gt_agent_state.goals}
            return obs_goals != gt_goals
        return False

    def get_story_text(self) -> str:
        return " ".join(self.story_script)

    def summary(self) -> Dict:
        result = {
            "agents": {},
            "knowledge_states": {p: list(ks) for p, ks in self.knowledge_states.items()},
        }
        for name, agent in self.world_state.agents.items():
            result["agents"][name] = {
                "emotions": agent.emotions,
                "goals": [
                    {"desc": g.description, "status": g.status, "importance": g.importance}
                    for g in agent.goals
                ],
            }
        return result
