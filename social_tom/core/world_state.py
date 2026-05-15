# /root/paddlejob/workspace/env_run/output/TomTest/tom/SocialToM/social_world_state.py
"""
SocialToM 所有核心数据类定义。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Literal, Any


@dataclass
class Goal:
    description: str
    importance: Literal["low", "medium", "high", "critical"]
    status: Literal["active", "achieved", "blocked", "abandoned"] = "active"
    blocked_by: Optional[str] = None           # 阻碍来源（agent名或circumstance）
    achieved_by: Optional[str] = None          # 达成者
    conflicts_with: List[str] = field(default_factory=list)  # 与哪些目标冲突
    priority_rank: int = 0                     # 优先级排名（数字越小优先级越高）
    stakeholder: str = "self"                  # "self" | "close_other" | "group"
    intentional_block: bool = False            # 是否被故意阻碍


@dataclass
class RelationshipState:
    type: str = "acquaintance"           # friend, colleague, family, romantic, stranger, rival
    closeness: Literal["stranger", "acquaintance", "friend", "close", "intimate"] = "acquaintance"
    power_dynamic: Literal["equal", "a_over_b", "b_over_a"] = "equal"
    trust_level: Literal["low", "medium", "high"] = "medium"


@dataclass
class CommunicationState:
    last_message: Optional[str] = None
    last_speaker: Optional[str] = None
    pending_response: bool = False


@dataclass
class AgentState:
    name: str
    goals: List[Goal] = field(default_factory=list)
    emotions: List[str] = field(default_factory=list)
    knowledge: Set[str] = field(default_factory=set)
    traits: List[str] = field(default_factory=list)
    social_role: str = "individual"
    # V2 扩展字段
    expectations: Dict[str, Any] = field(default_factory=dict)    # 期望（norm → strength）
    attribution_model: Dict[str, str] = field(default_factory=dict)  # 行为归因
    emotion_display: Optional[str] = None     # 对外展示的情绪（可能与真实不同）
    emotion_authentic: bool = True            # 展示是否真实
    communication_state: CommunicationState = field(default_factory=CommunicationState)

    def add_goal(self, goal: Goal):
        self.goals.append(goal)

    def get_active_goals(self) -> List[Goal]:
        return [g for g in self.goals if g.status == "active"]

    def get_critical_goals(self) -> List[Goal]:
        return [g for g in self.goals if g.importance in ("high", "critical")]


@dataclass
class SocialEvent:
    event_type: str
    actor: str
    target: Optional[str]
    affected_goal_desc: Optional[str]
    intentional: bool = True
    outcome: str = "neutral"   # "goal_achieved" | "goal_blocked" | "neutral"
    causal_type: str = "by_circumstance"   # "by_agent" | "by_circumstance"
    publicity: str = "private"   # "private" | "semi_public" | "public"
    timestamp: int = 0


@dataclass
class SocialWorldState:
    agents: Dict[str, AgentState] = field(default_factory=dict)
    relationships: Dict[str, RelationshipState] = field(default_factory=dict)
    social_norms: List[str] = field(default_factory=list)
    event_log: List[SocialEvent] = field(default_factory=list)

    def get_relationship(self, a: str, b: str) -> Optional[RelationshipState]:
        key1 = f"{a}_{b}"
        key2 = f"{b}_{a}"
        return self.relationships.get(key1) or self.relationships.get(key2)

    def add_relationship(self, a: str, b: str, rel: RelationshipState):
        key = f"{a}_{b}"
        self.relationships[key] = rel

    def copy(self) -> "SocialWorldState":
        """浅复制（用于信念追踪）"""
        import copy as copy_module
        return SocialWorldState(
            agents={k: copy_module.deepcopy(v) for k, v in self.agents.items()},
            relationships={k: copy_module.copy(v) for k, v in self.relationships.items()},
            social_norms=list(self.social_norms),
            event_log=list(self.event_log),
        )
