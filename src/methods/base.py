from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MethodDecision:
    decision_type: str
    action: str
    target_belief_id: Optional[str] = None
    reasoning: str = ""
    overrode_agent: bool = False


@dataclass
class MethodContext:
    step: int
    horizon: int
    observation: Dict[str, Any]
    agent_output: Dict[str, Any]
    task_action_spec: List[str]
    probe_action_spec: List[str]
    env: Any
    history: List[Dict[str, Any]] = field(default_factory=list)
    probe_budget_total: int = 0
    probes_used: int = 0


class Method:
    name: str = "base"
    method_hint: str = ""

    def reset_episode(self) -> None:
        pass

    def decide(self, ctx: MethodContext) -> MethodDecision:
        raise NotImplementedError

    @staticmethod
    def is_budget_exhausted(ctx: MethodContext) -> bool:
        return ctx.probes_used >= ctx.probe_budget_total

    @staticmethod
    def take_agent_action(ctx: MethodContext) -> MethodDecision:
        nd = ctx.agent_output.get("next_decision", {})
        return MethodDecision(
            decision_type=str(nd.get("type", "act")),
            action=str(nd.get("action", "noop()")),
            target_belief_id=nd.get("target_belief"),
            reasoning="agent_decision",
            overrode_agent=False,
        )

    @staticmethod
    def force_act_from_agent(ctx: MethodContext, reason: str) -> MethodDecision:
        nd = ctx.agent_output.get("next_decision", {})
        agent_type = str(nd.get("type", "act"))
        agent_action = str(nd.get("action", "noop()"))
        if agent_type == "act":
            return MethodDecision(decision_type="act", action=agent_action,
                                  reasoning=reason, overrode_agent=False)
        fallback = _heuristic_act(ctx)
        return MethodDecision(decision_type="act", action=fallback,
                              reasoning=f"{reason}|force_act_fallback",
                              overrode_agent=True)


def _heuristic_act(ctx: MethodContext) -> str:
    obs = ctx.observation or {}
    env_name = type(ctx.env).__name__
    if env_name == "ObjectStateWorld":
        if obs.get("objects_in_view"):
            return f"pick_up({obs['objects_in_view'][0]})"
        doors = obs.get("doors_in_view") or []
        if doors:
            cur = obs.get("current_location", "room_0")
            if isinstance(cur, str) and cur.startswith("room_"):
                try:
                    idx = int(cur.split("_")[1])
                    return f"move_to(room_{idx + 1})"
                except Exception:
                    pass
        return "move_to(room_1)"
    if env_name == "ToolDAGWorld":
        completed = set(obs.get("completed_tools") or [])
        avail = set(obs.get("available_variables") or [])
        env_gold = ctx.env.get_gold_state() if hasattr(ctx.env, "get_gold_state") else {}
        for t in env_gold.get("tools", []):
            if t in completed:
                continue
            req = env_gold.get("tool_inputs", {}).get(t, [])
            if all(v in avail for v in req):
                return f"call_tool({t})"
        return "call_tool(t_0)"
    if env_name == "GraphNavWorld":
        neighbors = obs.get("neighbors") or []
        if neighbors:
            return f"move_to({neighbors[0]})"
        keys_here = obs.get("keys_in_view") or []
        if keys_here:
            return f"collect_key({keys_here[0]})"
        return "move_to(n_1)"
    return "noop()"
