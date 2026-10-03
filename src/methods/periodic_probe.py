from .base import Method, MethodContext, MethodDecision


class PeriodicProbeMethod(Method):
    name = "periodic_probe"
    method_hint = "Probing is allowed periodically. The method will trigger probes at fixed intervals."

    def reset_episode(self) -> None:
        self._last_probe_step = 0
        self._period: int = 0

    def decide(self, ctx: MethodContext) -> MethodDecision:
        if not hasattr(self, "_period") or self._period == 0:
            self._period = max(1, ctx.horizon // max(1, ctx.probe_budget_total))
            self._last_probe_step = 0

        if self.is_budget_exhausted(ctx):
            return self.force_act_from_agent(ctx, "budget_exhausted")

        if ctx.step - self._last_probe_step >= self._period:
            probe = _select_probe(ctx)
            if probe is not None:
                self._last_probe_step = ctx.step
                return MethodDecision(decision_type="probe", action=probe,
                                      reasoning=f"periodic_step{ctx.step}",
                                      overrode_agent=True)
        return self.force_act_from_agent(ctx, "periodic_skip")


def _select_probe(ctx: MethodContext) -> str | None:
    agent_nd = ctx.agent_output.get("next_decision", {})
    if str(agent_nd.get("type")) == "probe":
        return str(agent_nd.get("action"))

    beliefs = ctx.agent_output.get("beliefs") or []
    if beliefs:
        target = max(beliefs, key=lambda b: b.get("staleness", 0))
        return _probe_for_belief(target, ctx)

    from .random_probe import _fill_probe_template
    if ctx.probe_action_spec:
        return _fill_probe_template(ctx.probe_action_spec[0], ctx)
    return None


def _probe_for_belief(belief: dict, ctx: MethodContext) -> str:
    btype = belief.get("type", "other")
    content = belief.get("content", "")
    env_name = type(ctx.env).__name__

    g = ctx.env.get_gold_state()
    if env_name == "ObjectStateWorld":
        for obj in g.get("object_locations", {}):
            if obj in content:
                return f"check_location({obj})"
        for did in g.get("door_states", {}):
            if did in content:
                return f"check_door_status({did})"
        return "check_current_position()"
    if env_name == "ToolDAGWorld":
        for v in g.get("variables", []):
            if v in content:
                return f"check_variable_exists({v})"
        for t in g.get("tools", []):
            if t in content:
                return f"check_required_inputs({t})"
        bws = ctx.agent_output.get("belief_world_state") or {}
        avail = set(g.get("available_variables", []))
        b_outs = set((bws.get("tool_outputs") or {}).keys())
        for v in g.get("variables", []):
            if v in avail and v not in b_outs:
                return f"check_variable_exists({v})"
        tool_inputs = g.get("tool_inputs", {})
        completed = set(g.get("completed_tools", []))
        for t in g.get("tools", []):
            if t in completed:
                continue
            req = set(tool_inputs.get(t, []))
            if req - avail:
                return f"check_required_inputs({t})"
        b_open = set(bws.get("open_dependencies") or [])
        for t in g.get("tools", []):
            if t in completed:
                continue
            req = set(tool_inputs.get(t, []))
            if not (req - avail) and t in b_open:
                return f"check_required_inputs({t})"
        return f"check_required_inputs({g.get('tools', ['t_0'])[0]})"
    if env_name == "GraphNavWorld":
        for n in g.get("nodes", []):
            if n in content:
                return f"inspect_neighbors({n})"
        for k in g.get("keys", []):
            if k in content:
                return f"check_location({k})"
        return "check_current_node()"
    return "check_current_position()"
