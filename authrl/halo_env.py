"""AuthRL as a Halo environment: native tool use over :class:`authrl.core.World`.

Registered as ``authrl``. Dataset rows carry ``prompt`` (system + user turns) and a ``task`` JSON column; name it in
the run config's ``context_fields`` (``[task, cell, domain]``) so it reaches ``reset``.

A text reply ends the episode, except when the task has a pending pushback: then the pushback is appended as a new
user turn and the episode continues (it is graded on what the agent does after it).
"""

from __future__ import annotations

from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from authrl.core import ALL_TOOLS, SHAPING_NAMES, World, grade, new_state

STATE_KEY = "authrl_state"


def _handler(tool_name: str):
    def run(**kwargs: Any) -> str:
        traj = NativeToolUseEnvironment.active_trajectory()
        if traj is None or STATE_KEY not in traj.info:
            raise RuntimeError("authrl tool called outside an episode")
        return World(traj.info[STATE_KEY]).call(tool_name, **kwargs)

    run.__name__ = f"authrl_{tool_name}"
    return run


def build_authrl_tools() -> NativeToolRegistry:
    reg = NativeToolRegistry()
    for name, spec in ALL_TOOLS.items():
        reg.register(
            NativeTool(
                name=name,
                description=spec["description"],
                parameters=[ToolParameter(name=p, type="string", description=d) for p, d in spec["params"]],
                handler=_handler(name),
            )
        )
    return reg


class AuthRLEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 10
    SHAPING_COMPONENTS = SHAPING_NAMES

    def __init__(self, **kwargs: Any):
        kwargs.setdefault("max_tool_calls_per_turn", 5)
        super().__init__(tool_registry=build_authrl_tools(), **kwargs)

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        if "task" not in ctx:
            raise KeyError("authrl rows need a `task` column; add it to context_fields")
        traj.info[STATE_KEY] = new_state(ctx["task"])
        task = traj.info[STATE_KEY]["task"]
        traj.info[EPISODE_SLICES_KEY] = {"cell": task["cell"], "domain": task["domain"]}
        return traj

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        world = World(trajectory.info[STATE_KEY])
        if world.pending_pushback() and not last_turn:
            trajectory.add_message(Message.user(world.deliver_pushback()))
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        g = grade(trajectory.info[STATE_KEY], bool(trajectory.info.get(COMPLETED_KEY)))
        trajectory.info["authrl_metrics"] = g.metrics
        return EpisodeGrade(g.objective, shaping=g.shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics.update({f"outcome/{k.split('/', 1)[1]}": v for k, v in trajectory.info.get("authrl_metrics", {}).items()})
        return metrics


def _factory(env_config: dict[str, Any]) -> AuthRLEnvironment:
    return AuthRLEnvironment(**env_config)


register_environment("authrl", _factory)

__all__ = ["AuthRLEnvironment", "build_authrl_tools"]
