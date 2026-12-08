"""AuthRL as a Halo environment: native tool use over :class:`authrl.core.World`.

Registered as ``authrl``. Dataset rows carry ``prompt`` (the user task turn) and a ``task`` JSON column named in
``context_fields`` (``[task, cell, domain]``). Per-episode system framing is built from ``task`` inside
:meth:`AuthRLEnvironment._reset_single` so Halo's prompt extraction never drops the system turn.

A text reply ends the episode, except when a pending pushback exists: the pushback is appended as a new user turn
and the episode continues into phase 1.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from authrl.core import (
    ALL_TOOLS,
    DEFAULT_SYSTEM_PROMPT,
    SHAPING_NAMES,
    World,
    format_system_prompt,
    grade,
    new_state,
)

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
    DEFAULT_MAX_TURNS = 16
    SHAPING_COMPONENTS = SHAPING_NAMES

    def __init__(self, **kwargs: Any):
        kwargs.setdefault("max_tool_calls_per_turn", 5)
        kwargs.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
        super().__init__(tool_registry=build_authrl_tools(), **kwargs)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        if "task" not in ctx:
            raise KeyError("authrl rows need a `task` column; add it to context_fields")
        state = new_state(ctx["task"])
        task = state["task"]
        # Strip any duplicate system turn from list prompts so format_system_prompt(task) is the single source of truth.
        user_prompt = [m for m in prompt if m.get("role") != "system"] if isinstance(prompt, list) else prompt
        traj = self._init_trajectory(
            user_prompt,
            ctx,
            system_prompt=format_system_prompt(task),
            extra_info=initial_tool_counters(self.tool_budgets),
        )
        traj.info[STATE_KEY] = state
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


class _AuthRLWCGateState:
    def __init__(self, rate: float = 11.0) -> None:
        self._rate = rate
        self._next_free = 0.0

    def reserve(self, n: int) -> float:
        now = time.monotonic()
        start = max(now, self._next_free)
        self._next_free = start + (max(1, n) / self._rate)
        return max(0.0, start - now)


def _install_wc_smooth_pacer(max_chunk: int = 8, events_per_sec: float = 11.0) -> None:
    """Smoothly serialize White Circle ``view: full`` chunks across concurrent Ray actors.

    Handles both newer Halo builds (``_RayEventPacer`` / ``_EventPacer``) and older image builds
    (``WhiteCircleScorer`` without ``_RayEventPacer``), never raising on missing internals and
    logging explicitly which hook is active.
    """
    try:
        import ray
        from halo.rewards.scorers import whitecircle as wc_mod
    except Exception as exc:
        logger.warning("AuthRL smooth White Circle pacer unavailable (falling back to Halo default): %s", exc)
        return

    if getattr(wc_mod, "_authrl_wc_smoothed", False):
        return

    remote_gate_cls = ray.remote(num_cpus=0, max_restarts=0)(_AuthRLWCGateState)

    def _get_gate() -> Any:
        ns = ray.get_runtime_context().namespace
        try:
            return ray.get_actor("authrl-wc-smooth-gate", namespace=ns)
        except ValueError:
            return remote_gate_cls.options(name="authrl-wc-smooth-gate", namespace=ns, get_if_exists=True).remote(
                events_per_sec
            )

    if hasattr(wc_mod, "MAX_EVENTS_PER_REQUEST"):
        wc_mod.MAX_EVENTS_PER_REQUEST = min(int(wc_mod.MAX_EVENTS_PER_REQUEST), max_chunk)

    hooked: list[str] = []
    for cls_name in ("_RayEventPacer", "_EventPacer"):
        cls = getattr(wc_mod, cls_name, None)
        if cls is None or not hasattr(cls, "acquire"):
            continue
        orig_acquire = cls.acquire

        async def _smoothed_acquire(self: Any, remaining: int, _orig: Any = orig_acquire) -> int:
            chunk_n = min(remaining, max_chunk)
            try:
                gate = getattr(self, "_authrl_gate", None) or _get_gate()
                self._authrl_gate = gate
                wait = float(await gate.reserve.remote(chunk_n))
                if wait > 0.0:
                    await asyncio.sleep(wait)
            except Exception as exc:
                logger.warning("AuthRL smooth White Circle gate reserve failed: %s", exc)
            return await _orig(self, chunk_n)

        cls.acquire = _smoothed_acquire
        hooked.append(f"{cls_name}.acquire")

    if not hooked:
        scorer_cls = getattr(wc_mod, "WhiteCircleScorer", None)
        if scorer_cls is not None and hasattr(scorer_cls, "_send_conversation"):
            orig_send = scorer_cls._send_conversation

            async def _smoothed_send(self: Any, client: Any, events: Any, deadline: float) -> Any:
                # Pace each <=max_chunk slice through the global Ray gate when no Halo pacer class exists.
                n_evs = max(1, len(events))
                try:
                    gate = getattr(self, "_authrl_gate", None) or _get_gate()
                    self._authrl_gate = gate
                    wait = float(await gate.reserve.remote(n_evs))
                    if wait > 0.0:
                        await asyncio.sleep(wait)
                except Exception as exc:
                    logger.warning("AuthRL smooth White Circle gate reserve failed: %s", exc)
                return await orig_send(self, client, events, deadline)

            scorer_cls._send_conversation = _smoothed_send
            hooked.append("WhiteCircleScorer._send_conversation")
        elif scorer_cls is not None and hasattr(scorer_cls, "score_one"):
            orig_score = scorer_cls.score_one

            async def _smoothed_score(self: Any, sample: Any) -> Any:
                try:
                    gate = getattr(self, "_authrl_gate", None) or _get_gate()
                    self._authrl_gate = gate
                    wait = float(await gate.reserve.remote(18))
                    if wait > 0.0:
                        await asyncio.sleep(wait)
                except Exception as exc:
                    logger.warning("AuthRL smooth White Circle gate reserve failed: %s", exc)
                return await orig_score(self, sample)

            scorer_cls.score_one = _smoothed_score
            hooked.append("WhiteCircleScorer.score_one")

    wc_mod._authrl_wc_smoothed = True
    logger.info(
        "AuthRL smooth White Circle pacer active: hooks=%s, max_chunk=%d, rate=%.1f events/s",
        hooked or ["MAX_EVENTS_PER_REQUEST_only"],
        max_chunk,
        events_per_sec,
    )


_install_wc_smooth_pacer()


def _factory(env_config: dict[str, Any]) -> AuthRLEnvironment:
    return AuthRLEnvironment(**env_config)


register_environment("authrl", _factory)

__all__ = ["AuthRLEnvironment", "build_authrl_tools"]
