"""Interactive RL environment interfaces, action parsers, and env-reward verifier."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from metalrl.types import PromptItem
from metalrl.verifier.base import EnvRewardVerifier, Verifier


@dataclass(slots=True)
class StepResult:
    """Result returned by a single environment step."""

    observation: str
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedAction:
    """Structured action extracted from an assistant completion turn."""

    kind: Literal["command", "done", "noop"]
    command: str = ""
    raw: str = ""


class ActionParser(ABC):
    """Extracts an executable environment action from raw assistant output text."""

    stop_strings: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, text: str) -> ParsedAction:
        """Parse assistant text into a structured `ParsedAction`."""


_BASH_TAG_RE = re.compile(
    r"<(?:bash|cmd|command)>\s*(.*?)\s*</(?:bash|cmd|command)>", re.DOTALL | re.I
)
_FENCED_SH_RE = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.DOTALL | re.I)
_DONE_RE = re.compile(r"(?:<done\s*/?>|</done>|<finish\s*/?>|\bTASK_COMPLETE\b)", re.I)


class BashTagActionParser(ActionParser):
    """Parses `<bash>...</bash>`, `<cmd>...</cmd>`, or fenced bash blocks plus `<done>`."""

    stop_strings: tuple[str, ...] = ("</bash>", "</done>")

    def parse(self, text: str) -> ParsedAction:
        # Prefer explicit shell blocks if present; only terminate when no command remains.
        m = _BASH_TAG_RE.search(text)
        if m is not None:
            cmd = m.group(1).strip()
            if cmd:
                return ParsedAction(kind="command", command=cmd, raw=text)

        m = _FENCED_SH_RE.search(text)
        if m is not None:
            cmd = m.group(1).strip()
            if cmd:
                return ParsedAction(kind="command", command=cmd, raw=text)

        if _DONE_RE.search(text):
            return ParsedAction(kind="done", command="", raw=text)

        return ParsedAction(kind="noop", command="", raw=text)


class EnvSession(ABC):
    """Live isolated environment episode instance (one per rollout trajectory)."""

    @abstractmethod
    def reset(self) -> str:
        """Initialize the episode and return any initial environment observation text."""

    @abstractmethod
    def step(self, action_text: str) -> StepResult:
        """Apply one assistant turn to the environment and return `(observation, reward, done)`."""

    def evaluate(self) -> float:
        """Compute final scalar reward at episode end (e.g. benchmark test suite)."""
        return 0.0

    def close(self) -> None:
        """Release all OS/container resources owned by this session (must be idempotent)."""
        return None

    def __enter__(self) -> EnvSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class Environment(ABC):
    """Factory that instantiates isolated `EnvSession` objects for rollout prompts."""

    @abstractmethod
    def create_session(self, prompt: PromptItem) -> EnvSession:
        """Create a fresh isolated session for `prompt`."""


class _TRLSessionWrapper(EnvSession):
    """Wraps a TRL/Gym-like environment instance exposing `reset()` and `step(action)`."""

    def __init__(self, inner: Any, prompt: PromptItem) -> None:
        self._inner = inner
        self._prompt = prompt
        self._last_reward = 0.0

    def reset(self) -> str:
        try:
            res = self._inner.reset(prompt=self._prompt.prompt_text)
        except TypeError:
            res = self._inner.reset()
        if isinstance(res, tuple):
            return str(res[0]) if res and res[0] is not None else ""
        return str(res) if res is not None else ""

    def step(self, action_text: str) -> StepResult:
        res = self._inner.step(action_text)
        if isinstance(res, StepResult):
            self._last_reward = float(res.reward)
            return res
        if isinstance(res, dict):
            reward = float(res.get("reward", 0.0))
            self._last_reward = reward
            return StepResult(
                observation=str(res.get("observation", "")),
                reward=reward,
                done=bool(res.get("done", res.get("terminated", False))),
                info=dict(res.get("info", {})),
            )
        if isinstance(res, tuple):
            obs = str(res[0]) if len(res) > 0 and res[0] is not None else ""
            reward = float(res[1]) if len(res) > 1 else 0.0
            self._last_reward = reward
            if len(res) >= 5:
                done = bool(res[2] or res[3])
                info = dict(res[4]) if isinstance(res[4], dict) else {}
            elif len(res) == 4:
                done = bool(res[2])
                info = dict(res[3]) if isinstance(res[3], dict) else {}
            elif len(res) == 3:
                done = bool(res[2])
                info = {}
            else:
                done = False
                info = {}
            return StepResult(observation=obs, reward=reward, done=done, info=info)
        return StepResult(observation=str(res), reward=0.0, done=False)

    def evaluate(self) -> float:
        if hasattr(self._inner, "evaluate"):
            return float(self._inner.evaluate())
        return 0.0

    def close(self) -> None:
        if hasattr(self._inner, "close"):
            self._inner.close()


class TRLEnvironmentAdapter(Environment):
    """Adapts a TRL `environment_factory` callable into a MetalRL `Environment`."""

    def __init__(self, environment_factory: Any) -> None:
        self._factory = environment_factory

    def create_session(self, prompt: PromptItem) -> EnvSession:
        try:
            inner = self._factory(prompt)
        except TypeError:
            inner = self._factory()
        return _TRLSessionWrapper(inner, prompt)


__all__ = [
    "ActionParser",
    "BashTagActionParser",
    "EnvRewardVerifier",
    "EnvSession",
    "Environment",
    "ParsedAction",
    "StepResult",
    "TRLEnvironmentAdapter",
    "Verifier",
]
