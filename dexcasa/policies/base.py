"""Policy interface used by the evaluation scripts."""

from __future__ import annotations

import abc

from dexcasa.interfaces.spec import Action, Observation


class Policy(abc.ABC):
    """``reset(obs, env)`` at the start of every episode, then ``act(obs) -> Action`` each step.

    ``env`` is passed to ``reset`` so a policy can read static properties (action spec, hand
    model, object geometry); ``act`` must only use the observation."""

    name: str = "policy"

    def reset(self, obs: Observation, env) -> None:  # noqa: B027 (optional hook)
        pass

    @abc.abstractmethod
    def act(self, obs: Observation) -> Action:
        raise NotImplementedError

    @property
    def phase(self) -> str:
        """Current internal phase, for logging / video overlays ("" if the policy has none)."""
        return ""
