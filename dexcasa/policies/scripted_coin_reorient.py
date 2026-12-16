"""Frozen actuator-only 60-degree coin reorientation baseline: turn, then hold."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from dexcasa.interfaces import Action
from dexcasa.policies.scripted_coin_flip import _FixedPalmPolicy


@dataclass(frozen=True)
class CoinReorientScriptedParams:
    """The single previously demonstrated index MCP command, fixed before evaluation."""

    turn_steps: int = 60
    turn_delta: tuple[tuple[str, float], ...] = (("finger2_joint1", .5),)

    def __post_init__(self):
        if (not isinstance(self.turn_steps, int) or isinstance(self.turn_steps, bool)
                or self.turn_steps != 60):
            raise ValueError("the frozen reorientation script turns over exactly 60 control steps")
        if len(self.turn_delta) != 1 or len(self.turn_delta[0]) != 2:
            raise ValueError("the reorientation script changes only finger2_joint1")
        name, value = self.turn_delta[0]
        if name != "finger2_joint1" or not np.isfinite(value) or not np.isclose(value, .5, rtol=0., atol=1e-12):
            raise ValueError("the frozen reorientation script uses finger2_joint1 +0.5 rad")

    def to_dict(self):
        return asdict(self)


class ScriptedCoinReorientPolicy(_FixedPalmPolicy):
    """Smoothstep index MCP +0.5 rad for 60 steps, then hold; no transfer stage."""

    name = "scripted"

    def __init__(self, params: CoinReorientScriptedParams | None = None):
        self.params = params or CoinReorientScriptedParams()
        self._phase = "UNINITIALIZED"

    def reset(self, obs, env):
        super().reset(obs, env)
        self._step = 0
        self._phase = "TURN"
        self.phase_log = []
        self._start = env.hand_rest_qpos.copy()
        self._target = self._start.copy()
        for name, delta in self.params.turn_delta:
            if name not in env.hand.joint_names:
                raise ValueError(f"unknown hand joint: {name}")
            self._target[list(env.hand.joint_names).index(name)] += delta
        self._target = np.clip(self._target, self._spec.hand_ctrl_min, self._spec.hand_ctrl_max)

    @property
    def phase(self):
        return self._phase

    def act(self, obs):
        if self._phase == "UNINITIALIZED":
            raise RuntimeError("reset the policy before requesting an action")
        self._step += 1
        phase = "TURN" if self._step <= self.params.turn_steps else "HOLD"
        if phase != self._phase:
            self.phase_log.append(dict(step=self._step, previous=self._phase, phase=phase))
        self._phase = phase
        fraction = min(1., self._step / self.params.turn_steps)
        weight = fraction * fraction * (3. - 2. * fraction)
        hand = self._start + weight * (self._target - self._start)
        return Action.from_physical(self._spec, self._arm_action(obs), hand)
