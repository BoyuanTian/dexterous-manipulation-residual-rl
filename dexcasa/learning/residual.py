"""Bounded residual targets and state/reward adapter for the unchanged 60-degree task.

This module neither changes reset/physics nor decides task success. The native
CoinReorientEnv scorer remains authoritative. No sampled condition or failure
label is included in the actor observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from dexcasa.interfaces import Action


@dataclass(frozen=True)
class ResidualConfig:
    joints: tuple[str, ...] = ("finger2_joint1", "finger2_joint2", "finger3_joint1", "finger3_joint2")
    bounds: tuple[float, ...] = (.08, .04, .08, .04)

    def __post_init__(self):
        if not self.joints or len(set(self.joints)) != len(self.joints):
            raise ValueError("residual joints must be nonempty and unique")
        allowed = {f"finger{finger}_joint{joint}" for finger in (2, 3) for joint in range(1, 5)}
        if not set(self.joints).issubset(allowed):
            raise ValueError("only index and middle finger joints may receive residuals")
        bounds = np.asarray(self.bounds, float)
        if bounds.shape != (len(self.joints),) or not np.all(np.isfinite(bounds)) or np.any(bounds <= 0):
            raise ValueError("one finite positive radian bound is required per residual joint")

    def to_dict(self):
        return asdict(self)


# Concatenation order, dimensions and units. Joint order is the native Wuji order.
OBSERVATION_FIELDS = (
    ("hand_qpos", 20, "rad"), ("hand_qvel", 20, "rad/s"),
    ("coin_position_palm", 3, "m"), ("face_normal_palm", 3, "unit vector"),
    ("target_normal_palm", 3, "unit vector"),
    ("coin_position_difference_velocity_palm", 3, "m/s"),
    ("face_normal_difference_velocity_palm", 3, "1/s"),
    ("elapsed_step_over_120", 1, "fraction"),
    ("next_script_step_over_60_clipped", 1, "fraction"),
    ("next_script_hand_targets", 20, "rad"), ("hold_count_over_10", 1, "fraction"),
)
OBSERVATION_DIM = sum(size for _, size, _ in OBSERVATION_FIELDS)


class ResidualCoinController:
    """Call the frozen script once per control step and change selected targets.

    ``observation`` prepares and caches the next native script command. Repeated
    reads do not advance it. ``act`` consumes that command (or prepares it when no
    observation was requested) and takes normalized residuals in [-1, 1]. Zero
    residual returns the original action without a physical-unit round trip.
    """
    observation_dim = OBSERVATION_DIM

    def __init__(self, config: ResidualConfig | None = None):
        self.config = config or ResidualConfig()
        from dexcasa.policies.scripted_coin_reorient import ScriptedCoinReorientPolicy

        self.script = ScriptedCoinReorientPolicy()
        self._ready = False

    @property
    def action_dim(self):
        return len(self.config.joints)

    @property
    def phase(self):
        return self.script.phase

    def reset(self, obs, env):
        self._spec = env.action_spec
        names = list(env.hand.joint_names)
        self._indices = np.asarray([names.index(name) for name in self.config.joints], int)
        self.script.reset(obs, env)
        self._steps = 0
        self._pending = None
        self._last_nominal = None
        self._features = None
        self._feature_step = -1
        self._last_position = self._last_normal = None
        self.last_residual = np.zeros(self.action_dim)
        self.last_offsets = np.zeros(self.action_dim)
        self._ready = True

    def _prepare(self, obs):
        if not self._ready:
            raise RuntimeError("reset the residual controller before use")
        if self._pending is None:
            self._pending = self.script.act(obs)
        return self._pending

    def observation(self, obs, env, info=None):
        from dexcasa.envs.coin_task import face_normal_in_palm

        terminal = info is not None and info.get("termination_reason", "running") != "running"
        nominal = self._last_nominal if terminal else self._prepare(obs)
        if nominal is None:
            raise RuntimeError("terminal observation requires a preceding action")
        if self._feature_step == self._steps:
            return self._features.copy()
        palm_pos, palm_rotation = env.palm_pose()
        position = palm_rotation.T @ (obs.object_pos[0] - palm_pos)
        normal = face_normal_in_palm(obs.object_quat[0], palm_rotation)
        if self._last_position is None:
            position_velocity, normal_velocity = np.zeros(3), np.zeros(3)
        else:
            dt = (self._steps - self._feature_step) / env.control_freq
            position_velocity = (position - self._last_position) / dt
            normal_velocity = (normal - self._last_normal) / dt
        hold_count = env.task_state.hold_count if info is None else info["hold_count"]
        values = np.r_[obs.hand_qpos, obs.hand_qvel, position, normal, env.target_normal,
                       position_velocity, normal_velocity, self._steps / 120.,
                       min(1., (self._steps + 1) / 60.),
                       self._spec.hand_to_qpos(nominal.hand), hold_count / 10.]
        if values.shape != (OBSERVATION_DIM,) or not np.all(np.isfinite(values)):
            raise ValueError("residual observation must contain 78 finite state values")
        self._features = values.astype(np.float32)
        self._feature_step = self._steps
        self._last_position, self._last_normal = position.copy(), normal.copy()
        return self._features.copy()

    def act(self, obs, residual):
        residual = np.asarray(residual, dtype=float)
        if residual.shape != (self.action_dim,) or not np.all(np.isfinite(residual)):
            raise ValueError("residual must be a finite vector matching the selected joints")
        clipped = np.clip(residual, -1., 1.)
        nominal = self._prepare(obs)
        action = Action(nominal.arm.copy(), nominal.hand.copy())
        offsets = clipped * np.asarray(self.config.bounds)
        # Leave untouched normalized entries bitwise equal to the script, including
        # all 26 entries for a zero residual. Only selected nonzero offsets convert.
        changed = self._indices[offsets != 0.]
        if len(changed):
            targets = self._spec.hand_to_qpos(nominal.hand)
            targets[self._indices] += offsets
            targets = np.clip(targets, self._spec.hand_ctrl_min, self._spec.hand_ctrl_max)
            action.hand[changed] = self._spec.hand_from_qpos(targets)[changed]
        self.last_residual = clipped.copy()
        self.last_offsets = (self._spec.hand_to_qpos(action.hand)[self._indices]
                             - self._spec.hand_to_qpos(nominal.hand)[self._indices])
        self._last_nominal = nominal
        self._pending = None
        self._steps += 1
        return action.validate(self._spec)


@dataclass(frozen=True)
class RewardConfig:
    gamma: float = .99
    progress_scale: float = 2.
    success_bonus: float = 5.
    step_cost: float = .01
    drop_cost: float = 2.
    violation_cost: float = 2.
    residual_cost: float = .001

    def __post_init__(self):
        if not 0 < self.gamma <= 1:
            raise ValueError("reward discount must lie in (0, 1]")
        if any(not np.isfinite(value) or value < 0 for key, value in asdict(self).items() if key != "gamma"):
            raise ValueError("reward weights must be finite and nonnegative")

    def to_dict(self):
        return asdict(self)


class ResidualReward:
    """Discounted progress potential, strict terminal bonus, and explicit costs.

    phi = clip(1 - angle / radians(60), 0, 1). The discount correction prevents
    waiting near the goal or returning through an angle-progress loop from
    farming discounted shaping return. Physics invalidity is latched; subsequent
    angular improvement never earns progress or a success bonus. The terminal
    progress potential is retained: this is a finite-horizon shaping choice,
    not a claim of policy invariance relative to the sparse task reward.
    """
    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self.reset()

    @staticmethod
    def potential(angle):
        if not np.isfinite(angle):
            raise ValueError("angle must be finite")
        return float(np.clip(1. - angle / (np.pi / 3.), 0., 1.))

    def reset(self, angle=np.pi / 3.):
        self._potential = self.potential(angle)
        self._invalid = False
        self.last_terms = {}

    def step(self, info, residual):
        residual = np.asarray(residual, dtype=float)
        if residual.ndim != 1 or residual.size == 0 or not np.all(np.isfinite(residual)):
            raise ValueError("residual reward requires a nonempty finite action vector")
        cfg = self.config
        potential = self.potential(info["angle_goal"])
        newly_invalid = not bool(info["physical_valid"]) and not self._invalid
        self._invalid |= not bool(info["physical_valid"])
        dropped = bool(info["dropped"])
        valid = not self._invalid and not dropped
        # Success originates from the unchanged environment's ten-step hold scorer.
        strict_success = valid and bool(info["success"])
        self.last_terms = dict(
            progress=cfg.progress_scale * (cfg.gamma * potential - self._potential) if valid else 0.,
            success=cfg.success_bonus * strict_success,
            step=-cfg.step_cost,
            drop=-cfg.drop_cost * dropped,
            physical_violation=-cfg.violation_cost * newly_invalid,
            residual=-cfg.residual_cost * float(np.mean(np.clip(residual, -1., 1.) ** 2)),
        )
        self._potential = potential
        return float(sum(self.last_terms.values()))


def rollout_trace(env, seed, *, zero_residual=False, config=None):
    """Execute a fresh physical rollout, retaining full returned/state arrays."""
    from dexcasa.policies.scripted_coin_reorient import ScriptedCoinReorientPolicy

    obs = env.reset(seed=seed)
    policy = ResidualCoinController(config) if zero_residual else ScriptedCoinReorientPolicy()
    policy.reset(obs, env)
    observations, qpos, qvel = [obs.to_flat().copy()], [env.sim.data.qpos.copy()], [env.sim.data.qvel.copy()]
    actions, infos = [], []
    done = False
    while not done:
        if zero_residual:
            policy.observation(obs, env, infos[-1] if infos else None)
            action = policy.act(obs, np.zeros(policy.action_dim))
        else:
            action = policy.act(obs)
        actions.append(action.to_flat().copy())
        obs, _, done, info = env.step(action)
        infos.append(info)
        observations.append(obs.to_flat().copy())
        qpos.append(env.sim.data.qpos.copy())
        qvel.append(env.sim.data.qvel.copy())
    return dict(seed=seed, actions=np.asarray(actions), observations=np.asarray(observations),
                qpos=np.asarray(qpos), qvel=np.asarray(qvel), infos=infos,
                reset=env.last_reset, success=bool(infos[-1]["success"]))


def compare_zero_residual(env, seed, *, config=None):
    """Run the original and zero controller independently, then compare evidence.

    Returns (JSON-compatible summary, script trace, residual trace). Callers save
    arrays separately (e.g. NPZ) and retain both info/reset records as JSON.
    """
    original = rollout_trace(env, seed, zero_residual=False)
    residual = rollout_trace(env, seed, zero_residual=True, config=config)
    comparisons = {}
    for key in ("actions", "observations", "qpos", "qvel"):
        a, b = original[key], residual[key]
        same_shape = a.shape == b.shape
        comparisons[key] = dict(shape_original=list(a.shape), shape_residual=list(b.shape),
                                exact_equal=bool(same_shape and np.array_equal(a, b)),
                                max_absolute_error=float(np.max(np.abs(a - b))) if same_shape else None)
    # Returned info/reset trees contain native Python scalars and lists.
    infos_equal = original["infos"] == residual["infos"]
    resets_equal = original["reset"] == residual["reset"]
    summary = dict(seed=int(seed), comparisons=comparisons, infos_exact_equal=infos_equal,
                   resets_exact_equal=resets_equal, original_success=original["success"],
                   residual_success=residual["success"],
                   passed=all(row["exact_equal"] for row in comparisons.values()) and infos_equal and resets_equal)
    return summary, original, residual
