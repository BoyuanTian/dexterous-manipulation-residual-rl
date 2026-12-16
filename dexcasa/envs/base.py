"""``DexCasaEnv``: robosuite interface for tabletop control.

It wraps a robosuite environment and exposes :class:`~dexcasa.interfaces.Observation` /
:class:`~dexcasa.interfaces.Action` instead of robosuite's dict / flat-array API. Subclasses
implement :meth:`_make_robosuite_env` (scene, robot, controller) and declare
:attr:`object_names` (and :attr:`goal_names` + :meth:`_goal_poses` for goal-conditioned
tasks); task logic (reward, success, done) is added by overriding :meth:`_reward`,
:meth:`_done` and :meth:`_info`.
"""

from __future__ import annotations

import abc
from typing import Sequence

import mujoco
import numpy as np

from dexcasa.interfaces.spec import Action, ActionSpec, Observation, ObservationSpec

# Camera images from robosuite observables arrive vertically flipped (raw offscreen buffer);
# DexCasaEnv flips them so row 0 is the top of the image.


class DexCasaEnv(abc.ABC):
    """Base class wrapping a robosuite env behind the dexcasa Observation/Action interface.

    Args:
        camera_names: cameras rendered into ``Observation.images`` each step. Empty disables
            per-step camera observations (fast, for tests and evaluation).
        image_size: ``(height, width)`` of the observation images.
        control_freq: policy rate in Hz (robosuite steps the sim at 500 Hz underneath).
        seed: passed to robosuite (its placement samplers and robot init noise draw from
            ``env.rng``) and also seeds numpy's global RNG. Subclasses must forward
            ``self.seed`` to ``robosuite.make`` for it to take effect.
        offscreen_render: create the offscreen renderer so :meth:`render` works even when
            ``camera_names`` is empty (e.g. to record a video without per-step image
            observations). Default: ``True`` iff ``camera_names`` is non-empty.
    """

    #: robosuite object names whose ``<name>_pos`` / ``<name>_quat`` observables are exposed.
    object_names: tuple[str, ...] = ()
    #: goal-conditioned tasks: one goal pose per entry, provided by :meth:`_goal_poses`.
    goal_names: tuple[str, ...] = ()
    arm_name: str = "right"

    def __init__(
        self,
        camera_names: Sequence[str] = ("frontview",),
        image_size: tuple[int, int] = (240, 320),
        control_freq: int = 20,
        seed: int | None = None,
        offscreen_render: bool | None = None,
    ):
        self.camera_names = tuple(camera_names)
        self.image_height, self.image_width = image_size
        self.control_freq = control_freq
        self.seed = seed
        self.offscreen_render = bool(self.camera_names) if offscreen_render is None else bool(offscreen_render)
        if seed is not None:
            np.random.seed(seed)
        self._env = self._make_robosuite_env()
        self._robot = self._env.robots[0]
        self._hand = self._robot.gripper[self.arm_name]
        self._t = 0
        self._action_spec = self._build_action_spec()
        self._observation_spec = self._build_observation_spec()
        # cached sim ids for fingertips / keypoints / object bodies
        self._resolve_ids()

    # ------------------------------------------------------------------ construction hooks
    @abc.abstractmethod
    def _make_robosuite_env(self):
        """Return a robosuite env. Must honour ``self.camera_names``, ``self.image_height``,
        ``self.image_width`` and ``self.control_freq`` (use :meth:`robosuite_camera_kwargs`)."""

    def robosuite_camera_kwargs(self) -> dict:
        """kwargs implementing ``camera_names``/``image_size``/``offscreen_render`` for
        ``robosuite.make``."""
        if self.camera_names:
            return dict(
                has_offscreen_renderer=True,
                use_camera_obs=True,
                camera_names=list(self.camera_names),
                camera_heights=self.image_height,
                camera_widths=self.image_width,
            )
        return dict(has_offscreen_renderer=self.offscreen_render, use_camera_obs=False)

    def _build_action_spec(self) -> ActionSpec:
        arm_ctrl = self._robot.part_controllers[self.arm_name]
        hand = self._hand
        return ActionSpec(
            arm_dim=int(arm_ctrl.control_dim),
            hand_dim=int(hand.dof),
            arm_output_min=np.asarray(arm_ctrl.output_min, dtype=np.float64),
            arm_output_max=np.asarray(arm_ctrl.output_max, dtype=np.float64),
            hand_ctrl_min=hand.ctrl_range[:, 0].copy(),
            hand_ctrl_max=hand.ctrl_range[:, 1].copy(),
            hand_joint_names=tuple(hand.joints),
            control_freq=float(self.control_freq),
        )

    def _build_observation_spec(self) -> ObservationSpec:
        return ObservationSpec(
            arm_dof=len(self._robot.robot_model.joints),
            hand_dof=int(self._hand.dof),
            object_names=tuple(self.object_names),
            goal_names=tuple(self.goal_names),
            camera_names=self.camera_names,
            image_height=self.image_height,
            image_width=self.image_width,
            arm_joint_names=tuple(self._robot.robot_model.joints),
            hand_joint_names=tuple(self._hand.joints),
        )

    def _resolve_ids(self):
        model = self._env.sim.model._model
        self._tip_site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in self._hand.fingertip_sites]
        self._kp_lookup = []  # ("site"|"body", id) for each of the 21 keypoints
        for body_name, tip_id in zip(self._hand.keypoint_bodies, _tip_for_keypoints(self._tip_site_ids)):
            if body_name is None:
                self._kp_lookup.append(("site", tip_id))
            else:
                self._kp_lookup.append(("body", mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)))
        missing = [n for n in self._hand.fingertip_sites if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) < 0]
        if missing or any(i < 0 for _, i in self._kp_lookup):
            raise RuntimeError(f"hand keypoint sites/bodies not found in model: {missing}")

    # ------------------------------------------------------------------ public API
    @property
    def action_spec(self) -> ActionSpec:
        return self._action_spec

    @property
    def action_dim(self) -> int:
        return self._action_spec.dim

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def sim(self):
        """Underlying robosuite ``MjSim``."""
        return self._env.sim

    @property
    def robosuite_env(self):
        return self._env

    @property
    def hand(self):
        """The :class:`~dexcasa.models.wuji_hand.WujiHand` gripper model."""
        return self._hand

    @property
    def t(self) -> int:
        """Control steps since the last reset."""
        return self._t

    def reset(self) -> Observation:
        raw = self._env.reset()
        self._t = 0
        return self._build_observation(raw)

    def step(self, action: Action | np.ndarray) -> tuple[Observation, float, bool, dict]:
        """Apply one control step. ``action`` may be an :class:`Action` or a flat array of
        length ``action_dim``. Raises ``ActionRangeError`` for out-of-range values."""
        if not isinstance(action, Action):
            action = Action.from_flat(self._action_spec, action)
        action.validate(self._action_spec)
        raw, rs_reward, _, rs_info = self._env.step(action.to_flat())
        self._t += 1
        obs = self._build_observation(raw)
        info = {"t": self._t, "robosuite_reward": float(rs_reward)}
        info.update(self._info(obs, rs_info))
        return obs, self._reward(obs, info), self._done(obs, info), info

    def render(self, camera_name: str | None = None, height: int | None = None, width: int | None = None) -> np.ndarray:
        """Render an upright ``(H, W, 3)`` uint8 RGB frame from ``camera_name``
        (default: first declared camera). Requires the offscreen renderer (``camera_names``)."""
        if not self.offscreen_render:
            raise RuntimeError("render() needs the offscreen renderer: construct the env with camera_names or offscreen_render=True")
        camera_name = camera_name or (self.camera_names[0] if self.camera_names else self._env.camera_names[0])
        h, w = height or self.image_height, width or self.image_width
        return self._env.sim.render(height=h, width=w, camera_name=camera_name)[::-1].copy()

    def close(self):
        self._env.close()

    # ------------------------------------------------------------------ task hooks
    def _reward(self, obs: Observation, info: dict) -> float:
        return 0.0

    def _done(self, obs: Observation, info: dict) -> bool:
        return False

    def _info(self, obs: Observation, robosuite_info: dict) -> dict:
        return {}

    def _goal_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """``(goal_pos (n_goals, 3), goal_quat (n_goals, 4) xyzw)`` in the world frame, one row
        per :attr:`goal_names` entry. Goal-conditioned tasks override this."""
        return np.zeros((0, 3)), np.zeros((0, 4))

    # ------------------------------------------------------------------ observation assembly
    def _build_observation(self, raw: dict) -> Observation:
        pre = self._robot.robot_model.naming_prefix  # "robot0_"
        data = self._env.sim.data._data
        tips = np.stack([data.site_xpos[i] for i in self._tip_site_ids])
        kps = np.stack([data.site_xpos[i] if kind == "site" else data.xpos[i] for kind, i in self._kp_lookup])
        n_obj = len(self.object_names)
        obj_pos = np.zeros((n_obj, 3))
        obj_quat = np.zeros((n_obj, 4))
        for k, name in enumerate(self.object_names):
            obj_pos[k] = raw[f"{name}_pos"]
            obj_quat[k] = raw[f"{name}_quat"]
        goal_pos, goal_quat = self._goal_poses()
        images = {cam: np.ascontiguousarray(raw[f"{cam}_image"][::-1]) for cam in self.camera_names}
        f64 = lambda x: np.asarray(x, dtype=np.float64).copy()  # noqa: E731
        obs = Observation(
            arm_qpos=f64(raw[f"{pre}joint_pos"]),
            arm_qvel=f64(raw[f"{pre}joint_vel"]),
            hand_qpos=f64(raw[f"{pre}gripper_qpos"]),
            hand_qvel=f64(raw[f"{pre}gripper_qvel"]),
            eef_pos=f64(raw[f"{pre}eef_pos"]),
            eef_quat=f64(raw[f"{pre}eef_quat"]),
            fingertip_pos=f64(tips),
            hand_keypoints=f64(kps),
            object_pos=obj_pos,
            object_quat=obj_quat,
            goal_pos=f64(goal_pos).reshape(-1, 3),
            goal_quat=f64(goal_quat).reshape(-1, 4),
            images=images,
        )
        return obs.validate(self._observation_spec)


def _tip_for_keypoints(tip_site_ids):
    """Yield the tip site id aligned with each of the 21 keypoint slots (None for non-tips)."""
    out = [None]  # wrist
    for tip_id in tip_site_ids:
        out += [None, None, None, tip_id]
    return out
