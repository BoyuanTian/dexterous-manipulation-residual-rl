"""robosuite-level scene for table-top pick-and-place and in-hand setup experiments.

``PickPlaceTableScene`` assembles the robosuite ``TableArena``, the robot, one task object and
a visual-only goal marker, and exposes the sim queries the tasks need (contacts, velocities,
pose setters). It deliberately has **no** task logic: reward is 0, success is False and objects
are not randomized here. The outer environment owns sampling, reset verification and any
task logic, so both task and setup environments can use the same scene.

Modelled on robosuite's ``Lift`` (same arena, base offset and cameras as the bring-up env).
"""

from __future__ import annotations

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.transform_utils import convert_quat

from dexcasa.envs.objects import GOAL_RGBA, make_goal_marker, make_task_object
from dexcasa.utils.rotations import xyzw_to_wxyz

TABLE_FULL_SIZE = (0.8, 0.8, 0.05)
TABLE_FRICTION = (1.0, 5e-3, 1e-4)
TABLE_OFFSET = (0.0, 0.0, 0.8)


class PickPlaceTableScene(ManipulationEnv):
    """Table + one object + goal marker. See module docstring.

    Args:
        robots: robosuite robot name(s), e.g. ``"UR5e"``.
        object_spec: see :mod:`dexcasa.envs.objects`.
        object_name: robosuite name of the object (observables ``<name>_pos`` / ``<name>_quat``).
        object_half_size: cube half-size (m).
        object_scale: legacy scale parameter, ignored for primitive objects.
        object_kwargs: extra keyword arguments for :func:`dexcasa.envs.objects.make_task_object`
            (e.g. ``coin=CoinSpec(...)`` for the ``"coin"`` spec).
        show_goal_marker: render the translucent goal twin (``False`` makes it fully transparent).
        enable_multiccd: MuJoCo's multi-point convex collision (``<flag multiccd>``); off by
            default, robosuite's setting. Opt-in is limited to coin/block setup experiments;
            the original cube scene retains its collision setting.
        **kwargs: forwarded to :class:`ManipulationEnv` (controller_configs, gripper_types,
            cameras, control_freq, seed, ...).
    """

    def __init__(
        self,
        robots="UR5e",
        object_spec: str = "cube",
        object_name: str = "cube",
        object_half_size: float = 0.021,
        object_scale: float = 1.0,
        object_kwargs: dict | None = None,
        show_goal_marker: bool = True,
        goal_marker_rgba=GOAL_RGBA,
        enable_multiccd: bool = False,
        table_full_size=TABLE_FULL_SIZE,
        table_friction=TABLE_FRICTION,
        **kwargs,
    ):
        if enable_multiccd and object_spec not in ("coin", "in_hand_block"):
            raise ValueError("enable_multiccd is only supported for coin/in_hand_block experiments")
        self.object_spec = object_spec
        self.object_name = object_name
        self.object_half_size = object_half_size
        self.object_scale = object_scale
        self.object_kwargs = dict(object_kwargs or {})
        self.show_goal_marker = show_goal_marker
        self.enable_multiccd = enable_multiccd
        self.goal_marker_rgba = tuple(goal_marker_rgba)
        self.goal_marker_name = f"{object_name}_goal"
        self.table_full_size = tuple(table_full_size)
        self.table_friction = tuple(table_friction)
        self.table_offset = np.array(TABLE_OFFSET)
        self.use_object_obs = True
        self.task_object = None
        self.object_info = None
        self.goal_marker = None
        super().__init__(robots=robots, **kwargs)

    # ------------------------------------------------------------------ robosuite hooks
    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False

    def _load_model(self):
        super()._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size, table_friction=self.table_friction,
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        self.task_object, self.object_info = make_task_object(
            self.object_spec, name=self.object_name, half_size=self.object_half_size, scale=self.object_scale,
            **self.object_kwargs)
        self.goal_marker = make_goal_marker(self.goal_marker_name, self.object_info, rgba=self.goal_marker_rgba,
                                            visible=self.show_goal_marker)
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.task_object, self.goal_marker],
            enable_multiccd=self.enable_multiccd,
        )

    def _setup_references(self):
        super()._setup_references()
        self.object_body_id = self.sim.model.body_name2id(self.task_object.root_body)
        self.goal_body_id = self.sim.model.body_name2id(self.goal_marker.root_body)
        self.object_joint = self.task_object.joints[0]
        self.object_geom_ids = [self.sim.model.geom_name2id(g) for g in self.task_object.contact_geoms]
        self.table_geom_id = self.sim.model.geom_name2id("table_collision")
        # Static quantities come from the model, not sim.data: _setup_references runs after
        # sim.reset() and before the first forward pass, when xpos/site_xpos are stale.
        self.table_top_z = float(self.table_offset[2])
        hand = self.robots[0].gripper["right"]
        self.hand_geom_ids = [self.sim.model.geom_name2id(g) for g in hand.contact_geoms]
        self.finger_geom_ids = [i for i, g in zip(self.hand_geom_ids, hand.contact_geoms) if "finger" in g]
        self.finger_geom_ids_by_digit = {
            digit: [i for i, g in zip(self.hand_geom_ids, hand.contact_geoms) if f"finger{digit}_" in g]
            for digit in range(1, 6)
        }
        self.palm_geom_ids = [i for i, g in zip(self.hand_geom_ids, hand.contact_geoms) if "palm" in g]
        self.grip_site_id = self.sim.model.site_name2id(hand.important_sites["grip_site"])
        palm_name = hand.correct_naming("palm_link")
        self.palm_body_id = self.sim.model.body_name2id(palm_name) if palm_name in self.sim.model.body_names else None
        self.hand_qpos_indexes = np.array(self.robots[0]._ref_gripper_joint_pos_indexes["right"])
        self.robot_base_xy = np.array(self.sim.model.body_pos[self.sim.model.body_name2id("robot0_base")][:2])

    def _setup_observables(self):
        observables = super()._setup_observables()
        modality = "object"
        body_id = self.object_body_id

        @sensor(modality=modality)
        def obj_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[body_id])

        @sensor(modality=modality)
        def obj_quat(obs_cache):
            return convert_quat(np.array(self.sim.data.body_xquat[body_id]), to="xyzw")

        for name, s in ((f"{self.object_name}_pos", obj_pos), (f"{self.object_name}_quat", obj_quat)):
            observables[name] = Observable(name=name, sensor=s, sampling_rate=self.control_freq)
        return observables

    def _reset_internal(self):
        super()._reset_internal()
        # A sane default pose (table centre); the task env overwrites it right after reset.
        z = self.table_top_z + self.object_info.resting_height + 0.003
        self.set_object_pose(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 0.0, 1.0]))
        self.set_goal_marker_pose(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, 0.0, 1.0]))

    # ------------------------------------------------------------------ pose setters
    def set_object_pose(self, pos, quat_xyzw):
        """Teleport the object (free joint) to ``pos`` / ``quat`` (xyzw) with zero velocity."""
        self.sim.data.set_joint_qpos(self.object_joint, np.concatenate([np.asarray(pos, float), xyzw_to_wxyz(quat_xyzw)]))
        self.sim.data.set_joint_qvel(self.object_joint, np.zeros(6))

    def set_hand_qpos(self, qpos):
        """Write the hand joint positions directly (rad, hand joint order), zero velocity."""
        qpos = np.asarray(qpos, float)
        if qpos.shape != self.hand_qpos_indexes.shape or not np.all(np.isfinite(qpos)):
            raise ValueError(f"hand qpos must be finite with shape {self.hand_qpos_indexes.shape}")
        self.sim.data.qpos[self.hand_qpos_indexes] = qpos
        self.sim.data.qvel[self.robots[0]._ref_gripper_joint_vel_indexes["right"]] = 0.0

    def set_goal_marker_pose(self, pos, quat_xyzw):
        """Move the joint-less goal marker body; call ``sim.forward()`` afterwards."""
        self.sim.model.body_pos[self.goal_body_id] = np.asarray(pos, float)
        self.sim.model.body_quat[self.goal_body_id] = xyzw_to_wxyz(quat_xyzw)

    # ------------------------------------------------------------------ queries
    @property
    def hand(self):
        return self.robots[0].gripper["right"]

    def grip_site_pos(self) -> np.ndarray:
        return np.array(self.sim.data.site_xpos[self.grip_site_id])

    def palm_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of the Wuji ``palm_link`` frame: x = palm normal, z = fingers."""
        if self.palm_body_id is None:
            raise ValueError("palm_pose requires a gripper with a palm_link body, such as WujiHand")
        return (np.array(self.sim.data.body_xpos[self.palm_body_id]),
                np.array(self.sim.data.body_xmat[self.palm_body_id]).reshape(3, 3))

    def object_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.array(self.sim.data.body_xpos[self.object_body_id]),
                convert_quat(np.array(self.sim.data.body_xquat[self.object_body_id]), to="xyzw"))

    def object_velocity(self) -> tuple[float, float]:
        """(linear speed m/s, angular speed rad/s) of the object body."""
        lin = self.sim.data.get_body_xvelp(self.task_object.root_body)
        ang = self.sim.data.get_body_xvelr(self.task_object.root_body)
        return float(np.linalg.norm(lin)), float(np.linalg.norm(ang))

    def _contact_pairs(self):
        data = self.sim.data
        for i in range(data.ncon):
            c = data.contact[i]
            yield c.geom1, c.geom2, c.dist

    def hand_object_contact(self) -> bool:
        """Any hand collision geom (adapter included) touching the object."""
        hand, obj = set(self.hand_geom_ids), set(self.object_geom_ids)
        return any((g1 in hand and g2 in obj) or (g2 in hand and g1 in obj) for g1, g2, _ in self._contact_pairs())

    def _object_touches(self, geom_ids) -> bool:
        obj, other = set(self.object_geom_ids), set(geom_ids)
        return any((g1 in obj and g2 in other) or (g2 in obj and g1 in other) for g1, g2, _ in self._contact_pairs())

    def object_palm_contact(self) -> bool:
        """The object touches a palm collision geom."""
        return self._object_touches(self.palm_geom_ids)

    def object_finger_contact(self) -> bool:
        """The object touches a finger collision geom (thumb included)."""
        return self._object_touches(self.finger_geom_ids)

    def object_contact_fingers(self) -> tuple[int, ...]:
        """Digits contacting the object, in order 1–5 (1 is the thumb)."""
        return tuple(digit for digit, geom_ids in self.finger_geom_ids_by_digit.items() if self._object_touches(geom_ids))

    def hand_table_contact(self) -> bool:
        """Any finger geom touching the table top (a 'table strike')."""
        fingers, table = set(self.finger_geom_ids), self.table_geom_id
        return any((g1 in fingers and g2 == table) or (g2 in fingers and g1 == table) for g1, g2, _ in self._contact_pairs())

    def object_table_contact(self) -> bool:
        obj, table = set(self.object_geom_ids), self.table_geom_id
        return any((g1 in obj and g2 == table) or (g2 in obj and g1 == table) for g1, g2, _ in self._contact_pairs())

    def object_max_penetration(self) -> float:
        """Deepest penetration (m, >= 0) among contacts involving the object."""
        obj = set(self.object_geom_ids)
        depths = [-d for g1, g2, d in self._contact_pairs() if (g1 in obj or g2 in obj) and d < 0]
        return float(max(depths)) if depths else 0.0

    def check_grasp(self) -> bool:
        """robosuite grasp check: thumb and at least one other finger touch the object."""
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.task_object))
