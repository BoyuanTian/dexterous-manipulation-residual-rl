"""Shared pinch initialisation, control and physics checks for both coin tasks."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dexcasa.envs.coin_geometry import ExcludedCrossDigitAudit
from dexcasa.envs.coin_task import CoinFlipConfig, CoinFlipTracker, face_normal_in_palm
from dexcasa.envs.in_hand_setup import InHandSetupEnv, sustained_settle_start
from dexcasa.envs.pick_place import ResetError


class CoinFlipEnv(InHandSetupEnv):
    """Selected thin-coin reset, complete task scoring, and physics-rate validity audit."""
    goal_names = ("in_hand_object",)

    def __init__(self, config=None, camera_names=(), image_size=(480, 640), control_freq=20,
                 seed=None, offscreen_render=None):
        if control_freq != 20:
            raise ValueError("CoinFlipEnv evaluates 10-step holds at exactly 20 Hz")
        self._audit = None
        self.task_state = None
        self._goal_palm_rotation = None
        self._episode_done = False
        super().__init__(config or CoinFlipConfig(), camera_names=camera_names, image_size=image_size,
                         control_freq=control_freq, seed=seed, offscreen_render=offscreen_render)
        if not np.isclose(self.sim.model.opt.timestep, .002, rtol=0., atol=1e-12):
            self.close()
            raise ValueError("CoinFlipEnv requires the actual model physics timestep to be 0.002 s")
        self._hand_rest = np.asarray(self.config.hold_qpos, float)
        self._audit = ExcludedCrossDigitAudit(self, gate=self.config.max_excluded_intersection)
        lo, hi = self.hand.ctrl_range.T
        if np.any(np.asarray(self.config.initial_qpos) < lo) or np.any(np.asarray(self.config.initial_qpos) > hi):
            raise ValueError("initial_qpos lies outside hand joint limits")
        if np.any(self._hand_rest < lo) or np.any(self._hand_rest > hi):
            raise ValueError("hold_qpos lies outside hand actuator limits")

    @property
    def start_normal(self):
        return None if self.task_state is None else self.task_state.start_normal.copy()

    @property
    def target_normal(self):
        return None if self.task_state is None else self.task_state.target_normal.copy()

    @property
    def start_center(self):
        return None if self.task_state is None else self.task_state.start_center.copy()

    def _goal_poses(self):
        p, r = self.palm_pose()
        center = self.config.initial_center if self.task_state is None else self.task_state.start_center
        goal_r = self._goal_palm_rotation
        if goal_r is None:
            goal_r = self._target_palm_rotation(Rotation.from_quat(self.config.initial_quat).as_matrix())
        return (p + r @ center)[None], Rotation.from_matrix(r @ goal_r).as_quat()[None]

    def _make_task_tracker(self, normal, center):
        """Task hook; the original flip remains a face reversal."""
        return CoinFlipTracker(self.config, normal, center)

    def _target_palm_rotation(self, start_rotation):
        """Representative goal attitude; scoring ignores coin-axis spin."""
        return start_rotation @ Rotation.from_euler("x", np.pi).as_matrix()

    def _clear_measurements(self):
        super()._clear_measurements()
        self._excluded_step_peak = self._peak_arm_drift = self._peak_arm_angle_drift = 0.
        self._foreign_contacts = set()
        self._substep_dropped = False

    def _measure_contacts(self):
        super()._measure_contacts()
        if self._audit is not None:
            self._excluded_step_peak = max(self._excluded_step_peak, self._audit.sample()["maximum_intersection_m"])
        obj = set(self.scene.object_geom_ids)
        support = set(self.scene.palm_geom_ids + self.scene.finger_geom_ids)
        for contact in self.sim.data.contact[:self.sim.data.ncon]:
            if contact.dist > 0 or (contact.geom1 not in obj and contact.geom2 not in obj):
                continue
            other = contact.geom2 if contact.geom1 in obj else contact.geom1
            if other not in obj and other not in support:
                self._foreign_contacts.add(self.sim.model.geom_id2name(other))
        if self._home_pos is not None:
            self._peak_arm_drift = max(self._peak_arm_drift, float(np.linalg.norm(self.scene.grip_site_pos() - self._home_pos)))
            rot = self.sim.data.site_xmat[self.scene.grip_site_id].reshape(3, 3)
            self._peak_arm_angle_drift = max(self._peak_arm_angle_drift, float(Rotation.from_matrix(self._home_rot @ rot.T).magnitude()))
            pos, _ = self.scene.object_pose()
            palm_pos, _ = self.palm_pose()
            self._substep_dropped |= bool(pos[2] < palm_pos[2] - self.config.drop_depth)

    def _metrics(self):
        m = super()._metrics()
        m.update(excluded_cross_digit_intersection=self._excluded_step_peak,
                 peak_arm_drift=self._peak_arm_drift, peak_arm_angle_drift=self._peak_arm_angle_drift,
                 foreign_contacts=sorted(self._foreign_contacts),
                 dropped=bool(m["dropped"] or self._substep_dropped))
        return m

    def reset(self, *, seed=None):
        self._t = 0
        self.last_reset = {}
        self.task_state = None
        self._goal_palm_rotation = None
        self._episode_done = False
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.seed = seed
        cfg = self.config
        self._hand_rest = np.asarray(cfg.hold_qpos, float)
        attempts = []
        self.scene.contact_observer = None
        try:
            for attempt in range(1, cfg.max_reset_attempts + 1):
                self.scene.contact_observer = None
                self.scene.reset()
                translation = self._rng.uniform(-cfg.jitter, cfg.jitter, 3)
                rotvec = self._rng.uniform(-cfg.rotation_jitter, cfg.rotation_jitter, 3) if cfg.rotation_jitter else np.zeros(3)
                hand_delta = self._rng.uniform(-cfg.hand_jitter, cfg.hand_jitter, 20) if cfg.hand_jitter else np.zeros(20)
                q = np.clip(np.asarray(cfg.initial_qpos) + hand_delta, *self.hand.ctrl_range.T)
                self.scene.set_hand_qpos(q)
                self.sim.forward()
                self._home_pos = self.scene.grip_site_pos().copy()
                self._home_rot = self.sim.data.site_xmat[self.scene.grip_site_id].reshape(3, 3).copy()
                p, r = self.palm_pose()
                offset = np.asarray(cfg.initial_center) + translation
                local_r = Rotation.from_rotvec(rotvec) * Rotation.from_quat(cfg.initial_quat)
                release = p + r @ offset
                quat = Rotation.from_matrix(r @ local_r.as_matrix()).as_quat()
                self.scene.set_object_pose(release, quat)
                self.sim.forward()
                self._clear_measurements()
                self._audit = ExcludedCrossDigitAudit(self, gate=cfg.max_excluded_intersection)
                self._audit.phase = "reset"
                self.scene.contact_observer = self._measure_contacts
                self._measure_contacts()
                initial_peak = self._peak_pen
                trace = []
                for k in range(1, cfg.settle_steps + 1):
                    self.scene.step(self.hold_action().to_flat())
                    self.sim.forward()
                    self._measure_contacts()
                    m = self._metrics()
                    m["step"] = k
                    m["stable"] = bool(set(cfg.pinch_fingers).issubset(m["contact_fingers"])
                        and m["linear_speed"] <= cfg.reset_speed_tol
                        and m["angular_speed"] <= cfg.reset_ang_speed_tol
                        and m["penetration"] <= cfg.max_final_penetration
                        and np.all(np.abs(np.asarray(m["object_palm_pos"]) - cfg.workspace_center) <= cfg.workspace_half_extent)
                        and not m["foreign_contacts"] and not m["warnings"] and not m["dropped"])
                    trace.append(m)
                final = trace[-1]
                settled = sustained_settle_start(trace, cfg.sustained_steps)
                checks = {
                    "not sustainably at rest in designated pinch": settled is None,
                    "object_overlap": self._peak_pen > cfg.max_reset_penetration,
                    "excluded_cross_digit_intersection": self._excluded_step_peak > cfg.max_excluded_intersection,
                    "arm_drift": self._peak_arm_drift > cfg.reset_eef_tol,
                    "arm_angle_drift": self._peak_arm_angle_drift > cfg.reset_eef_angle_tol,
                    "foreign_contact": bool(self._foreign_contacts),
                    "simulation_warning": bool(final["warnings"]),
                    "drop": self._substep_dropped,
                }
                problems = [name for name, failed in checks.items() if failed]
                record = dict(attempt=attempt, seed=self.seed, candidate_id=cfg.candidate_id,
                    perturbation=translation.tolist(), rotation_perturbation=rotvec.tolist(),
                    hand_perturbation=hand_delta.tolist(), actual_initial_qpos=q.tolist(),
                    release_pos=release.tolist(), release_quat=quat.tolist(), release_palm_pos=offset.tolist(),
                    initial_penetration=initial_peak, sustained_settle_step=settled,
                    sustained_settle_seconds=None if settled is None else settled / self.control_freq,
                    trace=trace, problems=problems, passed=not problems,
                    excluded_cross_digit_audit=self._audit.summary(),
                    **{k: v for k, v in final.items() if k not in ("step", "stable")})
                attempts.append(record)
                self.last_reset = dict(record, attempts=attempts.copy())
                if not problems:
                    p, r = self.palm_pose()
                    pos, quat = self.scene.object_pose()
                    normal = face_normal_in_palm(quat, r)
                    self.task_state = self._make_task_tracker(normal, r.T @ (pos - p))
                    self._goal_palm_rotation = self._target_palm_rotation(r.T @ Rotation.from_quat(quat).as_matrix())
                    self._t = 0
                    self._audit.phase = "motion"
                    self._clear_measurements()
                    return self._build_observation(self.scene._get_observations(force_update=True))
            raise ResetError("coin-flip reset failed: " + "; ".join(problems))
        finally:
            self.scene.contact_observer = self._measure_contacts

    def step(self, action):
        if self.task_state is None:
            raise RuntimeError("a successful reset is required before step")
        if self._episode_done:
            raise RuntimeError("episode has terminated; reset before stepping again")
        result = super().step(action)
        self._episode_done = result[2]
        return result

    def _info(self, obs, robosuite_info):
        m = super()._info(obs, robosuite_info)
        _, palm_r = self.palm_pose()
        normal = face_normal_in_palm(m["object_quat"], palm_r)
        m.update(self.task_state.update(normal, m, self.t))
        return m

    def _reward(self, obs, info):
        return float(info["success"]) if self.config.reward_type == "sparse" else info["progress"]

    def _done(self, obs, info):
        return info["termination_reason"] != "running"
