"""Palm-up initialisation, actuator control and physics-rate measurements."""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.controllers import load_composite_controller_config

import dexcasa.models.wuji_hand  # noqa: F401  (register WujiHand with robosuite)
from dexcasa.envs.base import DexCasaEnv
from dexcasa.envs.pick_place import ResetError
from dexcasa.envs.pick_place_scene import PickPlaceTableScene
from dexcasa.envs.specs import InHandSetupConfig
from dexcasa.interfaces import Action


def mujoco_warning_counts(env) -> dict[str, int]:
    """Nonzero MuJoCo warning counters (mjData.warning) since the last reset."""
    data = env.sim.data._data
    out = {}
    for i in range(mujoco.mjtWarning.mjNWARNING):
        n = int(data.warning[i].number)
        if n:
            out[mujoco.mjtWarning(i).name] = n
    return out


class _MeasuredScene(PickPlaceTableScene):
    """Observe contacts after forward/step1 and before integration at every 2 ms step."""
    contact_observer = None

    def _pre_action(self, action, policy_step=False):
        if self.contact_observer is not None:
            self.contact_observer()
        super()._pre_action(action, policy_step=policy_step)


def sustained_settle_start(trace, required):
    """First step of the final uninterrupted stable suffix, if long enough.

    This differs deliberately from the first instantaneous speed threshold crossing.
    A transient five-step rest followed by motion is not sustained settling.
    """
    start = len(trace)
    while start > 0 and trace[start - 1]["stable"]:
        start -= 1
    return start + 1 if len(trace) - start >= required else None


class InHandSetupEnv(DexCasaEnv):
    object_names = ("in_hand_object",)

    def __init__(self, config=None, camera_names=(), image_size=(480, 640), control_freq=20,
                 seed=None, offscreen_render=None):
        self.config = config or InHandSetupConfig.supported_puck()
        self._rng = np.random.default_rng(seed)
        self.last_reset = {}
        self._home_pos = self._home_rot = None
        super().__init__(camera_names=camera_names, image_size=image_size,
                         control_freq=control_freq, seed=seed, offscreen_render=offscreen_render)
        self._robot.init_qpos = np.asarray(self.config.home_qpos, float)
        self._hand_rest = self.hand.qpos_from_fractions(self.config.hand_rest_fingers,
                                                       self.config.hand_rest_thumb)
        self._clear_measurements()
        self.scene.contact_observer = self._measure_contacts

    def _make_robosuite_env(self):
        cfg = self.config
        return _MeasuredScene(
            robots="UR5e", gripper_types="WujiHand",
            controller_configs=load_composite_controller_config(controller=None, robot="UR5e"),
            object_spec=cfg.object, object_name=self.object_names[0],
            object_kwargs={"coin": cfg.coin} if cfg.object == "coin" else {"block": cfg.block},
            show_goal_marker=False, enable_multiccd=cfg.multiccd,
            initialization_noise=None, hard_reset=False, has_renderer=False,
            ignore_done=True, horizon=10000, control_freq=self.control_freq, seed=self.seed,
            **self.robosuite_camera_kwargs())

    @property
    def scene(self):
        return self._env

    @property
    def hand_rest_qpos(self):
        return self._hand_rest.copy()

    def palm_pose(self):
        return self.scene.palm_pose()

    def object_in_palm_frame(self, pos):
        p, r = self.palm_pose()
        return r.T @ (np.asarray(pos) - p)

    def hold_action(self, hand_qpos=None):
        """Use OSC to servo the fixed reset pose; zero deltas alone allow accumulated drift."""
        arm = np.zeros(6)
        if self._home_pos is not None:
            ctrl = self._robot.part_controllers[self.arm_name]
            rot = self.sim.data.site_xmat[self.scene.grip_site_id].reshape(3, 3)
            dp = self._home_pos - self.scene.grip_site_pos()
            dr = Rotation.from_matrix(self._home_rot @ rot.T).as_rotvec()
            if ctrl.input_ref_frame == "base":
                base = np.asarray(ctrl.origin_ori)
                dp, dr = base.T @ dp, base.T @ dr
            scale = self.action_spec.arm_output_max
            arm = np.clip(np.r_[dp, dr], -scale, scale)
        return Action.from_physical(self.action_spec, arm,
                                    self._hand_rest if hand_qpos is None else hand_qpos)

    def _clear_measurements(self):
        self._peak_pen = 0.0
        self._peak_palm_pen = 0.0
        self._samples = 0
        self._contact_fingers = set()
        self._worst_pair = None
        self._effective_contacts = {}

    def _measure_contacts(self):
        self._samples += 1
        obj = set(self.scene.object_geom_ids)
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            g1, g2, distance = contact.geom1, contact.geom2, contact.dist
            if g1 not in obj and g2 not in obj:
                continue
            other = g2 if g1 in obj else g1
            name = self.sim.model.geom_id2name(other)
            if distance < 0:
                self._effective_contacts[name] = dict(solref=contact.solref.tolist(), solimp=contact.solimp.tolist(), friction=contact.friction.tolist())
                if -distance > self._peak_pen:
                    self._peak_pen, self._worst_pair = float(-distance), name
                if "palm" in name:
                    self._peak_palm_pen = max(self._peak_palm_pen, float(-distance))
                for finger in range(1, 6):
                    if f"finger{finger}_" in name:
                        self._contact_fingers.add(finger)

    def _metrics(self):
        pos, quat = self.scene.object_pose()
        palm_pos, palm_rot = self.palm_pose()
        local = palm_rot.T @ (pos - palm_pos)
        lin, ang = self.scene.object_velocity()
        rot = self.sim.data.site_xmat[self.scene.grip_site_id].reshape(3, 3)
        tilt = np.arccos(np.clip(abs(Rotation.from_quat(quat).as_matrix()[2, 2]), 0, 1))
        return dict(object_pos=pos.tolist(), object_quat=quat.tolist(), object_palm_pos=local.tolist(),
                    linear_speed=lin, angular_speed=ang, tilt=float(tilt),
                    palm_contact=bool(self.scene.object_palm_contact()),
                    contact_fingers=list(self.scene.object_contact_fingers()),
                    penetration=self.scene.object_max_penetration(),
                    peak_penetration=self._peak_pen, peak_palm_penetration=self._peak_palm_pen,
                    peak_contact_geom=self._worst_pair, contact_samples=self._samples,
                    effective_contacts=dict(self._effective_contacts),
                    substep_contact_fingers=sorted(self._contact_fingers),
                    arm_drift=float(np.linalg.norm(self.scene.grip_site_pos() - self._home_pos)),
                    arm_angle_drift=float(Rotation.from_matrix(self._home_rot @ rot.T).magnitude()),
                    dropped=bool(pos[2] < palm_pos[2] - self.config.drop_depth),
                    warnings=mujoco_warning_counts(self.scene))

    def _place_above_surface(self, nominal, quat):
        """Locate the actual palm collision surface, preserving world horizontal position.

        The palm is not a plane. A fixed local offset can intersect it after yaw/jitter.
        This bounded reset-only search positions a free object; it never moves an object
        during a rollout. Failure to bracket the surface is an explicit reset failure.
        """
        def distance(height):
            pos = nominal + np.array([0., 0., height])
            self.scene.set_object_pose(pos, quat)
            self.sim.forward()
            return min(mujoco.mj_geomDistance(self.sim.model._model, self.sim.data._data,
                                             palm, obj, .1, None)
                       for palm in self.scene.palm_geom_ids for obj in self.scene.object_geom_ids)
        lo, hi = -.03, .03
        clearance = self.config.placement_clearance
        if not distance(lo) <= clearance <= distance(hi):
            raise ResetError("cannot bracket the palm collision surface within 3 cm")
        for _ in range(18):
            mid = (lo + hi) / 2
            if distance(mid) < clearance:
                lo = mid
            else:
                hi = mid
        return nominal + np.array([0., 0., hi])

    def reset(self, *, seed=None):
        self._t = 0
        self.last_reset = {}
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.seed = seed
        cfg = self.config
        attempts = []
        self.scene.contact_observer = None
        try:
            for attempt in range(1, cfg.max_reset_attempts + 1):
                self.scene.reset()
                self._t = 0
                self.scene.set_hand_qpos(self._hand_rest)
                self.sim.forward()
                self._home_pos = self.scene.grip_site_pos().copy()
                self._home_rot = self.sim.data.site_xmat[self.scene.grip_site_id].reshape(3, 3).copy()
                palm_pos, palm_rot = self.palm_pose()
                offset = np.array(cfg.palm_surface_point, float)
                offset[0] += self.scene.object_info.resting_height + cfg.placement_clearance
                offset[1:] += self._rng.uniform(-cfg.jitter, cfg.jitter, 2)
                release = palm_pos + palm_rot @ offset
                yaw = self._rng.uniform(*cfg.yaw_range)
                face = bool(cfg.random_face and self._rng.random() < .5)
                rotation = Rotation.from_euler("z", yaw)
                if face:
                    rotation = Rotation.from_euler("x", np.pi) * rotation
                if cfg.surface_placement:
                    try:
                        release = self._place_above_surface(release, rotation.as_quat())
                    except ResetError as exc:
                        problems = [str(exc)]
                        record = dict(attempt=attempt, seed=self.seed, phase="placement", problems=problems,
                                      release_pos=release.tolist(), release_quat=rotation.as_quat().tolist(),
                                      release_palm_pos=offset.tolist(), trace=[], contact_samples=0,
                                      first_speed_step=None, sustained_settle_step=None,
                                      sustained_settle_seconds=None, peak_penetration=None,
                                      penetration=None, max_slide=None)
                        attempts.append(record)
                        self.last_reset = dict(record, attempts=attempts.copy(), passed=False)
                        continue
                    offset = palm_rot.T @ (release - palm_pos)
                self.scene.set_object_pose(release, rotation.as_quat())
                self.sim.forward()
                self._clear_measurements()
                self.scene.contact_observer = self._measure_contacts
                self._measure_contacts()  # include initial placement overlap
                initial_penetration = self._peak_pen
                trace = []
                first_speed = None
                for k in range(1, cfg.settle_steps + 1):
                    self.scene.step(self.hold_action().to_flat())
                    self.sim.forward()
                    self._measure_contacts()
                    m = self._metrics()
                    speed_ok = m["linear_speed"] <= cfg.reset_speed_tol and m["angular_speed"] <= cfg.reset_ang_speed_tol
                    if first_speed is None and speed_ok:
                        first_speed = k
                    m["stable"] = bool(speed_ok and m["palm_contact"] and m["tilt"] <= cfg.reset_tilt_tol
                                       and m["penetration"] <= cfg.max_final_penetration)
                    m["step"] = k
                    m["slide"] = float(np.linalg.norm((np.asarray(m["object_palm_pos"]) - offset)[1:]))
                    trace.append(m)
                obs = self._build_observation(self.scene._get_observations(force_update=True))
                final = trace[-1]
                settled = sustained_settle_start(trace, cfg.sustained_steps)
                hand_error = float(np.max(np.abs(obs.hand_qpos - self._hand_rest)))
                problems = []
                gates = {
                    "not sustainably at rest on palm": settled is None,
                    "excess peak penetration": self._peak_pen > cfg.max_reset_penetration,
                    "excess final penetration": final["penetration"] > cfg.max_final_penetration,
                    "excess sliding": max(m["slide"] for m in trace) > cfg.reset_slide_tol,
                    "excess tilt": final["tilt"] > cfg.reset_tilt_tol,
                    "hand off rest pose": hand_error > cfg.reset_hand_tol,
                    "arm drift": final["arm_drift"] > cfg.reset_eef_tol,
                    "arm angle drift": final["arm_angle_drift"] > cfg.reset_eef_angle_tol,
                    "simulation warning": bool(final["warnings"]),
                }
                problems.extend(key for key, failed in gates.items() if failed)
                record = dict(attempt=attempt, seed=self.seed, initial_penetration=initial_penetration,
                              release_pos=release.tolist(),
                              release_quat=rotation.as_quat().tolist(), release_palm_pos=offset.tolist(),
                              first_speed_step=first_speed, sustained_settle_step=settled,
                              sustained_settle_seconds=None if settled is None else settled / self.control_freq,
                              hand_error=hand_error, slide=final["slide"],
                              max_slide=max(m["slide"] for m in trace), problems=problems,
                              trace=trace, **{k: v for k, v in final.items() if k not in ("slide", "step", "stable")})
                attempts.append(record)
                self.last_reset = dict(record, attempts=attempts.copy(), passed=not problems)
                self.scene.contact_observer = None
                if not problems:
                    self._t = 0
                    return obs
            raise ResetError("in-hand reset failed: " + "; ".join(problems))
        finally:
            self.scene.contact_observer = self._measure_contacts

    def step(self, action):
        self._clear_measurements()
        _, reward, done, info = super().step(action)
        obs = self._build_observation(self.scene._get_observations(force_update=True))
        return obs, reward, done, info

    def _info(self, obs, robosuite_info):
        self.sim.forward()
        self._measure_contacts()
        return self._metrics()

    def _done(self, obs, info):
        return bool(info["dropped"] or self.t >= self.config.horizon)
