"""Task definition, physical checks and success criteria.

CoinReorientTracker uses the same support and stability checks as the earlier
flip task. The directed goal is fixed from the settled start normal. These
classes can score measured states without starting MuJoCo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexcasa.envs.specs import CoinSpec, InHandSetupConfig

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FLIP_PRESET = _CONFIGS / "coin_flip_adjacent.json"
REORIENT_PRESET = _CONFIGS / "coin_reorient.json"


def _preset():
    return json.loads(FLIP_PRESET.read_text())


def face_normal_in_palm(object_quat, palm_rotation):
    """Coin +z expressed in the current palm frame; coin-axis spin is ignored."""
    return np.asarray(palm_rotation).T @ Rotation.from_quat(object_quat).as_matrix()[:, 2]


@dataclass(frozen=True)
class CoinFlipConfig(InHandSetupConfig):
    """The required 30 × 3 mm, 8 g, 180° task; perturbations are reset-only.

    ``rotation_jitter`` is an independently uniform palm-frame rotation-vector
    component bound in radians; ``hand_jitter`` perturbs initial joints in radians.
    Both are zero in the selected development configuration. Larger values are
    sensitivity experiments and must not be presumed to be validated starts.
    """
    coin: CoinSpec = field(default_factory=lambda: CoinSpec(**_preset()["coin"]))
    candidate_id: int = 555
    initial_qpos: tuple = field(default_factory=lambda: tuple(_preset()["initialization"]["qpos"]))
    hold_qpos: tuple = field(default_factory=lambda: tuple(_preset()["initialization"]["hold_qpos"]))
    initial_center: tuple = field(default_factory=lambda: tuple(_preset()["initialization"]["center"]))
    initial_quat: tuple = field(default_factory=lambda: tuple(_preset()["initialization"]["rotation"]))
    pinch_fingers: tuple = (2, 3)
    jitter: float = 0.00025
    rotation_jitter: float = 0.0
    hand_jitter: float = 0.0
    settle_steps: int = 60
    sustained_steps: int = 10
    horizon: int = 200
    hold_steps: int = 10
    rot_tol: float = np.pi / 9
    rest_lin_speed: float = 0.02
    rest_ang_speed: float = 0.5
    workspace_center: tuple = field(default_factory=lambda: tuple(_preset()["task_goal"]["workspace_center_palm_m"]))
    workspace_half_extent: tuple = (0.04, 0.04, 0.04)
    max_displacement: float = 0.04
    max_excluded_intersection: float = 0.0005
    reward_type: str = "dense"

    def __post_init__(self):
        super().__post_init__()
        if self.object != "coin" or not np.allclose(
                [self.coin.diameter, self.coin.thickness, self.coin.mass], [.03, .003, .008], rtol=0, atol=1e-12):
            raise ValueError("CoinFlipEnv requires the 30 mm × 3 mm, 8 g coin")
        if self.coin.collision_shape != "cylinder":
            raise ValueError("CoinFlipEnv requires the cylindrical coin collision shape")
        for name, length in (("initial_qpos", 20), ("hold_qpos", 20), ("initial_center", 3),
                             ("initial_quat", 4), ("workspace_center", 3), ("workspace_half_extent", 3)):
            values = np.asarray(getattr(self, name), float)
            if values.shape != (length,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must have {length} finite values")
        if not np.isclose(np.linalg.norm(self.initial_quat), 1., atol=1e-6):
            raise ValueError("initial_quat must be a unit xyzw quaternion")
        if min(self.workspace_half_extent) <= 0:
            raise ValueError("workspace_half_extent must be positive")
        if not self.pinch_fingers or any(f not in range(1, 6) for f in self.pinch_fingers):
            raise ValueError("pinch_fingers must identify supported digits 1–5")
        for name in ("rotation_jitter", "hand_jitter", "rot_tol", "rest_lin_speed", "rest_ang_speed",
                     "max_displacement", "max_excluded_intersection"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.hold_steps, int) or self.hold_steps < 10:
            raise ValueError("hold_steps must be an integer of at least 10 (0.5 s at 20 Hz)")
        if self.rot_tol > np.pi / 9 + 1e-12:
            raise ValueError("the required angular tolerance may not exceed 20 degrees")
        if self.reward_type not in ("dense", "sparse"):
            raise ValueError("reward_type must be dense or sparse")

    @classmethod
    def from_json(cls, path=FLIP_PRESET, **overrides):
        raw = json.loads(Path(path).read_text())
        if raw["task_goal"]["face_rotation_degrees"] != 180 or raw["protocol"]["control_frequency_hz"] != 20:
            raise ValueError("CoinFlipEnv requires a 180-degree target at 20 Hz")
        return cls._from_preset(raw, **overrides)

    @classmethod
    def _from_preset(cls, raw, **overrides):
        """Shared physical/reset fields; the public task loader validates its goal."""
        initial, protocol, goal, gates = (raw[k] for k in ("initialization", "protocol", "task_goal", "gates"))
        if protocol["control_frequency_hz"] != 20:
            raise ValueError("coin tasks require a 20 Hz control frequency")
        if protocol["home_pose"] != "HOME_QPOS_PALM_UP":
            raise ValueError("CoinFlipEnv JSON presets require HOME_QPOS_PALM_UP")
        if not np.isclose(protocol["physics_timestep_s"], .002, rtol=0., atol=1e-12):
            raise ValueError("CoinFlipEnv requires a 0.002 s physics timestep")
        values = dict(coin=CoinSpec(**raw["coin"]), candidate_id=initial["id"],
                      initial_qpos=tuple(initial["qpos"]), hold_qpos=tuple(initial["hold_qpos"]),
                      initial_center=tuple(initial["center"]), initial_quat=tuple(initial["rotation"]),
                      pinch_fingers=tuple(initial["pair"]), jitter=protocol["translation_jitter_m"],
                      settle_steps=protocol["settle_steps"], sustained_steps=protocol["sustained_steps"],
                      multiccd=protocol["multiccd"], horizon=goal["horizon_control_steps"],
                      hold_steps=goal["hold_steps"], rot_tol=np.radians(goal["angular_tolerance_degrees"]),
                      rest_lin_speed=goal["linear_speed_tolerance_m_s"],
                      rest_ang_speed=goal["angular_speed_tolerance_rad_s"],
                      workspace_center=tuple(goal["workspace_center_palm_m"]),
                      workspace_half_extent=tuple(goal["workspace_half_extent_m"]),
                      max_displacement=goal["max_displacement_from_settled_start_m"],
                      reset_speed_tol=gates["reset_linear_speed_m_s"],
                      reset_ang_speed_tol=gates["reset_angular_speed_rad_s"],
                      max_reset_penetration=gates["max_object_peak_overlap_m"],
                      max_final_penetration=gates["max_object_rest_overlap_m"],
                      max_excluded_intersection=gates["max_excluded_cross_digit_intersection_m"],
                      reset_eef_tol=gates["max_arm_drift_m"],
                      reset_eef_angle_tol=np.radians(gates["max_arm_angle_drift_degrees"]))
        values.update(overrides)
        return cls(**values)


class CoinFlipTracker:
    """Task history from measured states, independently testable without fake dynamics.

    Physics violations are latched for the whole episode. Contact loss alone is
    permitted; a subsequent supported, quiet endpoint can start a new hold.
    """
    def __init__(self, config, start_normal, start_center):
        self.config = config
        self.start_normal = np.array(start_normal, float, copy=True)
        self.start_normal /= np.linalg.norm(self.start_normal)
        self.target_normal = -self.start_normal
        self.start_center = np.array(start_center, float, copy=True)
        self.hold_count = self.max_hold_count = self.unsupported_steps = 0
        self.invalid_reasons = set()
        self.episode_peak_penetration = self.episode_peak_excluded_cross_digit_intersection = 0.
        self.max_face_rotation = 0.

    def update(self, normal, metrics, step):
        cfg, m = self.config, metrics
        normal = np.asarray(normal, float)
        normal = normal / np.linalg.norm(normal)
        angle = float(np.arccos(np.clip(normal @ self.target_normal, -1., 1.)))
        rotation = float(np.arccos(np.clip(normal @ self.start_normal, -1., 1.)))
        center = np.asarray(m["object_palm_pos"])
        supported = bool(m["palm_contact"] or m["contact_fingers"])
        at_rest = m["linear_speed"] <= cfg.rest_lin_speed and m["angular_speed"] <= cfg.rest_ang_speed
        workspace = bool(np.all(np.abs(center - cfg.workspace_center) <= cfg.workspace_half_extent))
        displacement = float(np.linalg.norm(center - self.start_center))
        self.episode_peak_penetration = max(self.episode_peak_penetration, m["peak_penetration"])
        self.episode_peak_excluded_cross_digit_intersection = max(
            self.episode_peak_excluded_cross_digit_intersection, m["excluded_cross_digit_intersection"])
        violations = {
            "object_overlap": m["peak_penetration"] > cfg.max_reset_penetration,
            "excluded_cross_digit_intersection": m["excluded_cross_digit_intersection"] > cfg.max_excluded_intersection,
            "arm_drift": m.get("peak_arm_drift", m["arm_drift"]) > cfg.reset_eef_tol,
            "arm_angle_drift": m.get("peak_arm_angle_drift", m["arm_angle_drift"]) > cfg.reset_eef_angle_tol,
            "foreign_contact": bool(m["foreign_contacts"]),
            "simulation_warning": bool(m["warnings"]),
            "nonfinite_state": not bool(np.all(np.isfinite(np.r_[normal, center, m["linear_speed"], m["angular_speed"]]))),
        }
        self.invalid_reasons.update(key for key, failed in violations.items() if failed)
        physical_valid = not self.invalid_reasons
        quiet_overlap = m["penetration"] <= cfg.max_final_penetration
        endpoint = (angle <= cfg.rot_tol and supported and at_rest and workspace
                    and displacement <= cfg.max_displacement and quiet_overlap
                    and physical_valid and not m["dropped"])
        self.hold_count = self.hold_count + 1 if endpoint else 0
        self.max_hold_count = max(self.max_hold_count, self.hold_count)
        self.max_face_rotation = max(self.max_face_rotation, rotation)
        self.unsupported_steps += int(not supported)
        success = self.hold_count >= cfg.hold_steps
        reason = "success" if success else "drop" if m["dropped"] else "timeout" if step >= cfg.horizon else "running"
        progress = float(.8 * rotation / np.pi + .2 * min(self.hold_count / cfg.hold_steps, 1.)) if physical_valid and not m["dropped"] else 0.
        return dict(angle_goal=angle, face_rotation=rotation, max_face_rotation=self.max_face_rotation,
                    target_normal=self.target_normal.tolist(), face_normal=normal.tolist(),
                    supported=supported, at_rest=bool(at_rest), in_workspace=workspace,
                    displacement=displacement, endpoint_valid=bool(endpoint),
                    hold_count=self.hold_count, max_hold_count=self.max_hold_count,
                    unsupported_steps=self.unsupported_steps, success=bool(success), progress=progress,
                    physical_valid=physical_valid, invalid_reasons=sorted(self.invalid_reasons),
                    episode_peak_penetration=self.episode_peak_penetration,
                    episode_peak_excluded_cross_digit_intersection=self.episode_peak_excluded_cross_digit_intersection,
                    termination_reason=reason)


TASK_NAME = "thin_coin_60_degree_reorient"
GOAL_AXIS_HINT = (-1.0, 0.0, -0.3)


def projected_goal_axis(start_normal, axis_hint=GOAL_AXIS_HINT):
    """Unit right-hand rotation axis in the starting normal's tangent plane."""
    normal = np.asarray(start_normal, dtype=float)
    hint = np.asarray(axis_hint, dtype=float)
    if (normal.shape != (3,) or hint.shape != (3,)
            or not np.all(np.isfinite(np.r_[normal, hint]))
            or np.linalg.norm(normal) <= 1e-12):
        raise ValueError("goal construction requires finite 3-vectors and a nonzero normal")
    normal = normal / np.linalg.norm(normal)
    axis = hint - float(hint @ normal) * normal
    magnitude = np.linalg.norm(axis)
    if magnitude <= 1e-12:
        raise ValueError("goal axis hint is parallel to the settled face normal")
    return axis / magnitude


@dataclass(frozen=True)
class CoinReorientConfig(CoinFlipConfig):
    """Frozen 60-degree/5-degree/10-step/120-step task, using candidate 555."""

    goal_rotation_degrees: float = 60.0
    goal_axis_hint: tuple = GOAL_AXIS_HINT
    rot_tol: float = np.radians(5.0)
    hold_steps: int = 10
    horizon: int = 120

    def __post_init__(self):
        super().__post_init__()
        if not np.isclose(self.goal_rotation_degrees, 60.0, rtol=0., atol=1e-12):
            raise ValueError("CoinReorientEnv requires a fixed +60-degree directed target")
        hint = np.asarray(self.goal_axis_hint, dtype=float)
        if hint.shape != (3,) or not np.allclose(hint, GOAL_AXIS_HINT, rtol=0., atol=1e-12):
            raise ValueError("CoinReorientEnv requires the fixed palm axis hint (-1, 0, -0.3)")
        if not np.isclose(self.rot_tol, np.radians(5.), rtol=0., atol=1e-12):
            raise ValueError("CoinReorientEnv requires a fixed 5-degree angular tolerance")
        if self.hold_steps != 10 or self.horizon != 120:
            raise ValueError("CoinReorientEnv requires a 10-step hold and 120-step horizon")

    @classmethod
    def from_json(cls, path=REORIENT_PRESET, **overrides):
        raw = json.loads(Path(path).read_text())
        if raw.get("task") != TASK_NAME:
            raise ValueError(f"CoinReorientEnv requires task {TASK_NAME!r}")
        goal = raw["task_goal"]
        if goal.get("goal_construction") != "project_axis_hint_into_settled_normal_tangent_plane":
            raise ValueError("CoinReorientEnv requires the fixed directed goal construction")
        values = dict(goal_rotation_degrees=goal["face_rotation_degrees"],
                      goal_axis_hint=tuple(goal["axis_hint_palm"]))
        values.update(overrides)
        return cls._from_preset(raw, **values)


class CoinReorientTracker(CoinFlipTracker):
    """Directed target error plus the same support, rest and validity history."""

    def __init__(self, config, start_normal, start_center):
        axis = projected_goal_axis(start_normal, config.goal_axis_hint)
        super().__init__(config, start_normal, start_center)
        self.goal_axis = axis
        self.goal_angle = np.radians(config.goal_rotation_degrees)
        self.target_normal = Rotation.from_rotvec(axis * self.goal_angle).apply(self.start_normal)

    def update(self, normal, metrics, step):
        result = super().update(normal, metrics, step)
        # Reward improvement from the initial goal error, not angle swept from
        # the starting face. Wrong-direction turns and overshoot are penalized.
        improvement = float(np.clip(1. - result["angle_goal"] / self.goal_angle, 0., 1.))
        result["progress"] = (.8 * improvement + .2 * min(self.hold_count / self.config.hold_steps, 1.)
                              if result["physical_valid"] and not metrics["dropped"] else 0.)
        result.update(task=TASK_NAME, goal_rotation_degrees=self.config.goal_rotation_degrees,
                      goal_axis_palm=self.goal_axis.tolist(), goal_error_improvement=improvement)
        return result
