"""Observation and action interfaces for dexcasa.

These dataclasses define shapes, units and coordinate frames shared by the
simulator and controllers.

* Quaternions are **xyzw** (SciPy / robosuite order), unit norm.
* Positions are metres in the MuJoCo **world frame** unless stated otherwise.
* Joint angles are radians, velocities rad/s, in the joint order given by the spec.
* Images are ``(H, W, 3)`` uint8 RGB, row 0 at the **top** of the image.
* Actions are normalized to ``[-1, 1]``; the spec carries the mapping to physical units.
* Goal-conditioned tasks expose their goal poses as ``goal_pos`` / ``goal_quat`` (one row per
  ``ObservationSpec.goal_names`` entry); other envs leave them empty.

Both ``Observation`` and ``Action`` serialize to flat float64 arrays (``to_flat`` /
``from_flat``) and to dicts of numpy arrays (``to_dict`` / ``from_dict``) for logging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

QUAT_ORDER = "xyzw"


class SpecError(ValueError):
    """An observation or action does not match its spec."""


class ActionRangeError(SpecError):
    """An action component lies outside the normalized [-1, 1] range."""


@dataclass(frozen=True)
class FieldSpec:
    """Description of one array field."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    units: str
    frame: str
    description: str

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def check(self, value: np.ndarray, owner: str) -> None:
        value = np.asarray(value)
        if tuple(value.shape) != self.shape:
            raise SpecError(f"{owner}.{self.name}: expected shape {self.shape}, got {tuple(value.shape)}")
        if np.dtype(value.dtype) != np.dtype(self.dtype):
            raise SpecError(f"{owner}.{self.name}: expected dtype {self.dtype}, got {value.dtype}")
        if np.issubdtype(value.dtype, np.floating) and not np.all(np.isfinite(value)):
            raise SpecError(f"{owner}.{self.name}: contains non-finite values")


def _table(fields: Iterable[FieldSpec], title: str) -> str:
    rows = [(f.name, "x".join(map(str, f.shape)) if f.shape else "scalar", f.dtype, f.units, f.frame, f.description)
            for f in fields]
    header = ("field", "shape", "dtype", "units", "frame", "description")
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(6)]
    fmt = "  ".join("{:<%d}" % w for w in widths)
    lines = [title, fmt.format(*header), fmt.format(*("-" * w for w in widths))]
    lines += [fmt.format(*r) for r in rows]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------------------------

# EgoDex / DexWM keypoint ordering (21 per hand). dexcasa maps Wuji bodies onto it as:
# wrist = palm_link origin; per finger: link2 origin (knuckle), link3 origin (intermediateBase),
# link4 origin (intermediateTip), finger tip site (tip). finger1 = thumb ... finger5 = little.
KEYPOINT_NAMES: tuple[str, ...] = ("wrist",) + tuple(
    f"{finger}_{part}"
    for finger in ("thumb", "index", "middle", "ring", "little")
    for part in ("knuckle", "intermediate_base", "intermediate_tip", "tip")
)
FINGERTIP_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")


@dataclass(frozen=True)
class ObservationSpec:
    """Shapes and semantics of :class:`Observation`. Low-dim fields are flattened in the
    order of :attr:`low_dim_fields`; images are kept separate (never part of ``to_flat``)."""

    arm_dof: int = 6
    hand_dof: int = 20
    object_names: tuple[str, ...] = ()
    #: goal-conditioned tasks: one goal pose per entry (the name of the object the goal is for).
    goal_names: tuple[str, ...] = ()
    camera_names: tuple[str, ...] = ()
    image_height: int = 240
    image_width: int = 320
    arm_joint_names: tuple[str, ...] = ()
    hand_joint_names: tuple[str, ...] = ()
    n_fingertips: int = 5
    n_keypoints: int = 21

    @property
    def n_objects(self) -> int:
        return len(self.object_names)

    @property
    def n_goals(self) -> int:
        return len(self.goal_names)

    @property
    def low_dim_fields(self) -> tuple[FieldSpec, ...]:
        objs = ", ".join(self.object_names) or "none"
        goals = ", ".join(self.goal_names) or "none"
        return (
            FieldSpec("arm_qpos", (self.arm_dof,), "float64", "rad", "joint", "arm joint positions"),
            FieldSpec("arm_qvel", (self.arm_dof,), "float64", "rad/s", "joint", "arm joint velocities"),
            FieldSpec("hand_qpos", (self.hand_dof,), "float64", "rad", "joint", "hand joint positions (Wuji order: finger1..5 x joint1..4, finger1 = thumb)"),
            FieldSpec("hand_qvel", (self.hand_dof,), "float64", "rad/s", "joint", "hand joint velocities"),
            FieldSpec("eef_pos", (3,), "float64", "m", "world", "end-effector position = robosuite grip_site (palm grasp centre)"),
            FieldSpec("eef_quat", (4,), "float64", "unit quat " + QUAT_ORDER, "world", "end-effector orientation (grip_site frame)"),
            FieldSpec("fingertip_pos", (self.n_fingertips, 3), "float64", "m", "world", "fingertip apex positions, thumb, index, middle, ring, little"),
            FieldSpec("hand_keypoints", (self.n_keypoints, 3), "float64", "m", "world", "21 EgoDex/DexWM-ordered hand keypoints (see KEYPOINT_NAMES)"),
            FieldSpec("object_pos", (self.n_objects, 3), "float64", "m", "world", f"object positions ({objs})"),
            FieldSpec("object_quat", (self.n_objects, 4), "float64", "unit quat " + QUAT_ORDER, "world", f"object orientations ({objs})"),
            FieldSpec("goal_pos", (self.n_goals, 3), "float64", "m", "world", f"goal positions ({goals}); task-defined: fixed world positions for pick-place, current world transform of palm-relative targets for coin flip"),
            FieldSpec("goal_quat", (self.n_goals, 4), "float64", "unit quat " + QUAT_ORDER, "world", f"goal orientations ({goals})"),
        )

    @property
    def image_fields(self) -> tuple[FieldSpec, ...]:
        return tuple(
            FieldSpec(f"image/{cam}", (self.image_height, self.image_width, 3), "uint8", "0-255 RGB", f"camera '{cam}'",
                      "rendered RGB, row 0 = top")
            for cam in self.camera_names
        )

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return self.low_dim_fields + self.image_fields

    @property
    def flat_dim(self) -> int:
        return sum(f.size for f in self.low_dim_fields)

    def table(self) -> str:
        return _table(self.fields, f"ObservationSpec (flat low-dim size {self.flat_dim})")


@dataclass
class Observation:
    """One environment observation. See :class:`ObservationSpec` for field semantics."""

    arm_qpos: np.ndarray
    arm_qvel: np.ndarray
    hand_qpos: np.ndarray
    hand_qvel: np.ndarray
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    fingertip_pos: np.ndarray
    hand_keypoints: np.ndarray
    object_pos: np.ndarray
    object_quat: np.ndarray
    # Goal poses (goal-conditioned tasks). Empty ``(0, 3)`` / ``(0, 4)`` when the env has no
    # goals, so envs and logs written before goals existed keep their layout.
    goal_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    goal_quat: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    images: dict[str, np.ndarray] = field(default_factory=dict)

    LOW_DIM_KEYS = ("arm_qpos", "arm_qvel", "hand_qpos", "hand_qvel", "eef_pos", "eef_quat",
                    "fingertip_pos", "hand_keypoints", "object_pos", "object_quat", "goal_pos", "goal_quat")
    #: keys that may be absent from a dict (older records); they default to empty arrays
    OPTIONAL_KEYS = ("goal_pos", "goal_quat")

    def validate(self, spec: ObservationSpec) -> "Observation":
        for f in spec.low_dim_fields:
            f.check(getattr(self, f.name), "Observation")
        expected = set(spec.camera_names)
        if set(self.images) != expected:
            raise SpecError(f"Observation.images: expected cameras {sorted(expected)}, got {sorted(self.images)}")
        for f in spec.image_fields:
            f.check(self.images[f.name.split("/", 1)[1]], "Observation")
        return self

    def to_flat(self) -> np.ndarray:
        """Low-dim fields concatenated in spec order (images excluded), float64."""
        return np.concatenate([np.asarray(getattr(self, k), dtype=np.float64).ravel() for k in self.LOW_DIM_KEYS])

    @classmethod
    def from_flat(cls, spec: ObservationSpec, flat: np.ndarray, images: Mapping[str, np.ndarray] | None = None) -> "Observation":
        flat = np.asarray(flat, dtype=np.float64).ravel()
        if flat.shape[0] != spec.flat_dim:
            raise SpecError(f"Observation.from_flat: expected {spec.flat_dim} values, got {flat.shape[0]}")
        kwargs, i = {}, 0
        for f in spec.low_dim_fields:
            kwargs[f.name] = flat[i:i + f.size].reshape(f.shape)
            i += f.size
        return cls(**kwargs, images=dict(images or {}))

    def to_dict(self) -> dict[str, np.ndarray]:
        """Field name -> array; images under ``image/<camera>``."""
        d = {k: np.asarray(getattr(self, k)) for k in self.LOW_DIM_KEYS}
        d.update({f"image/{cam}": img for cam, img in self.images.items()})
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, np.ndarray]) -> "Observation":
        images = {k.split("/", 1)[1]: np.asarray(v) for k, v in d.items() if k.startswith("image/")}
        low = {k: np.asarray(d[k], dtype=np.float64) for k in cls.LOW_DIM_KEYS if k in d or k not in cls.OPTIONAL_KEYS}
        return cls(**low, images=images)


# ----------------------------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionSpec:
    """Layout and physical mapping of :class:`Action`.

    Flat layout: ``[arm (arm_dim) | hand (hand_dim)]``, every entry in ``[-1, 1]``.

    * ``arm``: robosuite OSC_POSE **delta** command in the robot base frame, applied once per
      control step (``1/control_freq`` s). ``+1`` maps to ``arm_output_max``,
      ``-1`` to ``arm_output_min``: metres for indices 0-2 (dx, dy, dz) and radians of
      axis-angle rotation for indices 3-5.
    * ``hand``: absolute joint-position targets for the 20 Wuji actuators. ``-1`` maps to
      ``hand_ctrl_min`` and ``+1`` to ``hand_ctrl_max`` (radians, per joint), linearly.
    """

    arm_dim: int = 6
    hand_dim: int = 20
    arm_output_min: np.ndarray = field(default_factory=lambda: np.array([-0.05] * 3 + [-0.5] * 3))
    arm_output_max: np.ndarray = field(default_factory=lambda: np.array([0.05] * 3 + [0.5] * 3))
    hand_ctrl_min: np.ndarray = field(default_factory=lambda: -np.ones(20))
    hand_ctrl_max: np.ndarray = field(default_factory=lambda: np.ones(20))
    hand_joint_names: tuple[str, ...] = ()
    control_freq: float = 20.0
    low: float = -1.0
    high: float = 1.0

    def __post_init__(self):
        for name, dim in (("arm_output_min", self.arm_dim), ("arm_output_max", self.arm_dim),
                          ("hand_ctrl_min", self.hand_dim), ("hand_ctrl_max", self.hand_dim)):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != (dim,):
                raise SpecError(f"ActionSpec.{name}: expected shape ({dim},), got {arr.shape}")
            object.__setattr__(self, name, arr)

    @property
    def dim(self) -> int:
        return self.arm_dim + self.hand_dim

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return (
            FieldSpec("arm", (self.arm_dim,), "float64", "normalized [-1, 1]", "robot base",
                      "OSC_POSE delta per control step: +-1 -> +-(%s m, %s rad)" % (
                          self.arm_output_max[0], self.arm_output_max[3])),
            FieldSpec("hand", (self.hand_dim,), "float64", "normalized [-1, 1]", "joint",
                      "absolute joint-position targets; -1/+1 -> hand_ctrl_min/max (rad)"),
        )

    def table(self) -> str:
        lines = [_table(self.fields, f"ActionSpec (flat size {self.dim}, control {self.control_freq:g} Hz)")]
        if len(self.hand_joint_names) == self.hand_dim:
            lines.append("hand joint -> ctrl range (rad):")
            for n, lo, hi in zip(self.hand_joint_names, self.hand_ctrl_min, self.hand_ctrl_max):
                lines.append(f"  {n:<36s} [{lo:+.3f}, {hi:+.3f}]")
        return "\n".join(lines)

    # physical <-> normalized
    def arm_to_physical(self, arm: np.ndarray) -> np.ndarray:
        """Normalized arm action -> (m, m, m, rad, rad, rad) delta for one control step."""
        a = np.asarray(arm, dtype=np.float64)
        return self.arm_output_min + (a - self.low) / (self.high - self.low) * (self.arm_output_max - self.arm_output_min)

    def arm_from_physical(self, delta: np.ndarray) -> np.ndarray:
        d = np.asarray(delta, dtype=np.float64)
        return self.low + (d - self.arm_output_min) / (self.arm_output_max - self.arm_output_min) * (self.high - self.low)

    def hand_to_qpos(self, hand: np.ndarray) -> np.ndarray:
        """Normalized hand action -> joint-position targets (rad)."""
        a = np.asarray(hand, dtype=np.float64)
        return self.hand_ctrl_min + (a - self.low) / (self.high - self.low) * (self.hand_ctrl_max - self.hand_ctrl_min)

    def hand_from_qpos(self, qpos: np.ndarray) -> np.ndarray:
        q = np.asarray(qpos, dtype=np.float64)
        return self.low + (q - self.hand_ctrl_min) / (self.hand_ctrl_max - self.hand_ctrl_min) * (self.high - self.low)


@dataclass
class Action:
    """One robot command: normalized ``arm`` (OSC pose delta) and ``hand`` (joint targets)."""

    arm: np.ndarray
    hand: np.ndarray

    def __post_init__(self):
        self.arm = np.asarray(self.arm, dtype=np.float64)
        self.hand = np.asarray(self.hand, dtype=np.float64)

    @classmethod
    def zeros(cls, spec: ActionSpec) -> "Action":
        """Arm holds still; hand targets the midpoint of every joint's ctrl range."""
        return cls(np.zeros(spec.arm_dim), np.zeros(spec.hand_dim))

    @classmethod
    def from_physical(cls, spec: ActionSpec, arm_delta: np.ndarray, hand_qpos: np.ndarray) -> "Action":
        """Build from an arm delta (m / rad, one control step) and hand joint targets (rad)."""
        return cls(spec.arm_from_physical(arm_delta), spec.hand_from_qpos(hand_qpos))

    def to_physical(self, spec: ActionSpec) -> tuple[np.ndarray, np.ndarray]:
        return spec.arm_to_physical(self.arm), spec.hand_to_qpos(self.hand)

    def validate(self, spec: ActionSpec) -> "Action":
        for name, arr, dim in (("arm", self.arm, spec.arm_dim), ("hand", self.hand, spec.hand_dim)):
            if arr.shape != (dim,):
                raise SpecError(f"Action.{name}: expected shape ({dim},), got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise SpecError(f"Action.{name}: contains non-finite values")
            bad = np.flatnonzero((arr < spec.low) | (arr > spec.high))
            if bad.size:
                detail = ", ".join(f"[{i}]={arr[i]:+.3f}" for i in bad[:8]) + (" ..." if bad.size > 8 else "")
                raise ActionRangeError(
                    f"Action.{name} has {bad.size} value(s) outside [{spec.low:g}, {spec.high:g}]: {detail}. "
                    f"Use Action.clip(spec) or ActionSpec.*_from_physical to build in-range actions."
                )
        return self

    def clip(self, spec: ActionSpec) -> "Action":
        return Action(np.clip(self.arm, spec.low, spec.high), np.clip(self.hand, spec.low, spec.high))

    def to_flat(self) -> np.ndarray:
        return np.concatenate([self.arm, self.hand]).astype(np.float64)

    @classmethod
    def from_flat(cls, spec: ActionSpec, flat: np.ndarray) -> "Action":
        flat = np.asarray(flat, dtype=np.float64).ravel()
        if flat.shape[0] != spec.dim:
            raise SpecError(f"Action.from_flat: expected {spec.dim} values, got {flat.shape[0]}")
        return cls(flat[: spec.arm_dim], flat[spec.arm_dim:])

    def to_dict(self) -> dict[str, np.ndarray]:
        return {"arm": self.arm.copy(), "hand": self.hand.copy()}

    @classmethod
    def from_dict(cls, d: Mapping[str, np.ndarray]) -> "Action":
        return cls(d["arm"], d["hand"])
