"""Rotation helpers shared by tasks and policies. Quaternions use xyzw order.
MuJoCo's wxyz is converted at the boundary with
:func:`xyzw_to_wxyz` / :func:`wxyz_to_xyzw`.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np
from scipy.spatial.transform import Rotation

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------- conversions
def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1)


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def quat_to_mat(q_xyzw: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(np.asarray(q_xyzw, dtype=np.float64)).as_matrix()


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(mat, dtype=np.float64)).as_quat()


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Rotation about the world z axis by ``yaw`` rad, as an xyzw quaternion."""
    return Rotation.from_rotvec([0.0, 0.0, float(yaw)]).as_quat()


def yaw_of(q_xyzw: np.ndarray) -> float:
    """Heading of the body x axis in the world xy plane, in (-pi, pi]."""
    m = quat_to_mat(q_xyzw)
    return float(np.arctan2(m[1, 0], m[0, 0]))


# ---------------------------------------------------------------------------- angles
def wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return float(-((-a + np.pi) % TWO_PI - np.pi))


def fold_angle(a: float, period: float) -> float:
    """Fold ``a`` into (-period/2, period/2] (e.g. ``period = pi/2`` for a cube's yaw)."""
    return float(-((-a + period / 2.0) % period - period / 2.0))


def rotate_about_world_z(q_xyzw: np.ndarray, dyaw: float) -> np.ndarray:
    """Apply a world-frame rotation of ``dyaw`` rad about z to orientation ``q``."""
    return (Rotation.from_rotvec([0.0, 0.0, float(dyaw)]) * Rotation.from_quat(q_xyzw)).as_quat()


def rotate_about_world_axis(q_xyzw: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return (Rotation.from_rotvec(axis * float(angle)) * Rotation.from_quat(q_xyzw)).as_quat()


def rotvec_between(q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector taking orientation ``q_from`` to ``q_to``
    (``R_to = R(rotvec) @ R_from``). This is the delta an OSC_POSE rotation command expects."""
    return (Rotation.from_quat(q_to) * Rotation.from_quat(q_from).inv()).as_rotvec()


def angle_between(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Geodesic angle (rad, in [0, pi]) between two orientations."""
    return float(np.linalg.norm(rotvec_between(q_a, q_b)))


# ---------------------------------------------------------------------------- symmetries
@functools.lru_cache(maxsize=None)
def cube_symmetry_group() -> Rotation:
    """The 24 proper rotations of a cube about its body frame (signed permutation matrices
    with determinant +1)."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, col in enumerate(perm):
                m[row, col] = signs[row]
            if np.isclose(np.linalg.det(m), 1.0):
                mats.append(m)
    assert len(mats) == 24
    return Rotation.from_matrix(np.stack(mats))


SYMMETRY_GROUPS = {"none": None, "cube": "cube"}


def symmetry_group(name: str | None) -> Rotation | None:
    """Named symmetry group (``"cube"``) or ``None`` for an asymmetric object."""
    if name in (None, "none"):
        return None
    if name == "cube":
        return cube_symmetry_group()
    raise ValueError(f"unknown symmetry group {name!r}; known: {sorted(SYMMETRY_GROUPS)}")


def rotation_error(q_obj: np.ndarray, q_goal: np.ndarray, symmetry: Rotation | str | None = None) -> float:
    """Smallest geodesic angle (rad) between the object orientation and the goal orientation,
    minimized over the object's body-frame symmetry group (poses ``R_obj @ S`` are equivalent
    for every ``S`` in the group). ``symmetry`` may be a group name (see
    :func:`symmetry_group`), a :class:`Rotation` holding the group elements, or ``None``."""
    if isinstance(symmetry, str) or symmetry is None:
        symmetry = symmetry_group(symmetry)
    r_obj, r_goal = Rotation.from_quat(q_obj), Rotation.from_quat(q_goal)
    if symmetry is None:
        return float(np.linalg.norm((r_goal.inv() * r_obj).as_rotvec()))
    rel = r_goal.inv() * r_obj * symmetry  # one relative rotation per group element
    return float(np.min(np.linalg.norm(rel.as_rotvec(), axis=-1)))


def yaw_error(q_obj: np.ndarray, q_goal: np.ndarray, period: float = TWO_PI) -> float:
    """Absolute yaw difference folded by ``period`` (``pi/2`` for a cube resting on a face)."""
    return abs(fold_angle(yaw_of(q_obj) - yaw_of(q_goal), period))
