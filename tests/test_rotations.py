"""Rotation helper tests (pure numpy/scipy, no simulator)."""

import numpy as np
import pytest
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation

from dexcasa.utils.rotations import (
    angle_between,
    cube_symmetry_group,
    fold_angle,
    quat_from_yaw,
    rotate_about_world_z,
    rotation_error,
    rotvec_between,
    wrap_angle,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
    yaw_error,
    yaw_of,
)


def rot(axis, deg):
    return Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg)).as_quat()


def test_quaternion_order_conversions():
    q = Rotation.from_euler("xyz", [0.3, -0.2, 1.1]).as_quat()  # xyzw
    w = xyzw_to_wxyz(q)
    assert np.allclose(w[0], q[3]) and np.allclose(w[1:], q[:3])
    assert np.allclose(wxyz_to_xyzw(w), q)
    assert xyzw_to_wxyz(np.stack([q, q])).shape == (2, 4)


def test_yaw_round_trip_and_folding():
    for yaw in (-3.0, -1.0, 0.0, 0.7, 2.9):
        assert np.isclose(yaw_of(quat_from_yaw(yaw)), yaw)
    assert np.isclose(wrap_angle(np.pi + 0.1), -np.pi + 0.1)
    assert np.isclose(fold_angle(np.radians(100), np.pi / 2), np.radians(10))
    assert np.isclose(fold_angle(np.radians(-50), np.pi / 2), np.radians(40))
    assert np.isclose(fold_angle(np.radians(45), np.pi / 2), np.radians(45))  # half-open interval, upper end kept
    assert np.isclose(yaw_error(quat_from_yaw(0.0), quat_from_yaw(np.radians(95)), period=np.pi / 2), np.radians(5))


def test_rotvec_between_matches_osc_delta_convention():
    q0 = rot([1, 0, 0], 20)
    q1 = rotate_about_world_z(q0, np.radians(30))
    rv = rotvec_between(q0, q1)
    assert np.allclose(rv, [0, 0, np.radians(30)])
    assert np.isclose(angle_between(q0, q1), np.radians(30))
    assert np.allclose((Rotation.from_rotvec(rv) * Rotation.from_quat(q0)).as_quat(), q1) or \
        np.allclose((Rotation.from_rotvec(rv) * Rotation.from_quat(q0)).as_quat(), -q1)


def test_cube_symmetry_group_is_a_group_of_24_rotations():
    g = cube_symmetry_group()
    mats = g.as_matrix()
    assert mats.shape == (24, 3, 3)
    assert np.allclose(np.linalg.det(mats), 1.0)
    # closed under composition and contains the identity
    prods = np.einsum("aij,bjk->abik", mats, mats).reshape(-1, 3, 3)
    assert all(np.any(np.all(np.isclose(m, mats), axis=(1, 2))) for m in prods)
    assert np.any(np.all(np.isclose(np.eye(3), mats), axis=(1, 2)))


def test_rotation_error_with_and_without_symmetry():
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    assert np.isclose(rotation_error(rot([0, 0, 1], 90), identity, "cube"), 0.0, atol=1e-9)
    assert np.isclose(rotation_error(rot([1, 0, 0], 90), identity, "cube"), 0.0, atol=1e-9)
    assert np.isclose(rotation_error(rot([1, 1, 1], 120), identity, "cube"), 0.0, atol=1e-9)
    assert np.isclose(rotation_error(rot([0, 0, 1], 45), identity, "cube"), np.radians(45))
    assert np.isclose(rotation_error(rot([0, 0, 1], 100), identity, "cube"), np.radians(10))
    assert np.isclose(rotation_error(rot([0, 0, 1], 90), identity, None), np.radians(90))
    assert np.isclose(rotation_error(rot([0, 0, 1], 90), identity, "none"), np.radians(90))
    # symmetric in the sense that the goal may carry the symmetric orientation too
    assert np.isclose(rotation_error(identity, rot([0, 1, 0], 90), "cube"), 0.0, atol=1e-9)
    with pytest.raises(ValueError):
        rotation_error(identity, identity, "icosahedron")
