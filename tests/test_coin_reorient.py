"""Directed 60-degree task acceptance, distinct from the unsolved flip task."""
import numpy as np
import pytest
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation

from dexcasa.envs.coin_task import (
    CoinFlipConfig, CoinFlipTracker, CoinReorientConfig, CoinReorientTracker,
    face_normal_in_palm, projected_goal_axis,
)
from dexcasa.policies import ScriptedCoinReorientPolicy


def metrics(cfg, **changes):
    values = dict(object_palm_pos=list(cfg.initial_center), palm_contact=False,
                  contact_fingers=[2, 3], linear_speed=0., angular_speed=0.,
                  peak_penetration=0., penetration=0., excluded_cross_digit_intersection=0.,
                  arm_drift=0., arm_angle_drift=0., foreign_contacts=[], warnings={}, dropped=False)
    values.update(changes)
    return values


def tracker(normal=(0., 0., 1.)):
    cfg = CoinReorientConfig()
    return CoinReorientTracker(cfg, normal, cfg.initial_center)


def test_new_task_config_does_not_redefine_flip():
    cfg = CoinReorientConfig.from_json()
    assert cfg == CoinReorientConfig()
    assert cfg.goal_rotation_degrees == 60 and cfg.rot_tol == pytest.approx(np.radians(5))
    assert cfg.horizon == 120 and cfg.hold_steps == 10
    assert cfg.coin == CoinFlipConfig().coin and cfg.initial_qpos == CoinFlipConfig().initial_qpos
    old = CoinFlipTracker(CoinFlipConfig(), [0, 0, 1], cfg.initial_center)
    np.testing.assert_allclose(old.target_normal, [0, 0, -1])
    assert CoinFlipConfig.from_json().horizon == 200
    with pytest.raises(ValueError):
        CoinFlipConfig.from_json('configs/coin_reorient.json')
    with pytest.raises(ValueError):
        CoinReorientConfig.from_json('configs/coin_flip_adjacent.json')


def test_parallel_axis_hint_does_not_silently_choose_an_arbitrary_goal():
    with pytest.raises(ValueError, match='parallel'):
        projected_goal_axis([-1., 0., -.3])


@pytest.mark.parametrize('normal', [(0., 0., 1.), (.2, -.9, -.3), (-.3, .8, .1)])
def test_goal_has_exact_face_angle_and_fixed_direction(normal):
    state = tracker(normal)
    start = np.array(normal) / np.linalg.norm(normal)
    hint = np.array([-1., 0., -.3])
    axis = hint - np.dot(hint, start) * start
    axis /= np.linalg.norm(axis)
    expected = Rotation.from_rotvec(axis * np.pi / 3).apply(start)
    np.testing.assert_allclose(state.target_normal, expected, atol=1e-12)
    assert np.degrees(np.arccos(start @ state.target_normal)) == pytest.approx(60)
    for step in range(1, 11):
        out = state.update(expected, metrics(state.config), step)
        assert out['success'] == (step == 10)
    assert out['angle_goal'] < 1e-7 and out['hold_count'] == 10
    assert out['termination_reason'] == 'success'


@pytest.mark.parametrize('angle', [-60, 0, 90, 180])
def test_wrong_direction_and_overrotation_cannot_pass(angle):
    state = tracker()
    normal = Rotation.from_rotvec(np.array([-1., 0., 0.]) * np.radians(angle)).apply(state.start_normal)
    for step in range(1, 11):
        out = state.update(normal, metrics(state.config), step)
    assert not out['success'] and out['hold_count'] == 0
    # A larger movement must not receive maximum target-progress reward.
    assert out['progress'] < .8


@pytest.mark.parametrize('error,accepted', [(4.9, True), (5.1, False)])
def test_five_degree_boundary(error, accepted):
    state = tracker()
    normal = Rotation.from_euler('x', -60 + error, degrees=True).apply(state.start_normal)
    for step in range(1, 11):
        out = state.update(normal, metrics(state.config), step)
    assert out['success'] == accepted


@pytest.mark.parametrize('changes', [
    {'contact_fingers': []}, {'linear_speed': .0201}, {'angular_speed': .5001},
    {'penetration': .000501}, {'object_palm_pos': [.045, .023, .19]},
])
def test_interruption_restarts_consecutive_hold(changes):
    state = tracker()
    for step in range(1, 10):
        out = state.update(state.target_normal, metrics(state.config), step)
    assert out['hold_count'] == 9
    out = state.update(state.target_normal, metrics(state.config, **changes), 10)
    assert out['hold_count'] == 0 and not out['success']
    for step in range(11, 21):
        out = state.update(state.target_normal, metrics(state.config), step)
        assert out['success'] == (step == 20)


@pytest.mark.parametrize('changes', [
    {'peak_penetration': .00101}, {'excluded_cross_digit_intersection': .000501},
    {'peak_arm_drift': .00301}, {'peak_arm_angle_drift': np.radians(2.01)},
    {'foreign_contacts': ['table_collision']}, {'warnings': {'BADQPOS': 1}},
])
def test_invalid_physics_cannot_be_repaired_by_a_good_endpoint(changes):
    state = tracker()
    state.update(state.start_normal, metrics(state.config, **changes), 1)
    for step in range(2, 15):
        out = state.update(state.target_normal, metrics(state.config), step)
    assert not out['success'] and not out['physical_valid'] and out['progress'] == 0


def test_coin_spin_and_arm_carried_rotation_leave_error_unchanged():
    state = tracker()
    for step in range(1, 12):
        palm = Rotation.from_euler('xyz', [.1 * step, -.2 * step, .3]).as_matrix()
        coin = palm @ Rotation.from_euler('z', .3 * step).as_matrix()
        normal = face_normal_in_palm(Rotation.from_matrix(coin).as_quat(), palm)
        out = state.update(normal, metrics(state.config), step)
        assert np.degrees(out['angle_goal']) == pytest.approx(60)
        assert not out['success']


def test_drop_and_timeout_end_new_task():
    state = tracker()
    out = state.update(state.target_normal, metrics(state.config, dropped=True), 1)
    assert out['termination_reason'] == 'drop' and not out['success']
    out = tracker().update([0., 0., 1.], metrics(state.config), 120)
    assert out['termination_reason'] == 'timeout' and not out['success']


@pytest.fixture(scope='module')
def env():
    pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from dexcasa.envs import CoinReorientEnv

    instance = CoinReorientEnv(offscreen_render=False)
    yield instance
    instance.close()


@pytest.mark.simulation
def test_real_repeated_reset_keeps_goal_and_state_deterministic(env):
    first = env.reset(seed=0)
    initial_flat = first.to_flat().copy()
    target = env.target_normal.copy()
    policy = ScriptedCoinReorientPolicy()
    policy.reset(first, env)
    obs = first
    for _ in range(8):
        obs, _, _, _ = env.step(policy.act(obs))
    second = env.reset(seed=0)
    np.testing.assert_allclose(second.to_flat(), initial_flat, atol=1e-10)
    np.testing.assert_allclose(env.target_normal, target, atol=1e-12)
    assert env.t == 0 and env.task_state.hold_count == 0
    assert not env.task_state.invalid_reasons
    _, palm_rotation = env.palm_pose()
    np.testing.assert_allclose(face_normal_in_palm(second.goal_quat[0], palm_rotation), target, atol=1e-12)
    assert env.last_reset['excluded_cross_digit_audit']['samples'] >= 60 * 25


@pytest.mark.simulation
def test_real_script_uses_actuators_and_completes_goal(env):
    obs = env.reset(seed=0)
    policy = ScriptedCoinReorientPolicy()
    policy.reset(obs, env)
    trace = []
    done = False
    while not done:
        obs, _, done, info = env.step(policy.act(obs))
        trace.append(info)
    assert info['success'] and info['physical_valid'] and not info['dropped']
    assert info['angle_goal'] <= np.radians(5)
    assert all(row['endpoint_valid'] for row in trace[-10:])
    assert info['hold_count'] == 10
    assert not any(row['success'] for row in trace[:-1])
    with pytest.raises(RuntimeError, match='terminated'):
        env.step(policy.act(obs))
