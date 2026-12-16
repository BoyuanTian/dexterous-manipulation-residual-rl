"""Residual action contract, reward incentives, and independent live zero replay."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from dexcasa.interfaces import ActionSpec
from dexcasa.learning.residual import (
    OBSERVATION_DIM, ResidualCoinController, ResidualConfig, ResidualReward,
    RewardConfig, compare_zero_residual,
)
from dexcasa.policies import ScriptedCoinReorientPolicy


def inputs():
    names = tuple(f"finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5))
    spec = ActionSpec(hand_joint_names=names)
    env = SimpleNamespace(action_spec=spec, hand=SimpleNamespace(joint_names=names),
                          hand_rest_qpos=np.zeros(20), _home_pos=np.zeros(3), _home_rot=np.eye(3),
                          arm_name="right", control_freq=20., target_normal=np.array([0., 1., 0.]),
                          task_state=SimpleNamespace(hold_count=0),
                          palm_pose=lambda: (np.zeros(3), np.eye(3)),
                          _robot=SimpleNamespace(part_controllers={"right": SimpleNamespace(
                              origin_ori=np.eye(3), input_ref_frame="base")}))
    obs = SimpleNamespace(eef_pos=np.array([.001, -.001, 0.]), eef_quat=np.array([0., 0., 0., 1.]),
                          hand_qpos=np.zeros(20), hand_qvel=np.zeros(20),
                          object_pos=np.array([[.04, .02, .13]]),
                          object_quat=np.array([[0., 0., 0., 1.]]))
    return env, obs


@pytest.mark.parametrize("bad", [dict(joints=("finger1_joint1",), bounds=(.1,)),
                                  dict(bounds=(.1,)), dict(bounds=(.1, .1, -1, .1)),
                                  dict(joints=("finger2_joint1",) * 4)])
def test_invalid_residual_contract_is_rejected(bad):
    with pytest.raises(ValueError):
        ResidualConfig(**bad)


def test_zero_preserves_original_action_and_observation_read_does_not_advance_script():
    env, obs = inputs()
    baseline, residual = ScriptedCoinReorientPolicy(), ResidualCoinController()
    baseline.reset(obs, env)
    residual.reset(obs, env)
    for _ in range(120):
        a = residual.observation(obs, env)
        b = residual.observation(obs, env)
        np.testing.assert_array_equal(a, b)
        assert a.shape == (OBSERVATION_DIM,) and a.dtype == np.float32
        expected = baseline.act(obs).to_flat()
        actual = residual.act(obs, np.zeros(4)).to_flat()
        np.testing.assert_array_equal(expected, actual)
    assert residual.script._step == 120


def test_only_selected_targets_change_in_radians_and_arm_remains_exact():
    env, obs = inputs()
    residual = ResidualCoinController()
    baseline = ScriptedCoinReorientPolicy()
    baseline.reset(obs, env)
    residual.reset(obs, env)
    expected = baseline.act(obs)
    result = residual.act(obs, [2, -2, 1, -1])
    np.testing.assert_array_equal(expected.arm, result.arm)
    delta = env.action_spec.hand_to_qpos(result.hand) - env.action_spec.hand_to_qpos(expected.hand)
    expected_delta = np.zeros(20)
    expected_delta[[4, 5, 8, 9]] = [.08, -.04, .08, -.04]
    np.testing.assert_allclose(delta, expected_delta, atol=1e-15)
    env.hand_rest_qpos[4] = 1.
    residual.reset(obs, env)
    clipped = residual.act(obs, [1, 0, 0, 0])
    assert env.action_spec.hand_to_qpos(clipped.hand)[4] == 1.
    with pytest.raises(ValueError):
        residual.act(obs, [np.nan, 0, 0, 0])


def test_motion_history_resets_between_episodes_and_no_condition_is_observed():
    env, obs = inputs()
    residual = ResidualCoinController()
    residual.reset(obs, env)
    first = residual.observation(obs, env)
    np.testing.assert_array_equal(first[49:55], np.zeros(6))
    residual.act(obs, np.zeros(4))
    obs.object_pos[0, 0] += .001
    second = residual.observation(obs, env)
    assert second[49] == pytest.approx(.02)
    env.friction = 999  # privileged sampler metadata must not enter actor features
    env.condition_id = "hidden"
    residual.reset(obs, env)
    reset = residual.observation(obs, env)
    np.testing.assert_array_equal(reset[49:55], np.zeros(6))
    assert reset.shape == (78,)


def test_terminal_observation_does_not_request_an_extra_script_action():
    env, obs = inputs()
    residual = ResidualCoinController()
    residual.reset(obs, env)
    residual.observation(obs, env)
    residual.act(obs, np.zeros(4))
    final = residual.observation(obs, env, dict(hold_count=10, termination_reason="success"))
    assert residual.script._step == 1
    assert final[-1] == 1.


def result(angle, **changes):
    row = dict(angle_goal=np.radians(angle), physical_valid=True, dropped=False, success=False)
    row.update(changes)
    return row


def discounted_return(angles, success=False):
    reward = ResidualReward()
    values = [reward.step(result(angle, success=success and index == len(angles) - 1), np.zeros(4))
              for index, angle in enumerate(angles)]
    return sum(reward.config.gamma ** index * value for index, value in enumerate(values))


def test_reward_prefers_prompt_turn_and_completed_hold_over_delays():
    # Synthetic scorer outputs test incentives only, not physical success.
    turn = list(np.linspace(60, 3, 60))
    completed = turn + [3.] * 10
    early = discounted_return(completed, success=True)
    late_start = discounted_return([60.] * 30 + completed, success=True)
    wait_near_goal = discounted_return(turn + [3.] * 40, success=True)
    timeout = discounted_return(turn + [3.] * 60, success=False)
    assert early > late_start and early > wait_near_goal and early > timeout
    reward = ResidualReward()
    reward.reset(np.radians(3.))
    assert reward.step(result(3.), np.zeros(4)) < 0.


def test_reward_progress_loop_cannot_farm_discounted_return():
    wait = discounted_return([60.] * 120)
    oscillate = discounted_return([0., 60.] * 60)
    assert oscillate == pytest.approx(wait, abs=1e-12)


def test_physical_violation_latches_and_blocks_progress_and_success_reward():
    reward = ResidualReward()
    first = reward.step(result(50., physical_valid=False), np.zeros(4))
    assert first == pytest.approx(-2.01)
    later = reward.step(result(0., physical_valid=False, success=True), np.zeros(4))
    assert later == pytest.approx(-.01)
    assert reward.last_terms["progress"] == reward.last_terms["success"] == 0.
    reward.reset()
    assert reward.step(result(0., dropped=True), np.zeros(4)) == pytest.approx(-2.01)


def test_reward_frozen_coefficients_and_bad_discount():
    assert RewardConfig().to_dict() == dict(gamma=.99, progress_scale=2., success_bonus=5.,
                                           step_cost=.01, drop_cost=2., violation_cost=2., residual_cost=.001)
    with pytest.raises(ValueError):
        RewardConfig(gamma=1.01)


@pytest.mark.simulation
def test_live_independent_original_and_zero_rollouts_match_every_state_and_decision():
    pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from dexcasa.envs import CoinReorientEnv

    env = CoinReorientEnv(offscreen_render=False)
    try:
        summary, original, residual = compare_zero_residual(env, 0)
        assert summary["passed"] and summary["original_success"] and summary["residual_success"]
        assert len(original["observations"]) == len(original["actions"]) + 1
        assert residual["infos"][-1]["hold_count"] == 10
    finally:
        env.close()
