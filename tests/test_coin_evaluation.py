"""Evaluation accounting must never silently drop rejected starts or failed rollouts."""
from types import SimpleNamespace

import numpy as np

from dexcasa.envs.pick_place import ResetError
from dexcasa.interfaces import Action
from scripts.eval_coin_flip import jsonable, run_episode, summarize


class StubEnv:
    def __init__(self, reset_error=False, action_error=False):
        self.last_reset = {"passed": not reset_error, "attempts": [{"seed": 7}], "dropped": reset_error}
        self.reset_error = reset_error
        self.action_error = action_error
        self.sim = SimpleNamespace(data=SimpleNamespace(qpos=np.array([1., 2.]), qvel=np.zeros(2),
                                                        time=3., act=np.zeros(0), ctrl=np.zeros(1)))

    def reset(self, seed):
        if self.reset_error:
            raise ResetError("initial penetration exceeded gate")
        return object()

    def step(self, action):
        if self.action_error:
            raise RuntimeError("controller unavailable")
        self.sim.data.qpos[0] += .1
        self.sim.data.time += .05
        return object(), 0., True, dict(success=False, termination_reason="drop", angle_goal=np.pi,
                                       face_rotation=0., supported=False, dropped=True, max_hold_count=0,
                                       episode_peak_penetration=.0002,
                                       episode_peak_excluded_cross_digit_intersection=0., physical_valid=True)


class StubPolicy:
    phase = "turn"

    def reset(self, obs, env):
        pass

    def act(self, obs):
        return Action(np.array([.1, .2]), np.array([-.3]))


def test_reset_failure_stays_in_denominator_and_keeps_diagnostics():
    failed = run_episode(StubEnv(reset_error=True), StubPolicy(), seed=7)
    assert not failed["reset_valid"]
    assert failed["termination_reason"] == "reset_failure"
    assert failed["reset"]["attempts"] == [{"seed": 7}]
    assert failed["trace"] == []
    assert failed["replay"][0]["phase"] == "reset_failure"
    assert failed["dropped"]
    successful = dict(failed, seed=8, reset_valid=True, success=True, dropped=False,
                      termination_reason="success", final_angle_goal_degrees=0.)
    result = summarize([failed, successful])
    assert result["attempted"] == 2 and result["reset_failures"] == 1
    assert result["successes"] == 1 and result["success_rate"] == .5
    assert result["reset_failure_seeds"] == [7]


def test_drop_keeps_action_and_measured_state_for_replay():
    row = run_episode(StubEnv(), StubPolicy(), seed=7)
    assert row["reset_valid"] and row["dropped"] and not row["success"]
    assert row["termination_reason"] == "drop" and row["length"] == 1
    assert row["final_angle_goal_degrees"] == 180.
    assert row["trace"][0]["action"] == {"arm": [.1, .2], "hand": [-.3]}
    assert row["replay"][0]["qpos"] == [1., 2.]
    assert row["replay"][1]["qpos"] == [1.1, 2.]
    assert row["replay"][1]["time"] == 3.05


def test_runtime_error_stays_visible_and_does_not_become_timeout():
    row = run_episode(StubEnv(action_error=True), StubPolicy(), seed=7)
    assert row["reset_valid"] and not row["success"]
    assert row["termination_reason"] == "runtime_error"
    assert "controller unavailable" in row["error"]
    assert summarize([row])["runtime_errors"] == 1


def test_partial_runtime_error_preserves_last_measured_angle_without_final_claim():
    class PartialEnv(StubEnv):
        def step(self, action):
            if self.action_error:
                raise RuntimeError("second command failed")
            obs, reward, _, info = super().step(action)
            self.action_error = True
            return obs, reward, False, info

    row = run_episode(PartialEnv(), StubPolicy(), seed=7)
    assert row["termination_reason"] == "runtime_error" and row["length"] == 1
    assert row["final_angle_goal_degrees"] is None
    assert row["last_measured_angle_goal_degrees"] == 180.
    assert row["last_measured_face_rotation_degrees"] == 0.


def test_strict_json_keeps_unavailable_values_null():
    assert jsonable({"angle": np.float64(np.nan), "contact": np.array([2, 3]), "valid": np.bool_(True)}) == {
        "angle": None, "contact": [2, 3], "valid": True,
    }
