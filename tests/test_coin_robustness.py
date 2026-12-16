"""Accounting invariants for the development robustness runner."""
import numpy as np
import pytest

from scripts.coin_robustness import RESERVED_COMBINATIONS, augment, classify, conditions, summarize


def episode(*, valid=True, success=False, physical=True, dropped=False, angle=10.):
    trace = [] if not valid else [dict(info=dict(angle_goal=np.radians(angle)))]
    return dict(seed=0, reset_valid=valid, success=success, physical_valid=physical,
                dropped=dropped, trace=trace, reset=dict(attempts=[{}], problems=[],
                effective_contacts={"gripper0_right_finger2_collision": {"friction": [1., 1., .005, .0001, .0001]}}),
                length=len(trace), wall_seconds=1., final_angle_goal_degrees=angle)


@pytest.mark.parametrize("kwargs,expected", [
    ({"valid": False}, "reset_rejection"),
    ({"success": True}, "success"),
    ({"physical": False, "dropped": True, "angle": 2.}, "physical_violation"),
    ({"dropped": True, "angle": 2.}, "drop"),
    ({"angle": 5.}, "hold_failure"),
    ({"angle": 5.001}, "insufficient_rotation"),
])
def test_outcome_precedence(kwargs, expected):
    assert classify(episode(**kwargs)) == expected


def test_rejections_remain_in_overall_denominator_and_normal_is_reset_reference():
    condition = conditions()[0]
    normal = np.array([0., 0., 1.])
    rows = [augment(episode(valid=False), condition),
            augment(episode(success=True), condition, normal),
            augment(episode(angle=3.), condition, normal)]
    result = summarize(rows)["nominal"]
    assert (result["requested"], result["accepted"], result["successes"]) == (3, 2, 1)
    assert result["reset_acceptance"] == 2/3
    assert result["valid_start_success"] == .5
    assert result["all_request_success"] == 1/3
    assert result["outcome_counts"] == {"reset_rejection": 1, "success": 1, "hold_failure": 1}
    assert rows[1]["settled_face_normal_palm"] == normal.tolist()
    assert rows[1]["friction_matches_request"]


def test_final_combinations_not_in_development_grid():
    for reserved in RESERVED_COMBINATIONS:
        assert not any(all(cell[k] == v for k, v in reserved.items()) for cell in conditions())
