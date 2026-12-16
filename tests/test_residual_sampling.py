"""Check per-request probabilities and outcome windows against the frozen design."""
import json
from pathlib import Path

import numpy as np
import pytest

from dexcasa.learning.sampling import ConditionSampler, METHODS, UNIFORM_MIXTURE, WINDOW_SIZE


def test_sampler_settings_match_frozen_protocol():
    path = Path(__file__).resolve().parents[1] / "configs/coin_residual_protocol.json"
    settings = json.loads(path.read_text())["samplers"]
    assert list(METHODS) == settings["methods"]
    assert WINDOW_SIZE == settings["window_completed_valid_episodes_per_cell"]
    assert UNIFORM_MIXTURE == settings["uniform_mixture_probability"]


@pytest.mark.parametrize("method", METHODS)
def test_shuffled_requests_then_uniform_without_failure(method):
    sampler = ConditionSampler(method, 4, 714)
    remaining = set(range(4))
    for i in range(4):
        draw = sampler.draw()
        expected = [float(index in remaining) / len(remaining) for index in range(4)]
        assert draw["branch"] == "warmup"
        assert draw["cell_probabilities"] == expected == draw["conditional_cell_probabilities"]
        cell = draw["cell_id"]
        remaining.remove(cell)
        # An initialization rejection consumes its warmup request.
        outcome = "reset_rejection" if i % 2 == 0 else "success"
        assert sampler.observe(cell, outcome) == (outcome == "success")
    draw = sampler.draw()
    assert draw["branch"] == ("uniform" if method == "uniform" else "no_failures")
    assert draw["cell_probabilities"] == [0.25] * 4
    assert not draw["failure_type_probabilities"]
    assert sum(sum(row.values()) for row in draw["window_counts"]) == 2


@pytest.mark.parametrize("method", METHODS[1:])
def test_type_and_mixture_probabilities_in_known_windows(method):
    sampler = ConditionSampler(method, 4, 714)
    for _ in range(4):
        sampler.draw()
    samples = [
        ["success", "drop"],
        ["success", "drop", "hold_failure", "hold_failure"],
        ["hold_failure", "success"],
        [],
    ]
    for cell, outcomes in enumerate(samples):
        for outcome in outcomes:
            assert sampler.observe(cell, outcome)
    if method == "failure_aware_curriculum":
        expected_by_type = {"drop": [2/3, 1/3, 0., 0.], "hold_failure": [0., 0.5, 0.5, 0.]}
    else:
        expected_by_type = {"execution_failure": [2/7, 3/7, 2/7, 0.]}
    expected_marginals = 0.25 / 4 + 0.75 * np.mean(list(expected_by_type.values()), axis=0)
    seen = set()
    for _ in range(60):
        draw = sampler.draw()
        assert draw["cell_probabilities_by_type"].keys() == expected_by_type.keys()
        for label, expected in expected_by_type.items():
            np.testing.assert_allclose(draw["cell_probabilities_by_type"][label], expected)
            assert draw["failure_type_probabilities"][label] == 1 / len(expected_by_type)
        np.testing.assert_allclose(draw["cell_probabilities"], expected_marginals)
        assert draw["window_counts"] == [
            {"drop": 1, "success": 1}, {"success": 1, "drop": 1, "hold_failure": 2},
            {"hold_failure": 1, "success": 1}, {},
        ]
        label = draw["failure_type"]
        seen.add(label)
        if label:
            assert draw["branch"] == "failure_type" and draw["branch_probability"] == 0.75
            conditional = expected_by_type[label]
        else:
            assert draw["branch"] == "uniform_mixture" and draw["branch_probability"] == 0.25
            conditional = [0.25] * 4
        np.testing.assert_allclose(draw["conditional_cell_probabilities"], conditional)
        assert conditional[draw["cell_id"]] > 0
    assert seen == {None, *expected_by_type}


@pytest.mark.parametrize("method", METHODS[1:])
def test_eviction_excludes_invalid_and_unfinished_outcomes(method):
    sampler = ConditionSampler(method, 2, 714)
    sampler.draw()
    sampler.draw()
    assert sampler.observe(1, "drop")
    for _ in range(19):
        assert sampler.observe(1, "success")
    before = sampler.state_dict()
    for excluded in ("reset_rejection", "runtime_error", "execution_error", "incomplete", "budget_truncation"):
        assert not sampler.observe(1, excluded)
    assert sampler.state_dict() == before
    assert sampler.draw()["window_counts"] == [{}, {"success": 19, "drop": 1}]
    assert sampler.observe(0, "success")
    assert sampler.draw()["window_counts"][1] == {"success": 19, "drop": 1}
    assert sampler.observe(1, "success")
    draw = sampler.draw()
    assert draw["window_counts"] == [{"success": 1}, {"success": 20}]
    assert draw["branch"] == "no_failures"


@pytest.mark.parametrize("method", METHODS)
def test_fixed_seed_reproduces_draws_rng_state_and_history(method):
    outcomes = ["drop", "hold_failure", "success", "physical_violation", "insufficient_rotation"]

    def run(seed):
        sampler = ConditionSampler(method, 4, seed)
        history = []
        for i in range(100):
            draw = sampler.draw()
            sampler.observe(draw["cell_id"], outcomes[i % len(outcomes)])
            history.append(draw)
        return json.dumps([sampler.state_dict(), history], allow_nan=False)

    assert run(714) == run(714)
    assert run(714) != run(715)
