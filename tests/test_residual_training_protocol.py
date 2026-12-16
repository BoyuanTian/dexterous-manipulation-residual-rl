"""Protect the study's held-out seeds and condition combinations."""
from copy import deepcopy
import json

import pytest

from dexcasa.learning.sampling import ConditionSampler
from scripts.train_coin_residual import TrainingRequests, validate_domain


def domain():
    return dict(training_cells=[dict(name='friction', friction=[.6, 1.2], translation_mm=.25, tilt_deg=0.)],
                validation_conditions=[dict(name='nominal', friction=1., translation_mm=.25, tilt_deg=0.)],
                validation_seeds=[100, 101])


@pytest.mark.parametrize('seeds', [[1000], [1019], [True], [100.0], [100, 100], []])
def test_reject_invalid_or_final_validation_seeds(seeds):
    value = domain()
    value['validation_seeds'] = seeds
    with pytest.raises(ValueError):
        validate_domain(value)


@pytest.mark.parametrize('friction', [.6, 1.4, [.5, .7], [1.3, 1.5]])
def test_reserved_combination_cannot_enter_training_even_through_interval(friction):
    value = domain()
    value['training_cells'][0].update(friction=friction, translation_mm=.5, tilt_deg=1.)
    with pytest.raises(ValueError, match='reserved'):
        validate_domain(value)


def test_familiar_friction_alone_remains_permitted():
    original = domain()
    value = deepcopy(original)
    validate_domain(value)
    assert value == original


def test_retained_error_and_truncation_do_not_replace_completed_training_outcomes(tmp_path):
    sampler = ConditionSampler('failure_aware_curriculum', 1, 5)
    with pytest.raises(RuntimeError, match='simulator failure'), TrainingRequests(tmp_path, sampler, 5) as requests:
        for request, (outcome, valid, done) in enumerate([
            ('reset_rejection', False, False), ('drop', True, True), ('budget_truncation', True, False),
        ]):
            row = requests.start(sampler.draw(), 2000 + request, {}, 0)
            row.update(reset_valid=valid, complete=done, dropped=outcome == 'drop')
            requests.finish(outcome)
        row = requests.start(sampler.draw(), 2003, {}, 0)
        row.update(reset_valid=True, length=3)
        raise RuntimeError('simulator failure')
    rows = [json.loads(line) for line in (tmp_path / 'sampling_history.jsonl').read_text().splitlines()]
    assert [r['outcome'] for r in rows] == ['reset_rejection', 'drop', 'budget_truncation', 'runtime_error']
    assert [r['window_updated'] for r in rows] == [False, True, False, False]
    assert [r['window_counts'] for r in rows] == [[{}], [{}], [{'drop': 1}], [{'drop': 1}]]
    assert sampler.state_dict()['windows'] == [['drop']]
    last = json.loads((tmp_path / 'training_episodes' / 'request_00003.json').read_text())
    assert last['length'] == 3 and last['reset_valid'] and not last['complete']
    assert 'simulator failure' in last['traceback']
