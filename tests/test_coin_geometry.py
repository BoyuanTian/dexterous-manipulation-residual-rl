"""Excluded cross-digit queries must fail closed before a task can use them."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from dexcasa.envs.coin_geometry import ExcludedCrossDigitAudit


def excluded_audit():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="finger2_link2"><joint type="hinge"/>
        <geom name="finger2_link2_col" type="sphere" size=".1"/></body>
      <body name="finger3_link3" pos=".22 0 0"><joint type="hinge"/>
        <geom name="finger3_link3_col" type="sphere" size=".1"/></body>
      </worldbody><contact><exclude body1="finger2_link2" body2="finger3_link3"/>
      </contact></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model),
        data=SimpleNamespace(_data=data)), scene=SimpleNamespace(finger_geom_ids=[0, 1]))
    return ExcludedCrossDigitAudit(env), model, data


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_excluded_query_latches_and_reset_preserves_physics(monkeypatch, invalid):
    audit, model, data = excluded_audit()
    original = mujoco.mj_geomDistance
    monkeypatch.setattr(mujoco, "mj_geomDistance", lambda *args: invalid)
    with pytest.raises(RuntimeError, match="nonfinite geometry signed_distance"):
        audit.sample()
    report = audit.summary()
    assert not report["passed"]
    assert report["query_failures"][0]["pair"] == ["finger2_link2_col", "finger3_link3_col"]
    json.dumps(report, allow_nan=False)
    monkeypatch.setattr(mujoco, "mj_geomDistance", original)
    with pytest.raises(RuntimeError, match="latched"):
        audit.sample()
    state, time = data.qpos.copy(), data.time
    audit.reset_measurements()
    expected = original(model, data, 0, 1, audit.distance_limit, None)
    assert audit.sample()["minimum_signed_gap_m"] == pytest.approx(expected)
    assert audit.summary()["passed"] and "query_failures" not in audit.summary()
    np.testing.assert_array_equal(data.qpos, state)
    assert data.time == time


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("quantity", ["geom_xpos", "geom_xmat"])
def test_nonfinite_excluded_geometry_is_rejected_without_query(monkeypatch, quantity, invalid):
    audit, _, data = excluded_audit()
    array = getattr(data, quantity)
    before = array.copy()
    array.flat[0] = invalid
    calls = []
    monkeypatch.setattr(mujoco, "mj_geomDistance", lambda *args: calls.append(args) or .02)
    with pytest.raises(RuntimeError, match=quantity):
        audit.sample()
    assert calls == [] and not audit.summary()["passed"]
    array[:] = before
    with pytest.raises(RuntimeError, match="latched"):
        audit.sample()
    audit.reset()
    assert not audit.sample()["exceeds_gate"]


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_excluded_query_thresholds_must_be_finite(invalid):
    audit, _, _ = excluded_audit()
    with pytest.raises(ValueError, match="finite"):
        ExcludedCrossDigitAudit(audit.env, gate=invalid)
    with pytest.raises(ValueError, match="finite"):
        ExcludedCrossDigitAudit(audit.env, distance_limit=invalid)
