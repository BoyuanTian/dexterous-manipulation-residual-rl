"""Read-only checks for cross-digit collisions suppressed by Wuji's exclusions.

Usage around an existing run (including its reset)::

    audit = ExcludedCrossDigitAudit(env)
    with audit.monitor():
        result = execute(env, ...)
    result["excluded_cross_digit_audit"] = audit.summary()

The monitor wraps ``env._measure_contacts`` so the setup environment's reset can
replace its scene callback without dropping the audit. It changes no state, controls,
contacts or exclusions. Sampling occurs wherever the existing physics contact
measurement runs: every 2 ms substep, plus initial/final forward states. Same-finger
pairs and palm pairs are intentionally outside this cross-digit check.
"""
from __future__ import annotations

from contextlib import contextmanager
import re

import mujoco
import numpy as np


def require_finite_geometry(audit, quantity, values, *, pair=None):
    """Reject invalid query inputs/results before culling or distance capping.

    This guard only reads numerical values. Diagnostics contain JSON-safe strings
    for invalid numbers and remain latched until the owning audit is reset.
    """
    array = np.asarray(values)
    invalid_mask = ~np.isfinite(array)
    if not np.any(invalid_mask):
        return
    invalid = np.argwhere(invalid_mask)
    time = float(audit.data.time)
    row = dict(kind="geometry_query_failure", reason=("nonfinite_signed_distance"
        if quantity == "signed_distance" else "nonfinite_geometry_data"),
        quantity=quantity, sample=audit.samples, phase=audit.phase,
        simulation_time_s=time if np.isfinite(time) else None,
        invalid_count=int(np.count_nonzero(invalid_mask)),
        invalid_entries=[dict(index=index.tolist(), value=str(array[tuple(index)]))
                         for index in invalid[:8]])
    if pair is not None:
        row["pair"] = list(pair)
        row["signed_distance_m"] = None
    audit.query_failures.setdefault((quantity, tuple(pair or ())), row)
    if hasattr(audit, "samples_with_violations"):
        audit.samples_with_violations += 1
    raise RuntimeError(f"nonfinite geometry {quantity}" +
                       (f" for {' / '.join(pair)}" if pair is not None else ""))


def require_clean_geometry_audit(audit):
    """A failed query cannot be retried away within the same measurement window."""
    if audit.query_failures:
        raise RuntimeError("geometry query failure is latched; reset the audit before sampling")


class ExcludedCrossDigitAudit:
    """Measure signed distances for actual excluded cross-digit collision geoms.

    ``gate`` is a declared diagnostic rejection threshold, not a claim that smaller
    intersections are anatomically correct. Distances beyond ``distance_limit`` are
    capped by MuJoCo. Negative distance means intersection; all lengths are metres.
    """

    def __init__(self, env, gate=0.0005, distance_limit=0.1):
        self.env = env
        self.model = env.sim.model._model
        self.data = env.sim.data._data
        self.gate = float(gate)
        self.distance_limit = float(distance_limit)
        if (not np.isfinite([self.gate, self.distance_limit]).all()
                or self.gate < 0 or self.distance_limit <= 0):
            raise ValueError("gate must be finite and nonnegative and distance_limit finite and positive")
        excluded = {tuple(sorted((int(s) >> 16, int(s) & 0xFFFF)))
                    for s in self.model.exclude_signature}
        geoms = []
        for geom in env.scene.finger_geom_ids:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom)
            match = re.search(r"finger([1-5])_link([1-4])_", name or "")
            if match and (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]):
                geoms.append((int(geom), int(match[1]), int(match[2]), name))
        self.pairs = []
        for index, (g1, f1, l1, name1) in enumerate(geoms):
            for g2, f2, l2, name2 in geoms[index + 1:]:
                bodies = tuple(sorted((int(self.model.geom_bodyid[g1]),
                                       int(self.model.geom_bodyid[g2]))))
                if f1 != f2 and bodies in excluded:
                    self.pairs.append((g1, g2, name1, name2))
        if not self.pairs:
            raise ValueError("no excluded cross-digit collision-geom pairs found")
        self._geom_ids = sorted({geom for pair in self.pairs for geom in pair[:2]})
        self.reset_measurements()

    def reset_measurements(self):
        """Clear diagnostics only; environment reset normally constructs a new audit."""
        self.samples = 0
        self.samples_over_gate = 0
        self.min_gap = self.distance_limit
        self.worst = None
        self.pair_minima = {}
        self.phase = "unspecified"
        self.query_failures = {}

    reset = reset_measurements

    def sample(self):
        """Inspect the current forward/kinematic state without advancing physics."""
        require_clean_geometry_audit(self)
        self.samples += 1
        for quantity, values in (("simulation_time", self.data.time),
                ("geom_xpos", self.data.geom_xpos[self._geom_ids]),
                ("geom_xmat", self.data.geom_xmat[self._geom_ids])):
            require_finite_geometry(self, quantity, values)
        sample_min = self.distance_limit
        pair = None
        for g1, g2, name1, name2 in self.pairs:
            gap = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2,
                                             self.distance_limit, None))
            names = (name1, name2)
            require_finite_geometry(self, "signed_distance", gap, pair=names)
            self.pair_minima[names] = min(gap, self.pair_minima.get(names, self.distance_limit))
            if gap < sample_min:
                sample_min, pair = gap, names
        if sample_min < -self.gate:
            self.samples_over_gate += 1
        if sample_min < self.min_gap:
            self.min_gap = sample_min
            self.worst = dict(sample=self.samples, simulation_time=float(self.data.time),
                              phase=self.phase, pair=list(pair), signed_gap_m=sample_min)
        return dict(minimum_signed_gap_m=sample_min,
                    maximum_intersection_m=max(0.0, -sample_min),
                    pair=None if pair is None else list(pair),
                    exceeds_gate=sample_min < -self.gate)

    @contextmanager
    def monitor(self):
        """Wrap existing measurements, preserving their order and reset behavior."""
        original = self.env._measure_contacts

        def measured():
            original()
            self.sample()

        self.env._measure_contacts = measured
        if self.env.scene.contact_observer == original:
            self.env.scene.contact_observer = measured
        try:
            yield self
        finally:
            if self.env._measure_contacts is measured:
                self.env._measure_contacts = original
            if self.env.scene.contact_observer is measured:
                self.env.scene.contact_observer = original

    def summary(self):
        result = dict(
            scope="actual excluded cross-digit collision geom pairs; same-digit/palm excluded",
            pair_count=len(self.pairs), samples=self.samples,
            physics_timestep_seconds=float(self.model.opt.timestep),
            distance_limit_m=self.distance_limit, rejection_gate_m=self.gate,
            minimum_signed_gap_m=self.min_gap if self.samples else None,
            maximum_intersection_m=max(0.0, -self.min_gap) if self.samples else None,
            samples_over_gate=self.samples_over_gate,
            passed=bool(self.samples and self.samples_over_gate == 0 and not self.query_failures), worst=self.worst,
            intersections=[dict(pair=list(pair), signed_gap_m=gap)
                           for pair, gap in sorted(self.pair_minima.items(), key=lambda x: x[1])
                           if gap < 0],
            note="Sample count includes initial/final forward calls; it is not a duration.")
        if self.query_failures:
            result["query_failures"] = list(self.query_failures.values())
        return result
