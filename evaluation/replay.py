"""Check all four filmed trials using recorded measurements, without MuJoCo.

The controller runs on the state saved *before* each command. The tracker scores
the state saved *after* it. This checks inference and scoring, not the dynamics.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dexcasa.envs.coin_task import CoinReorientConfig, CoinReorientTracker
from scripts.checkpoints import check_one, load_index
from scripts.study import protocol

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "assets" / "demos" / "traces"
CONDITIONS = ("reserved_combined_0.6", "reserved_combined_1.4")
POLICIES = ("scripted", "failure_aware_curriculum_seed47")
ATOL = 1e-7  # radians, to allow for float32 differences between CPU backends


def load_pair(condition, rows):
    pair = []
    for policy in POLICIES:
        key = f"{policy}__{condition}__1000"
        data = (DEMO / f"{key}.json").read_bytes()
        row = rows[key]
        if sha256(data).hexdigest() != row["record_sha256"]:
            raise ValueError(f"{key}: trace hash mismatch")
        record = json.loads(data)
        if (record["request_id"] != key or record["physical_start_sha256"] != row["start_sha256"]
                or record["outcome"] != row["outcome"]
                or len(record["trace"]) != int(row["control_steps"])):
            raise ValueError(f"{key}: trace disagrees with held-out table")
        pair.append(record)
    if (pair[0]["physical_start_sha256"] != pair[1]["physical_start_sha256"]
            or pair[0]["replay"][0] != pair[1]["replay"][0]):
        raise ValueError(f"{condition}: different initial states")
    return pair


def check_episode(record, actor=None):
    """Reconstruct the 20 hand targets and repeat the original hold decisions."""
    states, trace = record["replay"], record["trace"]
    if len(states) != len(trace) + 1:
        raise ValueError("Expected one initial state and one per control step")
    cfg = CoinReorientConfig()
    pos = np.array(record["settled_position_palm_m"])
    normal = np.array(record["settled_face_normal_palm"])
    tracker = CoinReorientTracker(cfg, normal, pos)
    velocity = normal_rate = np.zeros(3)
    peak = 0.0
    for i, step in enumerate(trace):
        # Independent reconstruction for this fixed script and these four
        # trajectories. None of the four residual targets hit actuator limits.
        t = min(1.0, (i + 1) / 60)
        command = np.array(cfg.hold_qpos)
        command[4] += 0.5 * t**2 * (3 - 2 * t)
        if actor is not None:
            # Six arm joints precede the 20 hand joints in the saved state.
            s = states[i]
            features = np.r_[s["qpos"][6:26], s["qvel"][6:26], pos, normal,
                             tracker.target_normal, velocity, normal_rate,
                             i / cfg.horizon, t, command, tracker.hold_count / cfg.hold_steps]
            action = actor.act(features.astype(np.float32), deterministic=True)[0]
            command[[4, 5, 8, 9]] += action * [0.08, 0.04, 0.08, 0.04]

        error = np.max(np.abs(command - states[i + 1]["ctrl"][6:]))
        if not np.isfinite(error) or error > ATOL:
            raise ValueError(f"Step {i + 1}: hand target error {error} rad")
        peak = max(peak, error)

        info = step["info"]
        new_pos = np.array(info["object_palm_pos"])
        new_normal = np.array(info["face_normal"])
        velocity, normal_rate = (new_pos - pos) * 20, (new_normal - normal) * 20
        pos, normal = new_pos, new_normal
        score = tracker.update(normal, info, i + 1)
        fields = ("physical_valid", "endpoint_valid", "hold_count", "success", "termination_reason")
        if any(score[k] != info[k] for k in fields) or not np.isclose(
                score["angle_goal"], info["angle_goal"], rtol=0, atol=1e-9):
            raise ValueError(f"Step {i + 1}: scoring mismatch")
    return peak


def main():
    with (ROOT / "evaluation/data/heldout.csv").open(newline="") as stream:
        rows = {r["request_id"]: r for r in csv.DictReader(stream)}
    study = protocol()
    base, entries = load_index(study)
    entry = next(c for c in entries
                 if c["method"] == "failure_aware_curriculum" and c["learner_seed"] == 47)
    learner, _, _ = check_one(base, entry, study)
    print("Recorded states only | no physics steps")
    for condition in CONDITIONS:
        baseline, learned = load_pair(condition, rows)
        if learned["checkpoint_sha256"] != entry["sha256"]:
            raise ValueError("Trace references a different checkpoint")
        for record, actor in [(baseline, None), (learned, learner.model)]:
            peak = check_episode(record, actor)
            print(f"μ={record['condition']['friction']}  {record['policy_id']:32} "
                  f"{len(record['trace']):3} steps  {record['outcome']:22} "
                  f"max target error {peak:.2e} rad")


if __name__ == "__main__":
    main()
