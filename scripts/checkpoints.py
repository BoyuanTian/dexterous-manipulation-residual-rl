"""Verify all nine policy files and run a deterministic CPU inference probe."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .eval_coin_flip import jsonable
from .study import CONFIGS, ROOT, digest, protocol, read
from .train_coin_residual import checkpoint_probe


def load_index(study, runs=None):
    """Use only the archived selection or a complete training set frozen in a new run."""
    if runs is None:
        base = ROOT
        index = read(ROOT / "checkpoints/index.json")
        original = read(CONFIGS / "coin_residual_frozen_checkpoints.json")
        for entry, source in zip(index["checkpoints"], original["checkpoints"], strict=True):
            if {**entry, "path": source["path"]} != source:
                raise ValueError("The public index differs from the original freeze.")
    else:
        base = runs
        index = read(base / "selection.json")
        if index["protocol"] != study:
            raise ValueError("The retraining protocol differs from the evaluation protocol.")

    expected = {(m, s) for m in study["samplers"]["methods"] for s in study["seed_split"]["training_learners"]}
    entries = index["checkpoints"]
    if len(entries) != len(expected) or {(r["method"], r["learner_seed"]) for r in entries} != expected:
        raise ValueError("Expected one checkpoint per method and training seed.")
    for entry in entries:
        if entry["training_steps"] not in study["budget"]["validation_steps"]:
            raise ValueError("Checkpoint is outside the validation schedule.")
    return base, entries


def check_one(base, entry, study, *, exact=False):
    """Check identity and experiment settings before accepting an inference result."""
    from dexcasa.learning.ppo import PPO

    path = (base / entry["path"]).resolve()
    if not path.is_relative_to(base.resolve()) or digest(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint path or SHA-256 mismatch for {entry['path']}")
    model, metadata = PPO.load(path)
    if (model.seed != entry["learner_seed"] or metadata["method"] != entry["method"]
            or metadata["training_steps"] != entry["training_steps"] or metadata["domain"] != study["domain"]
            or model.observation_dim != study["observation"]["dim"]
            or model.action_dim != len(study["residual"]["joints"])
            or jsonable(metadata["residual_config"]) != study["residual"]
            or metadata["reward_config"] != study["reward"] or asdict(model.config) != study["ppo"]):
        raise ValueError(f"Checkpoint configuration mismatch for {entry['path']}")

    model.model.eval()
    predicted = checkpoint_probe(model)
    expected = np.asarray(entry["deterministic_probe"], dtype=np.float64)
    if expected.shape != predicted.shape:
        raise ValueError("Unexpected action shape in the probe.")
    error = float(np.max(np.abs(predicted - expected)))
    # This probe uses normalized actions in [-1, 1]. CPU kernels can differ
    # slightly across platforms. The original panel compared values exactly.
    tolerance = 0.0 if exact else np.finfo(np.float32).eps
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"Probe mismatch for {entry['path']} (max absolute error {error:.3g})")
    return model, metadata, error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true", help="require identical probe values")
    parser.add_argument("--runs", type=Path, help="use a completed scripts.train --full output")
    args = parser.parse_args(argv)
    study = protocol()
    base, entries = load_index(study, args.runs)
    errors = []
    for entry in entries:
        _, _, error = check_one(base, entry, study, exact=args.exact)
        errors.append(error)
        print(f"{entry['method']} seed {entry['learner_seed']}, step {entry['training_steps']:,}"
              f" | SHA-256 and configuration OK | max absolute probe error {error:.3g}")
    print(f"Verified {len(entries)} checkpoints. Largest absolute probe error {max(errors):.3g}.")


if __name__ == "__main__":
    main()
