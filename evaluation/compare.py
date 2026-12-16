"""Recompute the thesis tables from the two public request logs, without a simulator."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path
from statistics import mean, stdev
from typing import Optional


DATA = Path(__file__).resolve().parent / "data"
METHODS = ("uniform", "success_rate_curriculum", "failure_aware_curriculum")
SEEDS = ("31", "47", "89")
STEPS = tuple(range(0, 65537, 8192))
GROUPS = {
    "familiar_training": ("nominal", "friction_0.6", "friction_1.8", "combined_0.8"),
    "other_single_factor": ("friction_0.8", "friction_1.4", "translation_0.5mm", "tilt_3deg"),
    "reserved_combinations": ("reserved_combined_0.6", "reserved_combined_1.4"),
}
DEV_STARTS = set(product(GROUPS["familiar_training"], map(str, range(100, 104))))
TEST_STARTS = set(product(chain.from_iterable(GROUPS.values()), map(str, range(1000, 1020))))


def load_rows(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def grouped(rows, *keys):
    """Index records by a tuple of column values, preserving their original order."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return dict(groups)


def successes(rows):
    return sum(row["success"] == "True" for row in rows)


def check_starts(rows, expected, seed_key):
    starts = {(r["condition"], r[seed_key]) for r in rows}
    if len(rows) != len(expected) or starts != expected:
        raise ValueError("Missing, duplicate or unexpected condition–seed pairs")
    for r in rows:
        # Every reset in both archived panels succeeded. Never silently drop a rejection.
        if r["accepted"] != "True" or r["success"] != str(r["outcome"] == "success"):
            raise ValueError(f"Inconsistent result for {r['condition']} seed {r[seed_key]}")


@dataclass(frozen=True)
class Run:
    counts: tuple[int, ...]
    selected: int
    auc: float
    first_hit: Optional[int]
    next_count: Optional[int]


def development(rows):
    """Choose the earliest maximum on 16 fixed starts, without consulting test data."""
    runs = grouped(rows, "method", "learner_seed")
    if set(runs) != set(product(METHODS, SEEDS)):
        raise ValueError("Expected three learner seeds for each of three methods")
    result = {}
    baseline = None
    for key, run in runs.items():
        panels = {step: batch for (step,), batch in grouped(run, "training_steps").items()}
        if set(panels) != {""} | set(map(str, STEPS)):
            raise ValueError(f"Unexpected development schedule for {key}")
        for batch in panels.values():
            check_starts(batch, DEV_STARTS, "reset_seed")

        # The scripted repeat has no training step. Step zero is the untrained policy.
        for step in ("", "0"):
            outcomes = {(r["condition"], r["reset_seed"]): r["outcome"] for r in panels[step]}
            if baseline is None:
                baseline = outcomes
            if outcomes != baseline:
                raise ValueError(f"Script and zero-residual outcomes differ for {key}")
        counts = tuple(successes(panels[str(step)]) for step in STEPS)
        selected = STEPS[counts.index(max(counts))]
        for step, batch in panels.items():
            flags = str(step == str(selected)), str(step == str(STEPS[-1]))
            if any((r["is_selected"], r["is_final"]) != flags for r in batch):
                raise ValueError(f"Checkpoint flags disagree with selection for {key}")

        # Equal step intervals reduce normalized trapezoidal AUC to a weighted mean.
        area = sum(counts) - (counts[0] + counts[-1]) / 2
        auc = area / ((len(STEPS) - 1) * len(DEV_STARTS))
        first = following = None
        for i, n in enumerate(counts):
            if n / len(DEV_STARTS) >= 0.90:
                first = STEPS[i]
                if i + 1 < len(STEPS):
                    following = counts[i + 1]
                break
        result[key] = Run(counts, selected, auc, first, following)
    return result


def heldout(rows, runs):
    """Check the frozen policies and physical start pairing before pooling outcomes."""
    policies = grouped(rows, "method", "learner_seed")
    if set(policies) != set(runs) | {("scripted", "")}:
        raise ValueError("Expected the script and nine selected policies")
    strata = {c: g for g, conditions in GROUPS.items() for c in conditions}
    digests = {}
    for (method, seed), batch in policies.items():
        check_starts(batch, TEST_STARTS, "seed")
        policy = f"{method}_seed{seed}" if seed else "scripted"
        step = str(runs[method, seed].selected) if seed else ""
        for r in batch:
            start = r["condition"], r["seed"]
            if r["policy_id"] != policy or r["training_steps"] != step:
                raise ValueError(f"Wrong frozen policy for {r['request_id']}")
            if r["request_id"] != "__".join((policy, *start)) or r["group"] != strata[start[0]]:
                raise ValueError(f"Unexpected request identity or group for {r['request_id']}")
            if digests.setdefault(start, r["start_sha256"]) != r["start_sha256"]:
                raise ValueError(f"Unmatched physical start for {start}")
            if r["physical_valid"] != "True" or r["outcome"] != classify(r):
                raise ValueError(f"Outcome disagrees with recorded flags for {r['request_id']}")
    if len(set(digests.values())) != len(TEST_STARTS):
        raise ValueError("Physical starts are not distinct across condition–seed pairs")
    return policies


def classify(r):
    """Cross-check the four observed labels using the archived episode summaries."""
    if int(r["max_hold_count"]) == 10:
        if (r["dropped"] != "False" or r["entered_tolerance"] != "True"
                or not 0 <= float(r["final_angle_error_deg"]) <= 5):
            raise ValueError(f"Inconsistent hold for {r['request_id']}")
        return "success"
    if r["dropped"] == "True":
        return "drop"
    return "hold_failure" if r["entered_tolerance"] == "True" else "insufficient_rotation"


def paired(rows, script):
    """Count learned-only and script-only successes, reusing the script per learner."""
    reference = {r["start_sha256"]: r["success"] for r in script}
    disagreements = Counter(
        r["success"] for r in rows if r["success"] != reference[r["start_sha256"]]
    )
    return disagreements["True"], disagreements["False"]


def score(rows):
    return f"{successes(rows)}/{len(rows)}"


def main():
    runs = development(load_rows("development"))
    rows = load_rows("heldout")
    policies = heldout(rows, runs)
    baseline = next(iter(runs.values())).counts[0]
    print(f"Development   Script {baseline}/16 (constant AUC {baseline / 16:.4f})")
    print("Method                    AUC mean ± SD      ≥15/16    Selected    Last")
    for method in METHODS:
        group = [runs[method, s] for s in SEEDS]
        auc = [r.auc for r in group]
        hits = sum(r.first_hit is not None for r in group)
        selected = sum(max(r.counts) for r in group)
        last = sum(r.counts[-1] for r in group)
        print(f"{method:25} {mean(auc):.4f} ± {stdev(auc):.4f}     {hits}/3"
              f"       {selected}/48       {last}/48")
    print("\nDevelopment checkpoints in control steps")
    print("Method                    Seed   Selected   First ≥15/16   Next score")
    for (method, seed), run in runs.items():
        hit = "—" if run.first_hit is None else str(run.first_hit)
        after = "—" if run.next_count is None else f"{run.next_count}/16"
        print(f"{method:25} {seed:6} {run.selected:8}   {hit:>12}   {after:>10}")

    print(f"\nHeld-out    {len(rows)} accepted requests on {len(TEST_STARTS)} shared starts")
    print("Method                    Success    Rate     Drop   Hold   Miss   Wins/Losses vs script")
    methods = ("scripted", *METHODS)
    by_method = {m: batch for (m,), batch in grouped(rows, "method").items()}
    for method in methods:
        batch = by_method[method]
        c = Counter(r["outcome"] for r in batch)
        wins, losses = paired(batch, by_method["scripted"])
        pair = "—" if method == "scripted" else f"{wins}/{losses}"
        print(f"{method:25} {score(batch):9} {successes(batch) / len(batch):6.1%} "
              f"{c['drop']:7} {c['hold_failure']:6} {c['insufficient_rotation']:6}   {pair}")
    print("\nHeld-out success by learner seed (31, 47, 89)")
    for method in METHODS:
        print(f"{method:25}", "   ".join(score(policies[method, s]) for s in SEEDS))
    print("\nHeld-out success by group and condition")
    print("                         Script    Uniform   Success rate   Failure aware")
    for group, conditions in GROUPS.items():
        for label in (group, *conditions):
            key = "group" if label == group else "condition"
            name = label if key == "group" else f"  {label}"
            values = [score([r for r in by_method[m] if r[key] == label]) for m in methods]
            print(f"{name:24} {values[0]:9} {values[1]:9} {values[2]:14} {values[3]}")


if __name__ == "__main__":
    main()
