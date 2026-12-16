"""Run a matched pair of policies or repeat the full panel in a new directory."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path

from .checkpoints import check_one, load_index
from .coin_robustness import augment
from .eval_coin_flip import run_episode, save_json
from .study import protocol, run_metadata
from .train_coin_residual import LearnedPolicy, checkpoint_configs, configure


def panel(study, entries, full, high_friction):
    """The two small runs use the same starts as the archived videos."""
    settings = study["final_panel"]
    cells, seeds = settings["conditions"], settings["seeds"]
    if not full:
        name = "reserved_combined_1.4" if high_friction else "reserved_combined_0.6"
        cells = [next(c for c in cells if c["name"] == name)]
        seeds = [1000]
        entries = [next(p for p in entries if p["method"] == "failure_aware_curriculum" and p["learner_seed"] == 47)]
    policies = {"scripted": dict(method="scripted", learner_seed=None, training_steps=None, sha256=None)}
    for entry in entries:
        policies[f"{entry['method']}_seed{entry['learner_seed']}"] = entry
    starts = [(cell, seed) for cell in cells for seed in seeds]
    if len({(cell["name"], seed) for cell, seed in starts}) != len(starts):
        raise ValueError("Duplicate condition and seed pair.")
    if full and (len(policies) != settings["policies"] or len(starts) != settings["requests_per_policy"]
                 or len(starts) * len(policies) != settings["total_requests"]):
        raise ValueError("The evaluation panel differs from the protocol.")
    return policies, starts


@contextmanager
def measured_steps(env):
    """Count completed scene calls independently of the task's control-step log."""
    counts = Counter()
    original = env.scene.step

    def step(*args, **kwargs):
        phase = "settling" if env.task_state is None else "policy"
        result = original(*args, **kwargs)
        counts[phase] += 1
        return result

    env.scene.step = step
    try:
        yield counts
    finally:
        env.scene.step = original


def physical_fingerprint(row):
    if not row["replay"] or not row["reset"].get("attempts"):
        return None
    physical = [row["condition"], row["seed"], row["coin_geom_friction"], row["reset"], row["replay"][0],
                row["settled_face_normal_palm"]]
    return hashlib.sha256(json.dumps(physical, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_request(env, cell, seed, policy_id, entry, model_config):
    from dexcasa.policies.scripted_coin_reorient import ScriptedCoinReorientPolicy

    model, residual = model_config
    actor = ScriptedCoinReorientPolicy() if model is None else LearnedPolicy(model, residual)
    configure(env, cell)
    env.last_reset = {}
    env.task_state = None
    friction = [env.sim.model.geom_friction[g].tolist() for g in env.scene.object_geom_ids]
    with measured_steps(env) as counts:
        row = run_episode(env, actor, seed)
    augment(row, cell, env.start_normal)
    row.update(request_id=f"{policy_id}__{cell['name']}__{seed}", policy_id=policy_id,
               method=entry["method"], learner_seed=entry["learner_seed"],
               training_steps=entry["training_steps"], checkpoint_sha256=entry["sha256"],
               coin_geom_friction=friction,
               reset_control_steps=sum(len(a["trace"]) for a in row["reset"].get("attempts", [])),
               actual_settling_steps=counts["settling"], actual_policy_steps=counts["policy"])
    row["physical_start_sha256"] = physical_fingerprint(row)
    return row


def check_record(row, reference):
    request_id = row["request_id"]
    if row.get("execution_error"):
        raise RuntimeError(f"{request_id} failed. See the saved request for the traceback.")
    if (row["reset_attempt_count"] != 1 or row["reset_control_steps"] != 60
            or row["actual_settling_steps"] != 60 or row["actual_policy_steps"] != row["length"]
            or not row["physical_start_sha256"]):
        raise ValueError(f"Initialization or control accounting mismatch for {request_id}")
    if reference is not None and reference != row["physical_start_sha256"]:
        raise ValueError(f"Physical start differs across policies for {request_id}")


def evaluate(env, policies, starts, models, out):
    """Persist each request before checking it. A partial run never gets a summary."""
    outcomes = {p["method"]: Counter() for p in policies.values()}
    for cell, seed in starts:
        reference = None
        for key, entry in policies.items():
            row = run_request(env, cell, seed, key, entry, models[key])
            save_json(out / "requests" / f"{row['request_id']}.json", row)
            check_record(row, reference)
            reference = row["physical_start_sha256"]
            outcomes[entry["method"]][row["outcome"]] += 1
            print(f"{row['request_id']} | {row['outcome']} | {row['length']} steps", flush=True)

    summary = {}
    for method, counts in outcomes.items():
        total = sum(counts.values())
        successes = counts["success"]
        summary[method] = dict(requested=total, accepted=total - counts["reset_rejection"],
                               successes=successes, strict_success_rate=successes / total, outcomes=counts)
        print(f"{method}: {successes}/{total} ({successes / total:.1%})")
    save_json(out / "summary.json", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--high-friction", action="store_true", help="run the μ=1.4 pair instead of μ=0.6")
    mode.add_argument("--full", action="store_true", help="evaluate ten policies on 200 matched starts")
    parser.add_argument("--plan", action="store_true", help="print the schedule without starting MuJoCo")
    parser.add_argument("--exact", action="store_true", help="require identical checkpoint probe values")
    parser.add_argument("--runs", type=Path, help="use a completed scripts.train --full output")
    parser.add_argument("--out", type=Path, help="new directory for the manifest, request traces and summary")
    args = parser.parse_args(argv)
    study = protocol()
    base, entries = load_index(study, args.runs)
    policies, starts = panel(study, entries, args.full, args.high_friction)
    name = "full" if args.full else "high" if args.high_friction else "low"
    out = args.out or Path(f"outputs/eval-{name}")
    print(f"{len(policies)} policies x {len(starts)} starts = {len(policies) * len(starts)} requests")
    if args.plan:
        for cell in dict.fromkeys(c["name"] for c, _ in starts):
            print(cell, [seed for c, seed in starts if c["name"] == cell])
        return
    if out.exists():
        parser.error(f"Choose a new directory with --out. {out} already exists.")
    try:
        metadata = run_metadata()
    except (ModuleNotFoundError, FileNotFoundError) as exc:
        parser.error(f"{exc} See simulator setup in docs/running.md.")
    from dexcasa.envs.coin_reorient import CoinReorientEnv

    models = {"scripted": (None, None)}
    errors = {}
    for key, entry in policies.items():
        if key != "scripted":
            model, saved, errors[key] = check_one(base, entry, study, exact=args.exact)
            residual, _ = checkpoint_configs(model, saved)
            models[key] = (model, residual)
    out.mkdir(parents=True)
    save_json(out / "manifest.json", dict(mode=name, pretrained=args.runs is None, policies=policies,
              starts=starts, max_absolute_probe_errors=errors, exact=args.exact, runtime=metadata))
    with closing(CoinReorientEnv(camera_names=(), offscreen_render=False)) as env:
        evaluate(env, policies, starts, models, out)
    print(f"Saved simulation results in {out}")


if __name__ == "__main__":
    main()
