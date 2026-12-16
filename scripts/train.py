"""Run a short PPO smoke test or all nine development runs and freeze their selections."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from dexcasa.learning.sampling import ConditionSampler

from .eval_coin_flip import jsonable, save_json
from .study import digest, protocol, run_metadata
from .train_coin_residual import checkpoint_configs, checkpoint_probe, train, validate_checkpoints, validate_domain


def training_plan(study, full):
    """Use disjoint reset ranges across seeds and the same ranges across methods."""
    domain = study["domain"]
    validate_domain(domain)
    split = study["seed_split"]
    if not full:
        # One optimizer update and one development start for the baseline and both checkpoints.
        domain = dict(domain, validation_conditions=domain["validation_conditions"][:1],
                      validation_seeds=domain["validation_seeds"][:1])
        return domain, [dict(method="failure_aware_curriculum", seed=137, reset_seed_start=4_010_000,
                             steps=study["ppo"]["rollout_steps"], eval_every=0)]

    budget = study["budget"]
    jobs = [dict(method=method, seed=seed, reset_seed_start=start,
                 steps=budget["control_steps_per_seed"], eval_every=budget["validation_interval"])
            for seed, start in zip(split["training_learners"], split["training_reset_starts"], strict=True)
            for method in study["samplers"]["methods"]]
    if sum(job["steps"] for job in jobs) != budget["total_training_control_steps"]:
        raise ValueError("Training budget differs from the protocol.")
    return domain, jobs


def select(curve):
    """Highest strict success count on the same development starts, with ties broken by time."""
    if not curve or len({point["requested"] for point in curve}) != 1:
        raise ValueError("Validation requires equally sized panels.")
    return min(curve, key=lambda point: (-point["successes"], point["training_steps"]))


def run_one(root, job, domain, study):
    from dexcasa.envs.coin_reorient import CoinReorientEnv
    from dexcasa.learning.ppo import PPO

    out = root / f"{job['method']}_seed{job['seed']}"
    args = SimpleNamespace(out=out, **job)
    learner = PPO(seed=args.seed)
    residual, reward = checkpoint_configs(learner, {})
    if (jsonable(residual.to_dict()) != study["residual"] or asdict(reward) != study["reward"]
            or asdict(learner.config) != study["ppo"]):
        raise ValueError("Learner defaults differ from the study protocol.")
    sampler = ConditionSampler(args.method, len(domain["training_cells"]), args.seed)
    out.mkdir()
    learner.save(out / "initial.pt", dict(training_steps=0, domain=domain, method=args.method,
                 sampler=sampler.state_dict(), requests=0, simulator_resume=False,
                 residual_config=residual.to_dict(), reward_config=asdict(reward)))
    with closing(CoinReorientEnv(camera_names=(), offscreen_render=False)) as env:
        trained = train(env, learner, domain, args, sampler)
    expected = checkpoint_probe(learner)
    with closing(CoinReorientEnv(camera_names=(), offscreen_render=False)) as env:
        result = validate_checkpoints(env, domain, args, trained, expected)
    save_json(out / "results.json", result)

    curve = result["validation_curve"]
    selected = select(curve)
    step = selected["training_steps"]
    file = out / (f"checkpoint_{step:07d}.pt" if step else "initial.pt")
    return dict(method=args.method, learner_seed=args.seed, training_steps=step,
                path=file.relative_to(root).as_posix(), sha256=digest(file),
                requested=selected["requested"], successes=selected["successes"],
                final_budget_successes=curve[-1]["successes"],
                deterministic_probe=selected["checkpoint_probe"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="train three seeds for each of three samplers")
    parser.add_argument("--plan", action="store_true", help="print the schedule without starting MuJoCo")
    parser.add_argument("--out", type=Path, help="new output directory, defaults to outputs/train-{smoke,full}")
    args = parser.parse_args(argv)
    study = protocol()
    domain, jobs = training_plan(study, args.full)
    out = args.out or Path("outputs/train-full" if args.full else "outputs/train-smoke")
    for job in jobs:
        print(f"{job['method']} seed {job['seed']} | {job['steps']:,} steps | reset seeds from {job['reset_seed_start']}")
    if args.plan:
        return
    if out.exists():
        parser.error(f"Choose a new directory with --out. {out} already exists.")
    try:
        metadata = run_metadata()
    except (ModuleNotFoundError, FileNotFoundError) as exc:
        parser.error(f"{exc} See simulator setup in docs/running.md.")
    out.mkdir(parents=True)
    save_json(out / "plan.json", dict(full=args.full, jobs=jobs, domain=domain, runtime=metadata))
    entries = [run_one(out, job, domain, study) for job in jobs]
    if args.full:
        # Write the selection only after all training and development scoring completes.
        save_json(out / "selection.json", dict(protocol=study, checkpoints=entries))
    print(f"Completed {len(jobs)} training run(s) in {out}")


if __name__ == "__main__":
    main()
