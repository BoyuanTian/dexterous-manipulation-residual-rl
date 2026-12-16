"""Original PPO loop, training ledger and development validation for the 60° task."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import time
import traceback

import numpy as np

from .coin_robustness import RESERVED_COMBINATIONS, augment, config_for_condition, execution_outcome, summarize
from .eval_coin_flip import jsonable, run_episode, save_json


def validate_domain(domain):
    seeds = domain['validation_seeds']
    if (not seeds or any(not isinstance(s, int) or isinstance(s, bool) for s in seeds)
        or len(set(seeds)) != len(seeds) or any(s < 0 or 1000 <= s <= 1019 for s in seeds)):
        raise ValueError('validation seeds must be distinct development seeds; final seeds are prohibited')
    for key in ('training_cells', 'validation_conditions'):
        if not domain[key]:
            raise ValueError(f'empty {key}')
        names = [c['name'] for c in domain[key]]
        if len(set(names)) != len(names):
            raise ValueError('condition names must be distinct')
        for cell in domain[key]:
            friction = np.atleast_1d(cell['friction']).astype(float)
            if len(friction) not in (1, 2) or not np.isfinite(friction).all() or np.min(friction) <= 0 or friction[-1] < friction[0]:
                raise ValueError('friction must be positive scalar or increasing pair')
            if key == 'validation_conditions' and len(friction) != 1:
                raise ValueError('validation conditions require fixed friction')
            if any(not np.isfinite(cell[k]) or cell[k] < 0 for k in ('translation_mm', 'tilt_deg')):
                raise ValueError('pose bounds must be finite and nonnegative')
            for reserved in RESERVED_COMBINATIONS:
                if (friction[0] <= reserved['friction'] <= friction[-1]
                    and cell['translation_mm'] == reserved['translation_mm']
                    and cell['tilt_deg'] == reserved['tilt_deg']):
                    raise ValueError('reserved final-test combination is prohibited')


def sample_condition(cell, rng):
    condition = dict(cell)
    if isinstance(condition['friction'], list):
        condition['friction'] = float(rng.uniform(*condition['friction']))
    return condition


def configure(env, condition):
    """Apply a new request before reset, including actual MuJoCo geom friction."""
    env.config = config_for_condition(condition)
    for gid in env.scene.object_geom_ids:
        env.sim.model.geom_friction[gid] = env.config.coin.friction


class LearnedPolicy:
    def __init__(self, learner, residual_config=None):
        from dexcasa.learning.residual import ResidualCoinController
        self.learner = learner
        self.controller = ResidualCoinController(residual_config)

    def reset(self, obs, env):
        self.env = env
        self.controller.reset(obs, env)

    @property
    def phase(self):
        return self.controller.phase

    def act(self, obs):
        features = self.controller.observation(obs, self.env)
        residual = self.learner.model.act(features, deterministic=True)[0]
        return self.controller.act(obs, residual)


def evaluate(env, learner, domain, out, label, scripted=False, residual_config=None):
    from dexcasa.policies.scripted_coin_reorient import ScriptedCoinReorientPolicy
    destination = out / label
    destination.mkdir()
    rows = []
    start = time.perf_counter()
    for cell in domain['validation_conditions']:
        configure(env, cell)
        for seed in domain['validation_seeds']:
            policy = ScriptedCoinReorientPolicy() if scripted else LearnedPolicy(learner, residual_config)
            row = run_episode(env, policy, seed)
            augment(row, cell, env.start_normal)
            row['reset_control_steps'] = sum(len(a['trace']) for a in row['reset'].get('attempts', []))
            save_json(destination / f"{cell['name']}_{seed}.json", row)
            rows.append(row)
            print(json.dumps(dict(stage=label, condition=cell['name'], seed=seed,
                                  outcome=row['outcome'], length=row['length'])), flush=True)
    result = dict(label=label, requested=len(rows), accepted=sum(r['reset_valid'] for r in rows),
                  successes=sum(r['success'] for r in rows), control_steps=sum(r['length'] for r in rows),
                  reset_control_steps=sum(r['reset_control_steps'] for r in rows), wall_seconds=time.perf_counter() - start,
                  outcome_counts=dict(Counter(r['outcome'] for r in rows)), conditions=summarize(rows))
    result['all_request_success'] = result['successes'] / result['requested']
    result['valid_start_success'] = result['successes'] / result['accepted'] if result['accepted'] else None
    result['reset_acceptance'] = result['accepted'] / result['requested']
    angles = [r['final_angle_goal_degrees'] for r in rows if r['final_angle_goal_degrees'] is not None]
    result['mean_final_angle_goal_degrees'] = float(np.mean(angles)) if angles else None
    if not scripted:
        result['checkpoint_probe'] = checkpoint_probe(learner).tolist()
    save_json(destination / 'summary.json', result)
    if any(r.get('execution_error') for r in rows):
        raise RuntimeError(f'evaluation execution error; inspect {destination}')
    if any(r['reset_attempt_count'] != 1 or r['reset_control_steps'] != 60 for r in rows):
        raise RuntimeError(f'incomplete evaluation reset evidence; inspect {destination}')
    return result


def checkpoint_probe(learner):
    observation = np.linspace(-1, 1, learner.observation_dim, dtype='float32')
    return learner.model.act(observation, deterministic=True)[0]


def checkpoint_configs(learner, metadata):
    """Restore the actuator mapping rather than assuming current module defaults."""
    from dexcasa.learning.residual import OBSERVATION_DIM, ResidualConfig, RewardConfig
    residual = ResidualConfig(**metadata.get('residual_config', {}))
    reward = RewardConfig(**metadata.get('reward_config', {}))
    if learner.observation_dim != OBSERVATION_DIM or learner.action_dim != len(residual.joints):
        raise ValueError('checkpoint dimensions do not match the saved residual adapter')
    if not np.isclose(learner.config.gamma, reward.gamma):
        raise ValueError('checkpoint PPO and reward discounts disagree')
    return residual, reward


class TrainingRequests:
    """Persist the draw before reset and link its final outcome to the sampling history."""

    def __init__(self, out, sampler, learner_seed):
        self.directory = out / 'training_episodes'
        self.directory.mkdir()
        self.history = (out / 'sampling_history.jsonl').open('x')
        self.sampler = sampler
        self.learner_seed = learner_seed
        self.current = None
        self.records = []

    def start(self, draw, reset_seed, condition, step):
        self.current = dict(request=draw['request'], seed=reset_seed, condition=condition,
                            cell_id=draw['cell_id'], sampling=draw, first_training_step=step,
                            length=0, return_=0., reset_valid=False, complete=False,
                            success=False, entered_tolerance=False, physical_valid=True, dropped=False,
                            outcome='incomplete', reset_control_steps=0)
        self.started_at = time.perf_counter()
        self.persist()
        return self.current

    def persist(self):
        save_json(self.directory / f"request_{self.current['request']:05d}.json", self.current)

    def finish(self, outcome):
        row = self.current
        eligible = row['reset_valid'] and row['complete']
        updated = self.sampler.observe(row['cell_id'], outcome) if eligible else False
        row.update(outcome=outcome, window_updated=updated, wall_seconds=time.perf_counter() - self.started_at)
        self.persist()
        history_row = dict(row['sampling'], learner_seed=self.learner_seed, **{key: row[key] for key in (
            'seed', 'first_training_step', 'length', 'reset_valid', 'outcome', 'complete', 'window_updated',
            'success', 'physical_valid', 'entered_tolerance', 'dropped', 'reset_control_steps')})
        self.history.write(json.dumps(jsonable(history_row), allow_nan=False) + '\n')
        self.history.flush()
        # Avoid retaining the large settling traces once their files are durable.
        self.records.append(history_row)
        self.current = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc is not None and self.current is not None:
                self.current.update(error=f'{exc_type.__name__}: {exc}', traceback=''.join(
                    traceback.format_exception(exc_type, exc, tb)), complete=False)
                self.finish('runtime_error' if isinstance(exc, Exception) else 'interrupted')
        finally:
            self.history.close()


def train(env, learner, domain, args, sampler):
    from dexcasa.envs.pick_place import ResetError
    from dexcasa.learning.residual import ResidualCoinController, ResidualReward
    condition_rng = np.random.default_rng(args.seed)
    controller, reward_fn = ResidualCoinController(), ResidualReward()
    if not np.isclose(learner.config.gamma, reward_fn.config.gamma):
        raise ValueError('PPO and potential reward discounts must agree')
    out = args.out
    request = steps = 0
    obs = features = episode = None
    timings = dict(reset_seconds=0., control_seconds=0., inference_seconds=0., update_seconds=0.,
                   checkpoint_seconds=0.)
    update_logs = []
    start = time.perf_counter()
    initial_parameters = {k: v.detach().clone() for k, v in learner.model.state_dict().items()}
    with (TrainingRequests(out, sampler, args.seed) as requests,
          (out / 'transitions.jsonl').open('x') as transition_file,
          (out / 'updates.jsonl').open('x') as update_file):
        while steps < args.steps:
            buffer = {k: [] for k in ('observations', 'latent', 'log_probabilities', 'values',
                                     'rewards', 'next_values', 'terminated', 'boundaries')}
            target = min(learner.config.rollout_steps, args.steps - steps)
            while len(buffer['rewards']) < target:
                if obs is None:
                    if request > max(100, args.steps * 2):
                        raise RuntimeError('too many initialization rejections; retained all requests')
                    draw = sampler.draw()
                    if draw['request'] != request:
                        raise AssertionError('sampler request and training ledger disagree')
                    condition = sample_condition(domain['training_cells'][draw['cell_id']], condition_rng)
                    reset_seed = args.reset_seed_start + request
                    if reset_seed in domain['validation_seeds'] or 1000 <= reset_seed <= 1019:
                        raise ValueError('training reset seed overlaps a protected evaluation seed')
                    episode = requests.start(draw, reset_seed, condition, steps)
                    request += 1
                    configure(env, condition)
                    tick = time.perf_counter()
                    try:
                        obs = env.reset(seed=reset_seed)
                    except ResetError as exc:
                        episode['error'] = str(exc)
                    finally:
                        episode['reset_seconds'] = time.perf_counter() - tick
                        timings['reset_seconds'] += episode['reset_seconds']
                        episode['reset'] = jsonable(env.last_reset)
                        attempts = episode['reset'].get('attempts', [])
                        episode['reset_attempt_count'] = len(attempts)
                        episode['reset_control_steps'] = sum(len(a['trace']) for a in attempts)
                    if episode['reset_attempt_count'] != 1 or episode['reset_control_steps'] != 60:
                        raise AssertionError('exactly one 60-step initialization attempt is required')
                    if obs is None:
                        requests.finish('reset_rejection')
                        continue
                    episode['reset_valid'] = True
                    contacts = {name: values['friction'] for name, values in
                                env.last_reset.get('effective_contacts', {}).items()
                                if 'finger2_' in name or 'finger3_' in name}
                    episode['measured_pinch_contact_friction'] = contacts
                    episode['friction_matches_request'] = bool(contacts) and all(
                        np.allclose(friction[:2], condition['friction'], rtol=0., atol=1e-12)
                        for friction in contacts.values())
                    if not episode['friction_matches_request']:
                        raise AssertionError('effective finger/coin friction differs from request')
                    controller.reset(obs, env)
                    reward_fn.reset()
                    features = controller.observation(obs, env)
                    episode['initial_features'] = features.tolist()
                    episode['settled_face_normal_palm'] = env.start_normal.tolist()
                    # Persist the accepted prefix before any potentially interrupted control.
                    requests.persist()
                tick = time.perf_counter()
                residual, latent, logp, value = learner.model.act(features)
                action = controller.act(obs, residual)
                timings['inference_seconds'] += time.perf_counter() - tick
                tick = time.perf_counter()
                next_obs, task_reward, done, info = env.step(action)
                timings['control_seconds'] += time.perf_counter() - tick
                reward = reward_fn.step(info, residual)
                next_features = controller.observation(next_obs, env, info)
                # The 120-step horizon is part of the observed finite-horizon
                # task. All task ends, including timeout, have zero bootstrap.
                next_value = 0. if done else learner.model.act(next_features, deterministic=True)[3]
                for key, item in dict(observations=features, latent=latent, log_probabilities=logp,
                                      values=value, rewards=reward, next_values=next_value,
                                      terminated=bool(done), boundaries=bool(done)).items():
                    buffer[key].append(item)
                steps += 1
                episode['length'] += 1
                episode['return_'] += reward
                episode['entered_tolerance'] |= info['angle_goal'] <= np.radians(5.)
                episode['physical_valid'] &= info['physical_valid']
                episode['dropped'] |= info['dropped']
                episode['success'] = info['success']
                episode['final_info'] = jsonable(info)
                transition_file.write(json.dumps(jsonable(dict(training_step=steps, request=episode['request'],
                    observation=features, residual=residual, action=action.to_flat(), next_observation=next_features,
                    reward=reward, reward_terms=reward_fn.last_terms, task_reward=task_reward, done=done, info=info))) + '\n')
                transition_file.flush()
                obs, features = next_obs, next_features
                if done or steps == args.steps:
                    outcome = (execution_outcome(episode['success'], episode['physical_valid'], episode['dropped'],
                                                 episode['entered_tolerance']) if done else 'budget_truncation')
                    episode['complete'] = bool(done)
                    requests.finish(outcome)
                    print(json.dumps(dict(stage='train', request=episode['request'], steps=steps,
                                          outcome=episode['outcome'], episode_return=episode['return_'])), flush=True)
                    obs = None
            tick = time.perf_counter()
            metrics = learner.update(buffer)
            elapsed = time.perf_counter() - tick
            timings['update_seconds'] += elapsed
            metrics.update(training_steps=steps, update_seconds=elapsed, wall_seconds=time.perf_counter() - start)
            update_logs.append(metrics)
            update_file.write(json.dumps(metrics) + '\n')
            update_file.flush()
            tick = time.perf_counter()
            learner.save(out / f'checkpoint_{steps:07d}.pt', dict(training_steps=steps, domain=domain,
                residual_config=controller.config.to_dict(), reward_config=asdict(reward_fn.config),
                sampler=sampler.state_dict(), method=args.method, condition_rng=jsonable(condition_rng.bit_generator.state),
                requests=request, simulator_resume=False, note='Inference reload. Simulator state is not serialized.'))
            timings['checkpoint_seconds'] += time.perf_counter() - tick
            print(json.dumps(dict(stage='update', **metrics)), flush=True)
    wall = time.perf_counter() - start
    difference = float(np.sqrt(sum(float((v - initial_parameters[k]).square().sum())
                                  for k, v in learner.model.state_dict().items())))
    records = requests.records
    complete = [r for r in records if r.get('complete')]
    result = dict(training_steps=steps, optimizer_updates=learner.updates, requested=request,
                  accepted=sum(r['reset_valid'] for r in records), completed_episodes=len(complete),
                  successes=sum(r['success'] for r in complete),
                  outcome_counts=dict(Counter(r['outcome'] for r in records)),
                  reset_control_steps=sum(r['reset_control_steps'] for r in records), wall_seconds=wall,
                  end_to_end_control_steps_per_second=steps / wall,
                  control_only_steps_per_second=steps / timings['control_seconds'], timings=timings,
                  parameter_l2_change=difference,
                  checkpoint=f'checkpoint_{steps:07d}.pt', updates=update_logs)
    save_json(out / 'training_summary.json', result)
    return result


def validate_checkpoints(env, domain, args, trained, expected_probe):
    """Score independent inference copies after training, preserving the caller's Torch RNG."""
    import torch
    from dexcasa.learning.ppo import PPO

    with torch.random.fork_rng(devices=[]):
        scripted = evaluate(env, None, domain, args.out, 'scripted', scripted=True)
        curve = []
        intermediate = list(range(args.eval_every, args.steps, args.eval_every)) if args.eval_every else []
        for step in [0, *intermediate, args.steps]:
            label = 'before' if step == 0 else 'after' if step == args.steps else f'validation_{step:07d}'
            checkpoint = 'initial.pt' if step == 0 else f'checkpoint_{step:07d}.pt'
            saved, metadata = PPO.load(args.out / checkpoint)
            if metadata['training_steps'] != step:
                raise ValueError(f'checkpoint {checkpoint} has a different training step')
            residual, _ = checkpoint_configs(saved, metadata)
            point = evaluate(env, saved, domain, args.out, label, residual_config=residual)
            curve.append(dict(training_steps=step, **point))
            save_json(args.out / 'learning_curve.json', curve)
    if not np.array_equal(curve[-1]['checkpoint_probe'], expected_probe):
        raise AssertionError('checkpoint reload changed deterministic actions')
    return dict(scripted=scripted, before=curve[0], training=trained, after=curve[-1],
                checkpoint_reload_exact=True, checkpoint_probe=expected_probe.tolist(),
                validation_curve=curve, evaluation_wall_seconds=scripted['wall_seconds'] + sum(
                    p['wall_seconds'] for p in curve),
                evaluation_control_steps=scripted['control_steps'] + sum(p['control_steps'] for p in curve),
                evaluation_reset_control_steps=scripted['reset_control_steps'] + sum(p['reset_control_steps'] for p in curve))
