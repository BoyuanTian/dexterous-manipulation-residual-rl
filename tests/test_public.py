"""Checks for the portable runners, including archived starts and actual checkpoint inference."""
import csv
import json

import numpy as np
import pytest

from scripts import checkpoints, evaluate, train
from scripts.study import ROOT, protocol, read


def test_all_methods_share_training_seed_ranges():
    study = protocol()
    domain, jobs = train.training_plan(study, full=True)
    assert len(jobs) == 9 and sum(j["steps"] for j in jobs) == 589824
    assert len(domain["validation_seeds"]) * len(domain["validation_conditions"]) == 16
    for seed, reset_start in [(31, 10000), (47, 1010000), (89, 2010000)]:
        sub = [j for j in jobs if j["seed"] == seed]
        assert {j["method"] for j in sub} == set(study["samplers"]["methods"])
        assert all(j["reset_seed_start"] == reset_start and j["eval_every"] == 8192 for j in sub)
    smoke, small = train.training_plan(study, full=False)
    assert len(small) == 1 and small[0]["steps"] == 256
    assert smoke["validation_seeds"] == [100] and len(smoke["training_cells"]) == 4
    assert study == protocol()


def test_panel_covers_exactly_the_archived_requests():
    study = protocol()
    _, entries = checkpoints.load_index(study)
    policies, starts = evaluate.panel(study, entries, full=True, high_friction=False)
    planned = {f"{p}__{cell['name']}__{seed}" for p in policies for cell, seed in starts}
    with (ROOT / "evaluation/data/heldout.csv").open(newline="") as stream:
        archived = {r["request_id"] for r in csv.DictReader(stream)}
    assert len(planned) == 2000 and planned == archived


@pytest.mark.parametrize("high", [False, True])
def test_example_starts_match_the_original_trajectory_digests(high):
    study = protocol()
    _, entries = checkpoints.load_index(study)
    policies, starts = evaluate.panel(study, entries, full=False, high_friction=high)
    [(cell, seed)] = starts
    assert cell["friction"] == (1.4 if high else 0.6)
    assert list(policies) == ["scripted", "failure_aware_curriculum_seed47"]
    reference = None
    for key in policies:
        record = read(ROOT / "assets/demos/traces" / f"{key}__{cell['name']}__{seed}.json")
        assert record["checkpoint_sha256"] == policies[key]["sha256"]
        assert record["physical_start_sha256"] == evaluate.physical_fingerprint(record)
        evaluate.check_record(record, reference)
        reference = record["physical_start_sha256"]
    with pytest.raises(ValueError, match="Physical start"):
        evaluate.check_record(record, "different start")


@pytest.mark.parametrize("cli", [train, evaluate])
def test_plan_has_no_writes_and_real_runs_refuse_existing_output(cli, tmp_path):
    target = tmp_path / "fresh"
    cli.main(["--plan", "--full", "--out", str(target)])
    assert not target.exists()
    target.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli.main(["--out", str(target)])
    assert exc.value.code == 2 and not list(target.iterdir())


def test_incomplete_retraining_cannot_be_used_for_evaluation(tmp_path):
    study = protocol()
    _, entries = checkpoints.load_index(study)
    (tmp_path / "selection.json").write_text(json.dumps(dict(protocol=study, checkpoints=entries[:-1])))
    with pytest.raises(ValueError, match="one checkpoint"):
        checkpoints.load_index(study, tmp_path)


def test_pretrained_cpu_inference_and_integrity_checks(monkeypatch):
    pytest.importorskip("torch")
    study = protocol()
    base, entries = checkpoints.load_index(study)
    for entry in entries:
        _, _, error = checkpoints.check_one(base, entry, study)
        assert error <= np.finfo(np.float32).eps
    with pytest.raises(ValueError, match="Probe mismatch"):
        checkpoints.check_one(base, dict(entries[0], deterministic_probe=[0.] * 4), study)

    # A bad digest must stop the loader before any bytes reach torch.load.
    from dexcasa.learning.ppo import PPO
    monkeypatch.setattr(PPO, "load", lambda _: pytest.fail("Loaded unverified bytes"))
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoints.check_one(base, dict(entries[0], sha256="0" * 64), study)


@pytest.mark.parametrize("method", ["uniform", "success_rate_curriculum", "failure_aware_curriculum"])
def test_one_update_with_fixed_observations(method, tmp_path, monkeypatch):
    """Exercise the real training loop and reload with no physics and no performance claim."""
    import sys
    from types import SimpleNamespace as State

    pytest.importorskip("scipy")
    pytest.importorskip("torch")
    from dexcasa.interfaces import ActionSpec

    class FixedState:
        def __init__(self, **kwargs):
            names = tuple(f"finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5))
            self.hand = State(joint_names=names)
            self.action_spec = ActionSpec(hand_joint_names=names)
            self._home_pos, self._home_rot = np.zeros(3), np.eye(3)
            self.arm_name, self.control_freq = "right", 20.
            controller = State(origin_ori=np.eye(3), input_ref_frame="base")
            self._robot = State(part_controllers={"right": controller})
            self.scene = State(object_geom_ids=[0])
            self.sim = State(model=State(geom_friction=np.ones((1, 3))),
                             data=State(qpos=np.zeros(26), qvel=np.zeros(26), time=0.,
                                        ctrl=np.zeros(26), act=np.empty(0)))
            self.obs = State(eef_pos=np.zeros(3), eef_quat=np.array([0., 0., 0., 1.]),
                             hand_qpos=np.zeros(20), hand_qvel=np.zeros(20),
                             object_pos=np.array([[.04, .02, .13]]),
                             object_quat=np.array([[0., 0., 0., 1.]]))

        def palm_pose(self):
            return np.zeros(3), np.eye(3)

        def reset(self, seed):
            mu = self.config.coin.friction[0]
            self.last_reset = dict(attempts=[dict(trace=[{}] * 60)],
                                   effective_contacts={"finger2_mock": dict(friction=[mu, mu])})
            self.hand_rest_qpos = np.zeros(20)
            self.start_normal = np.array([0., 0., 1.])
            self.target_normal = np.array([0., np.sqrt(.75), .5])
            self.task_state = State(hold_count=0)
            self.steps = 0
            return self.obs

        def step(self, action):
            self.steps += 1
            # Force more than four completed episodes so each sampler leaves warm-up.
            done = self.steps == 47
            info = dict(angle_goal=np.pi / 3, physical_valid=True, dropped=done,
                        success=False, hold_count=0, max_hold_count=0, supported=not done,
                        termination_reason="drop" if done else "running", face_rotation=0.,
                        episode_peak_penetration=0., episode_peak_excluded_cross_digit_intersection=0.)
            return self.obs, 0., done, info

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "dexcasa.envs.coin_reorient", State(CoinReorientEnv=FixedState))
    study = protocol()
    domain, [job] = train.training_plan(study, full=False)
    chosen = train.run_one(tmp_path, dict(job, method=method), domain, study)
    folder = tmp_path / f"{method}_seed{job['seed']}"
    result = read(folder / "results.json")
    assert result["training"]["optimizer_updates"] == 1
    assert result["training"]["parameter_l2_change"] > 0.
    assert result["training"]["outcome_counts"] == {"drop": 5, "budget_truncation": 1}
    assert len((folder / "transitions.jsonl").read_text().splitlines()) == 256
    assert result["checkpoint_reload_exact"] and len(result["validation_curve"]) == 2
    assert chosen["training_steps"] == 0  # No successes, so the first checkpoint wins the tie.
