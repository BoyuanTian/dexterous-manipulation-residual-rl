"""Test inference isolation with stand-in environments and real PyTorch checkpoints."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import train as workflow
from scripts import train_coin_residual as runner

torch = pytest.importorskip("torch")


def test_validation_cannot_change_trained_sampler_model_simulator_or_random_stream(tmp_path, monkeypatch):
    contexts = []
    training_state = {}
    panel_probes = {}

    class Environment:
        def __init__(self, **kwargs):
            self.closed = False
            contexts.append(self)

        def close(self):
            self.closed = True

    def train(env, learner, domain, args, sampler):
        assert env is contexts[0]
        draw = sampler.draw()
        sampler.observe(draw["cell_id"], "drop")
        for step, bias in [(256, -0.3), (512, 0.7)]:
            with torch.no_grad():
                learner.model.actor[-1].bias.fill_(bias)
            learner.save(args.out / f"checkpoint_{step:07d}.pt", {"training_steps": step})
        torch.rand(7)
        training_state.update(
            learner=learner, sampler=sampler, sampler_state=sampler.state_dict(),
            parameters=deepcopy(learner.model.state_dict()),
            numpy_rng=deepcopy(learner.rng.bit_generator.state), torch_rng=torch.get_rng_state().clone(),
        )
        return {"training_steps": 512}

    def score(env, learner, domain, out, label, **kwargs):
        assert contexts[0].closed and env is contexts[1] and not env.closed
        result = {"wall_seconds": 0., "control_steps": 0, "reset_control_steps": 0,
                  "requested": 1, "successes": int(label != "before")}
        torch.rand(8)
        if learner is not None:
            assert learner is not training_state["learner"]
            probe = runner.checkpoint_probe(learner).tolist()
            result["checkpoint_probe"] = panel_probes[label] = probe
            # Deliberately mutate the inference copy and consume its RNG.
            learner.rng.random()
            with torch.no_grad():
                learner.model.actor[-1].bias.fill_(9.)
        return result

    monkeypatch.setitem(sys.modules, "dexcasa.envs.coin_reorient", SimpleNamespace(CoinReorientEnv=Environment))
    monkeypatch.setattr(workflow, "train", train)
    monkeypatch.setattr(runner, "evaluate", score)
    study = workflow.protocol()
    job = dict(method="failure_aware_curriculum", seed=714, reset_seed_start=2000,
               steps=512, eval_every=256)
    selected = workflow.run_one(tmp_path, job, study["domain"], study)
    output = tmp_path / "failure_aware_curriculum_seed714"
    assert selected["training_steps"] == 256  # Both trained checkpoints tied.

    assert len(contexts) == 2 and all(env.closed for env in contexts)
    assert torch.equal(torch.get_rng_state(), training_state["torch_rng"])
    learner = training_state["learner"]
    for name, param in learner.model.state_dict().items():
        assert torch.equal(training_state["parameters"][name], param)
    assert learner.rng.bit_generator.state == training_state["numpy_rng"]
    assert training_state["sampler"].state_dict() == training_state["sampler_state"]
    curve = json.loads((output / "learning_curve.json").read_text())
    assert [point["training_steps"] for point in curve] == [0, 256, 512]
    for label, bias in [("before", 0.), ("validation_0000256", -0.3), ("after", 0.7)]:
        np.testing.assert_allclose(panel_probes[label], np.full(4, np.tanh(bias)), atol=1e-7)
