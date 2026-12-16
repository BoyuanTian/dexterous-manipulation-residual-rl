"""Numerical PPO checks independent of expensive simulation."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from dexcasa.learning.ppo import PPO, advantages


def test_gae_bootstraps_truncation_but_never_crosses_episode_boundary():
    adv, ret = advantages([1, 2], [3, 4], [10, 20], [False, True], [True, True], .9, .95)
    np.testing.assert_allclose(adv, [7, -2])
    np.testing.assert_allclose(ret, [10, 2])


def test_zero_mean_and_squash_log_probability():
    ppo = PPO(3, 2)
    obs = np.zeros(3)
    action, _, _, _ = ppo.model.act(obs, deterministic=True)
    np.testing.assert_array_equal(action, 0)
    z = torch.tensor([.2, -.3])
    expected = (ppo.model.distribution(torch.zeros(3)).log_prob(z)
                - torch.log(1 - torch.tanh(z)**2)).sum()
    torch.testing.assert_close(ppo.model.log_probability(torch.zeros(3), z), expected)
    assert torch.isfinite(ppo.model.log_probability(torch.zeros(3), torch.tensor([100., -100.])))


def test_real_update_and_checkpoint_rng_roundtrip(tmp_path):
    ppo = PPO(3, 2, seed=7)
    observations = np.random.default_rng(4).normal(size=(32, 3)).astype('float32')
    sampled = [ppo.model.act(obs) for obs in observations]
    initial = {k: v.clone() for k, v in ppo.model.state_dict().items()}
    buffer = dict(observations=observations, latent=[x[1] for x in sampled],
                  log_probabilities=[x[2] for x in sampled], values=[x[3] for x in sampled],
                  rewards=np.linspace(-1, 1, 32), next_values=np.zeros(32),
                  terminated=np.ones(32), boundaries=np.ones(32))
    metrics = ppo.update(buffer)
    assert metrics['update'] == 1
    assert any(not torch.equal(initial[k], v) for k, v in ppo.model.state_dict().items())
    path = tmp_path / 'checkpoint.pt'
    ppo.save(path, {'steps': 32})
    expected = ppo.model.act(observations[0])
    reloaded, metadata = PPO.load(path)
    actual = reloaded.model.act(observations[0])
    assert metadata == {'steps': 32} and reloaded.updates == 1
    for a, b in zip(expected, actual):
        np.testing.assert_array_equal(a, b)
    assert reloaded.optimizer.state_dict()['state']
    with pytest.raises(FileExistsError):
        ppo.save(path)


def test_reloaded_adapter_uses_saved_joint_bounds_and_checks_dimensions():
    from scripts.train_coin_residual import checkpoint_configs
    ppo = PPO()
    config, reward = checkpoint_configs(ppo, {'residual_config': {'bounds': [.01, .02, .03, .04]}})
    np.testing.assert_array_equal(config.bounds, [.01, .02, .03, .04])
    assert reward.gamma == ppo.config.gamma
    with pytest.raises(ValueError, match='dimensions'):
        checkpoint_configs(PPO(action_dim=2), {})
    with pytest.raises(ValueError, match='discounts'):
        checkpoint_configs(ppo, {'reward_config': {'gamma': .9}})
