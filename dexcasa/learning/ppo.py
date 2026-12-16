"""Small CPU PPO implementation for bounded continuous residual actions.

The policy stores pre-tanh samples so probability ratios remain numerically
stable near the bounds. Checkpoints include optimizer and random-generator
states; simulator state is deliberately not serialized.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


@dataclass(frozen=True)
class PPOConfig:
    hidden_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip_ratio: float = .2
    value_coefficient: float = .5
    entropy_coefficient: float = .0
    max_grad_norm: float = .5
    epochs: int = 4
    minibatch_size: int = 64
    rollout_steps: int = 256
    initial_log_std: float = -2.


def advantages(rewards, values, next_values, terminated, boundaries, gamma=.99,
               gae_lambda=.95):
    """GAE with separate bootstrap and episode/rollout-boundary masks.

    A time limit may bootstrap if it is an external truncation. A finite-horizon
    task timeout is terminal, and callers set both masks in that case. GAE never
    propagates through a reset into the preceding episode.
    """
    arrays = [np.asarray(x) for x in (rewards, values, next_values, terminated, boundaries)]
    if not all(a.ndim == 1 and a.shape == arrays[0].shape for a in arrays):
        raise ValueError("GAE inputs must be equally sized vectors")
    rewards, values, next_values, terminated, boundaries = arrays
    result = np.zeros(len(rewards), dtype=np.float32)
    carry = 0.
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
        carry = delta + gamma * gae_lambda * (1 - boundaries[t]) * carry
        result[t] = carry
    return result, result + values


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, config: PPOConfig):
        super().__init__()
        def network(output):
            return nn.Sequential(nn.Linear(observation_dim, config.hidden_size), nn.Tanh(),
                                 nn.Linear(config.hidden_size, config.hidden_size), nn.Tanh(),
                                 nn.Linear(config.hidden_size, output))
        self.actor, self.critic = network(action_dim), network(1)
        for network_ in (self.actor, self.critic):
            for layer in network_:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, np.sqrt(2))
                    nn.init.zeros_(layer.bias)
        # Exact zero deterministic residual before training.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, 1.)
        self.log_std = nn.Parameter(torch.full((action_dim,), config.initial_log_std))

    def distribution(self, observations):
        return Normal(self.actor(observations), self.log_std.clamp(-5, 1).exp())

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    def log_probability(self, observations, latent):
        # Stable log(1-tanh(z)^2), including at large |z|.
        jacobian = 2 * (np.log(2.) - latent - F.softplus(-2 * latent))
        return (self.distribution(observations).log_prob(latent) - jacobian).sum(-1)

    @torch.no_grad()
    def act(self, observation, deterministic=False):
        tensor = torch.as_tensor(observation, dtype=torch.float32)
        distribution = self.distribution(tensor)
        latent = distribution.mean if deterministic else distribution.sample()
        return (torch.tanh(latent).numpy(), latent.numpy(),
                float(self.log_probability(tensor, latent)), float(self.value(tensor)))


class PPO:
    def __init__(self, observation_dim=78, action_dim=4, seed=0, config=None):
        self.config = config or PPOConfig()
        self.observation_dim, self.action_dim, self.seed = observation_dim, action_dim, seed
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = ActorCritic(observation_dim, action_dim, self.config)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate, eps=1e-5)
        self.updates = 0

    def update(self, buffer):
        cfg = self.config
        adv, returns = advantages(buffer['rewards'], buffer['values'], buffer['next_values'],
                                  buffer['terminated'], buffer['boundaries'], cfg.gamma, cfg.gae_lambda)
        obs = torch.as_tensor(np.asarray(buffer['observations']), dtype=torch.float32)
        latent = torch.as_tensor(np.asarray(buffer['latent']), dtype=torch.float32)
        old_logp = torch.as_tensor(buffer['log_probabilities'], dtype=torch.float32)
        target = torch.as_tensor(returns, dtype=torch.float32)
        advantage = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        metrics = []
        for _ in range(cfg.epochs):
            permutation = self.rng.permutation(len(obs))
            for start in range(0, len(obs), cfg.minibatch_size):
                ids = permutation[start:start + cfg.minibatch_size]
                logp = self.model.log_probability(obs[ids], latent[ids])
                ratio = (logp - old_logp[ids]).exp()
                surrogate = torch.minimum(ratio * advantage[ids],
                    ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * advantage[ids])
                policy_loss = -surrogate.mean()
                value_loss = (self.model.value(obs[ids]) - target[ids]).square().mean()
                # Entropy regularization is disabled in the frozen pilot. This
                # sampled transformed entropy remains useful as a diagnostic.
                entropy = -logp.mean()
                loss = policy_loss + cfg.value_coefficient * value_loss - cfg.entropy_coefficient * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite PPO loss')
                self.optimizer.zero_grad()
                loss.backward()
                grad = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                metrics.append([policy_loss.item(), value_loss.item(), entropy.item(),
                                ((ratio - 1) - (logp - old_logp[ids])).mean().item(),
                                ((ratio - 1).abs() > cfg.clip_ratio).float().mean().item(), float(grad)])
        self.updates += 1
        names = ['policy_loss', 'value_loss', 'sampled_entropy', 'approx_kl', 'clip_fraction', 'grad_norm']
        return dict(zip(names, np.mean(metrics, axis=0).tolist()), update=self.updates,
                    samples=len(obs), mean_return_target=float(np.mean(returns)))

    def save(self, path, metadata=None):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        torch.save(dict(schema_version=1, observation_dim=self.observation_dim,
                        action_dim=self.action_dim, seed=self.seed, config=asdict(self.config),
                        model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                        updates=self.updates, torch_rng=torch.get_rng_state(),
                        numpy_rng=self.rng.bit_generator.state, metadata=metadata or {}), path)

    @classmethod
    def load(cls, path):
        # Only load locally produced trusted checkpoints. No arbitrary unpickling
        # is needed: weights_only also accepts the elementary metadata here.
        saved = torch.load(path, map_location='cpu', weights_only=True)
        learner = cls(saved['observation_dim'], saved['action_dim'], saved['seed'], PPOConfig(**saved['config']))
        learner.model.load_state_dict(saved['model'])
        learner.optimizer.load_state_dict(saved['optimizer'])
        learner.updates = saved['updates']
        learner.rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        return learner, saved['metadata']
