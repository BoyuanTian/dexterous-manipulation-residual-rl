"""Condition sampling for the matched residual learning experiment."""
from collections import Counter, deque

import numpy as np


METHODS = ("uniform", "success_rate_curriculum", "failure_aware_curriculum")
FAILURES = ("physical_violation", "drop", "hold_failure", "insufficient_rotation")
COMPLETED_OUTCOMES = ("success", *FAILURES)
WINDOW_SIZE = 20
UNIFORM_MIXTURE = 0.25


class ConditionSampler:
    """Draw one cell per request and keep raw exclusive outcomes for auditing."""

    def __init__(self, method: str, cell_count: int, seed: int):
        if method not in METHODS:
            raise ValueError(f"unknown sampling method {method!r}")
        if cell_count < 1:
            raise ValueError("at least one training cell is required")
        self.method = method
        self.cell_count = cell_count
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.warmup = self.rng.permutation(cell_count).tolist()
        self.requests = 0
        self.windows = [deque(maxlen=WINDOW_SIZE) for _ in range(cell_count)]

    def observe(self, cell_id: int, outcome: str) -> bool:
        """Record a resolved training outcome. Nonterminal and error labels are excluded."""
        if outcome not in COMPLETED_OUTCOMES:
            return False
        if not 0 <= cell_id < self.cell_count:
            raise ValueError("invalid training cell")
        self.windows[cell_id].append(outcome)
        return True

    def _probabilities_by_type(self, counts):
        """Normalize each failure's within-cell frequencies over the nonempty cells."""
        totals = np.asarray([sum(row.values()) for row in counts])
        denominators = np.maximum(totals, 1)
        if self.method == "success_rate_curriculum":
            success = np.asarray([row["success"] for row in counts])
            frequencies = {"execution_failure": (totals - success) / denominators}
        else:
            frequencies = {
                label: np.asarray([row[label] for row in counts]) / denominators
                for label in FAILURES
            }
        return {label: weights / weights.sum() for label, weights in frequencies.items()
                if weights.any()}

    def draw(self) -> dict:
        """Return the actual draw, its marginal probabilities and the pre-draw evidence."""
        counts = [Counter(window) for window in self.windows]
        uniform = np.full(self.cell_count, 1.0 / self.cell_count)
        by_type = {}
        probabilities = conditional = uniform
        failure_type = None
        branch_probability = 1.0
        if self.requests < self.cell_count:
            branch = "warmup"
            remaining = self.warmup[self.requests:]
            probabilities = np.zeros(self.cell_count)
            probabilities[remaining] = 1.0 / len(remaining)
            conditional = probabilities
            cell_id = remaining[0]
        elif self.method == "uniform":
            branch = "uniform"
            cell_id = int(self.rng.integers(self.cell_count))
        else:
            by_type = self._probabilities_by_type(counts)
            if not by_type:
                branch = "no_failures"
                cell_id = int(self.rng.integers(self.cell_count))
            else:
                adaptive = np.mean(list(by_type.values()), axis=0)
                probabilities = UNIFORM_MIXTURE * uniform + (1 - UNIFORM_MIXTURE) * adaptive
                if self.rng.random() < UNIFORM_MIXTURE:
                    branch = "uniform_mixture"
                    branch_probability = UNIFORM_MIXTURE
                    cell_id = int(self.rng.integers(self.cell_count))
                else:
                    branch = "failure_type"
                    branch_probability = 1 - UNIFORM_MIXTURE
                    failure_type = tuple(by_type)[int(self.rng.integers(len(by_type)))]
                    conditional = by_type[failure_type]
                    cell_id = int(self.rng.choice(self.cell_count, p=conditional))
        result = dict(
            request=self.requests, method=self.method, sampler_seed=self.seed,
            cell_id=cell_id, branch=branch, branch_probability=branch_probability,
            failure_type=failure_type, cell_probabilities=probabilities.tolist(),
            conditional_cell_probabilities=conditional.tolist(),
            failure_type_probabilities={label: 1.0 / len(by_type) for label in by_type},
            cell_probabilities_by_type={label: values.tolist() for label, values in by_type.items()},
            window_counts=[dict(row) for row in counts],
        )
        self.requests += 1
        return result

    def state_dict(self) -> dict:
        """Snapshot all sampler state, including the order needed for window eviction."""
        return dict(method=self.method, cell_count=self.cell_count, seed=self.seed,
                    requests=self.requests, warmup=list(self.warmup),
                    windows=[list(window) for window in self.windows],
                    rng=self.rng.bit_generator.state)
