"""Defensive multi-target importance sampling of a finite terminal law."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import qmc

from .benchmark import ST


@dataclass
class TerminalSampler:
    """Prepare once, then estimate all nonnegative targets from shared draws.

    The proposal mixes the original law with each nonzero target's normalized
    contribution law. Exact target means are therefore part of proposal setup.
    This is a structure-aware sampling benchmark on an already solved law.
    """

    probability: np.ndarray
    payoffs: np.ndarray
    defensive_mass: float = 0.1
    target_weights: np.ndarray | None = None

    def __post_init__(self):
        self.probability = np.array(self.probability, dtype=float, copy=True)
        self.payoffs = np.array(self.payoffs, dtype=float, copy=True)
        p, values = self.probability, self.payoffs
        if (p.ndim != 1 or values.ndim != 2 or values.shape[0] != len(p)
                or len(p) == 0 or values.shape[1] == 0):
            raise ValueError("Expected a probability vector and a state-by-target payoff matrix")
        if (not np.all(np.isfinite(p)) or np.any(p < 0)
                or not np.isclose(p.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("Probabilities must be finite, nonnegative and sum to one")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Payoffs must be finite and nonnegative")
        if not np.isfinite(self.defensive_mass) or not 0 < self.defensive_mass <= 1:
            raise ValueError("defensive_mass must lie in (0, 1]")
        p /= p.sum()
        self.exact = p @ values
        weights = np.ones(values.shape[1]) if self.target_weights is None else np.array(
            self.target_weights, dtype=float, copy=True)
        if (weights.shape != self.exact.shape or not np.all(np.isfinite(weights))
                or np.any(weights < 0)):
            raise ValueError("target_weights must contain one finite nonnegative weight per target")
        weights[self.exact == 0] = 0
        if weights.sum() == 0:
            self.proposal = p.copy()
        else:
            weights /= weights.sum()
            normalized = np.divide(values, self.exact, out=np.zeros_like(values),
                                   where=self.exact > 0)
            self.proposal = p * (self.defensive_mass + (1 - self.defensive_mass)
                                 * (normalized @ weights))
            self.proposal /= self.proposal.sum()
        self.ratios = np.divide(p, self.proposal, out=np.zeros_like(p),
                                where=self.proposal > 0)
        # Keep each target's zero/nonzero boundary contiguous in the 1D net.
        # Within groups, order by the first target's weighted contribution.
        keys = (values[:, 0] * self.ratios,) + tuple(
            values[:, j] > 0 for j in reversed(range(values.shape[1])))
        self.order = np.lexsort(keys)
        self.cdf = self.proposal[self.order].cumsum()
        self.cdf[-1] = 1

    def sample(self, budget, seed):
        """Return terminal state IDs and ordinary importance weights."""
        if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1:
            raise ValueError("budget must be a positive integer")
        uniforms = qmc.Sobol(1, scramble=True, seed=seed).random_base2(
            math.ceil(math.log2(budget)))[:budget, 0]
        ids = self.order[np.searchsorted(self.cdf, uniforms, side="right")]
        return ids, self.ratios[ids]

    def estimate(self, budget, seed):
        ids, weights = self.sample(budget, seed)
        return np.mean(self.payoffs[ids] * weights[:, None], axis=0)


class AnnualBridge:
    """Reconstruct iid annual increments conditional on a capped terminal state.

    Terminal proposal weights remain valid because this bridge uses the original
    model's conditional path law. The state order is benchmark.ST.
    """

    def __init__(self, annual, years=3):
        annual = np.asarray(annual, dtype=float)
        if (annual.shape != (len(ST),) or not np.all(np.isfinite(annual))
                or np.any(annual < 0) or not np.isclose(annual.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("annual must be a normalized law in benchmark.ST order")
        if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 10:
            raise ValueError("years must be an integer from 1 to 10")
        self.annual = annual / annual.sum()
        self.years = years
        states = np.minimum(ST[:, None] + ST[None, :], [4, 4, 1, 1])
        self.destinations = np.ravel_multi_index(np.moveaxis(states, -1, 0), (5, 5, 2, 2))
        transition = np.zeros((len(ST), len(ST)))
        for state, destinations in enumerate(self.destinations):
            np.add.at(transition[state], destinations, self.annual)
        self.remaining = [np.eye(len(ST))]
        for _ in range(years):
            self.remaining.append(transition @ self.remaining[-1])
        self.terminal = self.remaining[-1][0]

    def sample(self, terminal_ids, seed):
        targets = np.asarray(terminal_ids)
        if (targets.ndim != 1 or not np.issubdtype(targets.dtype, np.integer)
                or np.any(targets < 0) or np.any(targets >= len(ST))):
            raise ValueError("terminal_ids must be a vector of valid integer state IDs")
        if np.any(self.terminal[targets] <= 0):
            raise ValueError("Cannot condition on an unreachable terminal state")
        uniforms = np.random.default_rng(seed).random((len(targets), self.years))
        current = np.zeros(len(targets), dtype=int)
        paths = np.empty((len(targets), self.years), dtype=int)
        for year in range(self.years):
            destinations = self.destinations[current]
            conditional = self.annual * self.remaining[self.years - year - 1][
                destinations, targets[:, None]]
            conditional /= conditional.sum(axis=1, keepdims=True)
            cdf = conditional.cumsum(axis=1)
            cdf[:, -1] = 1
            increments = np.sum(uniforms[:, year, None] >= cdf, axis=1)
            paths[:, year] = increments
            current = destinations[np.arange(len(targets)), increments]
        return paths
