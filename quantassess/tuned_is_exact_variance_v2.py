"""Exact-variance target-tuned importance sampling for the ADB joint-loss model.

Builds the 100-state annual law and all 1,000,000 three-year term paths from the public
brief parameters. For each target, it forms a conditional-event proposal
q_i ∝ p_i * P(target=1 | first year = i)^gamma, computes exact proposal variance by
enumeration, and reports queries needed at 10% and 1% relative RMSE.

Scope: classical benchmark comparison only. No quantum advantage is claimed.
"""
from __future__ import annotations

import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np

from .benchmark import SCENARIOS, model

STATES = np.array(list(itertools.product(range(5), range(5), range(2), range(2))))
N_STATES = len(STATES)
TARGET_NAMES = [
    "term_expected_principal_loss_usd",
    "term_joint_attachment_probability",
    "term_portfolio_loss_exceedance_probability",
    "term_portfolio_stop_loss_usd",
    "term_both_bonds_exhausted_probability",
]


def _term_index(a, b, r1, r2):
    return ((np.minimum(a, 4) * 5 + np.minimum(b, 4)) * 2 + np.minimum(r1, 1)) * 2 + np.minimum(r2, 1)


def term_path_values(payoffs: np.ndarray) -> np.ndarray:
    """Return the 1,000,000 term-path target values, in i,j,k order."""
    values = np.empty(N_STATES**3, dtype=float)
    pos = 0
    for k in range(N_STATES):
        sk = STATES[k]
        aa = np.minimum(STATES[:, 0][:, None] + STATES[None, :, 0] + sk[0], 4)
        bb = np.minimum(STATES[:, 1][:, None] + STATES[None, :, 1] + sk[1], 4)
        r1 = np.minimum(STATES[:, 2][:, None] + STATES[None, :, 2] + sk[2], 1)
        r2 = np.minimum(STATES[:, 3][:, None] + STATES[None, :, 3] + sk[3], 1)
        idx = _term_index(aa, bb, r1, r2)
        values[pos:pos + N_STATES * N_STATES] = payoffs[idx].reshape(-1)
        pos += N_STATES * N_STATES
    return values


def term_path_probabilities(annual: np.ndarray) -> np.ndarray:
    """Return the 1,000,000 path probabilities, in i,j,k order."""
    outer = annual[:, None] * annual[None, :]
    probs = np.empty(N_STATES**3, dtype=float)
    pos = 0
    for k in range(N_STATES):
        probs[pos:pos + N_STATES * N_STATES] = (outer * annual[k]).reshape(-1)
        pos += N_STATES * N_STATES
    return probs


def conditional_target_probabilities(annual: np.ndarray, payoffs: np.ndarray, target: int) -> np.ndarray:
    """Exact P(target=1 | first annual state i), by enumerating years 2 and 3."""
    cond = np.zeros(N_STATES, dtype=float)
    for i in range(N_STATES):
        total = 0.0
        for j in range(N_STATES):
            for k in range(N_STATES):
                idx = _term_index(
                    STATES[i, 0] + STATES[j, 0] + STATES[k, 0],
                    STATES[i, 1] + STATES[j, 1] + STATES[k, 1],
                    STATES[i, 2] + STATES[j, 2] + STATES[k, 2],
                    STATES[i, 3] + STATES[j, 3] + STATES[k, 3],
                )
                total += annual[j] * annual[k] * payoffs[idx, target]
        cond[i] = total
    return cond


def exact_variance(values: np.ndarray, probs: np.ndarray, proposal: np.ndarray):
    """Exact variance of the IS estimator T(x) p(x)/q(x) over all term paths."""
    qij = np.outer(proposal, proposal)
    q3 = (qij[:, :, None] * proposal[None, None, :]).reshape(-1)
    weights = np.divide(probs, q3, out=np.zeros_like(probs), where=q3 > 0)
    if np.any((q3 == 0) & (probs * values != 0)):
        raise ValueError("Proposal excludes a nonzero target contribution")
    second = float(np.sum(q3 * (values * weights) ** 2))
    mean = float(np.sum(q3 * values * weights))
    return mean, max(0.0, second - mean * mean)


def queries_for_rmse(variance: float, true_value: float, relative_rmse: float) -> float:
    if variance <= 0 or true_value == 0:
        return float("inf")
    return variance / (true_value * relative_rmse) ** 2


def scenario_study(scenario: str, gammas=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)):
    annual, term, payoffs = model(scenario)
    probs = term_path_probabilities(annual)
    exact = term @ payoffs
    out = {"scenario": scenario, "n_paths": int(probs.size), "exact": exact.tolist(), "targets": {}}
    for ti, name in enumerate(TARGET_NAMES):
        values = term_path_values(payoffs[:, ti])
        cond = conditional_target_probabilities(annual, payoffs, ti)
        best = None
        for gamma in gammas:
            proposal = annual * np.power(cond + 1e-300, gamma)
            proposal = proposal / proposal.sum()
            mean, variance = exact_variance(values, probs, proposal)
            row = {
                "gamma": gamma,
                "mean": mean,
                "variance": variance,
                "queries_10pct": queries_for_rmse(variance, exact[ti], 0.10),
                "queries_1pct": queries_for_rmse(variance, exact[ti], 0.01),
            }
            if best is None or variance < best["variance"]:
                best = row
        out["targets"][name] = best
    return out


def main():
    out_path = Path(__file__).resolve().parents[1] / "dist" / "tuned_is_exact_variance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    out = {
        "scope": "Exact-variance target-tuned classical IS; 1,000,000 term paths per scenario.",
        "query_definition": "One query = one simulated term path (classical) or one oracle A application (quantum).",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        print("running", scenario, flush=True)
        out["scenarios"][scenario] = scenario_study(scenario)
    out["elapsed_seconds"] = time.time() - started
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({"written": str(out_path), "elapsed_seconds": out["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
