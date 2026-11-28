"""Optimal annual importance-sampling proposal for the ADB joint-loss model.

For a target payoff f(i,j,k) and annual law p, the exact variance of the i.i.d. annual
importance-sampling estimator is

    Var(q) = sum_{i,j,k} p_i^2 p_j^2 p_k^2 f_ijk^2 / (q_i q_j q_k) - mu^2.

Minimising over the annual simplex gives the fixed point

    q_i ∝ p_i * sqrt( sum_{j,k} p_j^2 p_k^2 f_ijk^2 / (q_j q_k) ).

This module solves that fixed point by iteration and reports variance-based query counts at
10% and 1% relative RMSE. It is a parity baseline against published optimal-proposal importance sampling,
not a superiority claim.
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
    outer = annual[:, None] * annual[None, :]
    probs = np.empty(N_STATES**3, dtype=float)
    pos = 0
    for k in range(N_STATES):
        probs[pos:pos + N_STATES * N_STATES] = (outer * annual[k]).reshape(-1)
        pos += N_STATES * N_STATES
    return probs


def optimal_annual_proposal(values: np.ndarray, annual: np.ndarray, max_iter: int = 200, tol: float = 1e-12):
    """Fixed-point solve for the variance-minimising i.i.d. annual proposal."""
    vals = values.reshape(N_STATES, N_STATES, N_STATES)
    q = annual.copy()
    q /= q.sum()
    for it in range(1, max_iter + 1):
        v = np.divide(annual * annual, q, out=np.zeros_like(annual), where=q > 0)
        g = np.einsum("j,k,ijk->i", v, v, vals * vals, optimize=True)
        qn = annual * np.sqrt(np.maximum(g, 0.0))
        qn /= qn.sum()
        diff = float(np.max(np.abs(qn - q)))
        q = qn
        if diff < tol:
            break
    if diff >= tol:
        raise RuntimeError(f"Annual proposal did not converge after {it} iterations")
    return q, it, diff


def exact_variance(values: np.ndarray, probs: np.ndarray, proposal: np.ndarray):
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


def scenario_study(scenario: str):
    annual, term, payoffs = model(scenario)
    probs = term_path_probabilities(annual)
    exact = term @ payoffs
    out = {"scenario": scenario, "n_paths": int(probs.size), "exact": exact.tolist(), "targets": {}}
    for ti, name in enumerate(TARGET_NAMES):
        values = term_path_values(payoffs[:, ti])
        proposal, iters, diff = optimal_annual_proposal(values, annual)
        mean, variance = exact_variance(values, probs, proposal)
        out["targets"][name] = {
            "iterations": iters,
            "fixed_point_diff": diff,
            "mean": mean,
            "variance": variance,
            "queries_10pct": queries_for_rmse(variance, exact[ti], 0.10),
            "queries_1pct": queries_for_rmse(variance, exact[ti], 0.01),
        }
    return out


def main():
    out_path = Path(__file__).resolve().parents[1] / "dist" / "tuned_is_optimal_annual.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    out = {
        "scope": "Optimal i.i.d. annual importance-sampling proposal; exact variance over 1,000,000 term paths.",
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
