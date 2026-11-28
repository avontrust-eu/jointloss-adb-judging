"""Exact path-variance tuning and four-method DRB comparison."""
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import qmc

from .benchmark import NAMES, SCENARIOS, evaluate_paths, model

ROOT = Path(__file__).resolve().parents[1]


def path_law(annual, payoffs):
    ids = np.indices((len(annual),) * 3).reshape(3, -1).T
    return ids, np.prod(annual[ids], axis=1), evaluate_paths(ids, payoffs)


def proposal(annual, score, theta):
    """A defensive exponential tilt preserves every positive-probability state."""
    logs = np.log(annual, where=annual > 0, out=np.full_like(annual, -np.inf))
    logs += theta * score
    return 0.05 * annual + 0.95 * np.exp(logs - logsumexp(logs))


def exact_variance(annual, q, ids, weights, values):
    ratios = np.divide(annual, q, out=np.zeros_like(annual), where=q > 0)
    second = float(weights @ (values ** 2 * np.prod(ratios[ids], axis=1)))
    mean = float(weights @ values)
    return max(0.0, second - mean ** 2)


def tune(annual, score, ids, weights, values):
    evaluations = 0

    def objective(theta):
        nonlocal evaluations
        evaluations += 1
        return exact_variance(annual, proposal(annual, score, theta),
                              ids, weights, values)
    grid = np.linspace(0, 16, 17)
    variances = [objective(theta) for theta in grid]
    candidates = list(zip(variances, grid))
    for i in range(1, len(grid) - 1):
        if variances[i] <= min(variances[i - 1], variances[i + 1]):
            result = minimize_scalar(objective, bounds=(grid[i - 1], grid[i + 1]),
                                     method="bounded", options={"xatol": 1e-6})
            candidates.append((float(result.fun), float(result.x)))
    variance, theta = min(candidates)
    return {"theta": float(theta), "variance": variance,
            "untuned_variance": variances[0], "objective_evaluations": evaluations}


def stratified_variance(weights, values, ids, budget):
    total = 0.0
    for k, count in enumerate([budget // 3 + int(k < budget % 3) for k in range(3)]):
        selected = (ids[:, k] != 0) & np.all(ids[:, :k] == 0, axis=1)
        mass = float(weights[selected].sum())
        if mass > 0:
            mean = float(weights[selected] @ values[selected]) / mass
            second = float(weights[selected] @ (values[selected] ** 2)) / mass
            total += mass ** 2 * max(0.0, second - mean ** 2) / count
    return total



def sample_importance(annual, payoffs, target, theta, budget, seed):
    score = payoffs[:, 0] / payoffs[:, 0].max()
    q = proposal(annual, score, theta)
    cdf = q.cumsum()
    cdf[-1] = 1
    ids = np.searchsorted(cdf, np.random.default_rng(seed).random((budget, 3)))
    ratios = np.divide(annual, q, out=np.zeros_like(annual), where=q > 0)
    return float(np.mean(evaluate_paths(ids, payoffs)[:, target] *
                         np.prod(ratios[ids], axis=1)))

def build_report(budgets, repeats):
    saved_path = ROOT / "dist/revision12/results12.json"
    saved = json.loads(saved_path.read_text())
    rows, tuning = [], []
    for scenario_index, scenario in enumerate(SCENARIOS):
        started = time.perf_counter()
        annual, term, payoffs = model(scenario)
        ids, weights, values = path_law(annual, payoffs)
        exact = term @ payoffs
        if not np.allclose(weights @ values, exact, rtol=1e-10, atol=1e-12):
            raise ValueError("Annual enumeration disagrees with the term law")
        score = payoffs[:, 0] / payoffs[:, 0].max()
        fits = [tune(annual, score, ids, weights, values[:, j]) for j in range(5)]
        tuning.append({"scenario": scenario, "paths_enumerated": len(ids),
                       "seconds": time.perf_counter() - started, "targets": fits})
        for budget in budgets:
            draws = []
            for rep in range(repeats):
                u = qmc.Sobol(3, scramble=True, seed=10000 * scenario_index + rep).random_base2(
                    math.ceil(math.log2(budget)))[:budget]
                cdf = annual.cumsum()
                cdf[-1] = 1
                draws.append(evaluate_paths(np.searchsorted(cdf, u), payoffs).mean(axis=0))
            sobol_rmse = np.sqrt(np.mean((np.asarray(draws) - exact) ** 2, axis=0))
            for j, name in enumerate(NAMES):
                plain = exact_variance(annual, annual, ids, weights, values[:, j])
                rmses = {"Monte Carlo": math.sqrt(plain / budget),
                         "Stratified": math.sqrt(stratified_variance(
                             weights, values[:, j], ids, budget)),
                         "Tuned importance sampling": math.sqrt(fits[j]["variance"] / budget),
                         "Scrambled Sobol": float(sobol_rmse[j])}
                sampling_started = time.perf_counter()
                importance = [sample_importance(
                    annual, payoffs, j, fits[j]["theta"], budget,
                    100000 * scenario_index + rep) for rep in range(repeats)]
                importance_seconds = time.perf_counter() - sampling_started
                empirical_is_rmse = float(np.sqrt(np.mean(
                    (np.asarray(importance) - exact[j]) ** 2)))
                ae_rmse = float(saved[scenario]["ideal_ae_rmse"][j])
                for method, rmse in rmses.items():
                    rows.append({"scenario": scenario, "target": name, "method": method,
                                 "queries": budget, "exact": float(exact[j]), "rmse": rmse,
                                 "rmse_basis": "empirical independent scrambles"
                                     if method == "Scrambled Sobol" else "exact variance",
                                 "replicates": repeats if method == "Scrambled Sobol" else 0,
                                 "is_empirical_replicates": repeats
                                     if method == "Tuned importance sampling" else None,
                                 "is_empirical_rmse": empirical_is_rmse
                                     if method == "Tuned importance sampling" else None,
                                 "is_sampling_seconds": importance_seconds
                                     if method == "Tuned importance sampling" else None,
                                 "historical_ideal_qae_rmse": ae_rmse,
                                 "historical_ideal_qae_A_calls": 139264,
                                 "is_paths_to_match_historical_qae_rmse":
                                     math.ceil(fits[j]["variance"] / ae_rmse ** 2)})
    return {"schema": "quantassess-classical-comparison-v1",
            "query_definition": {
                "classical": "one simulated three-year term path (three annual draws)",
                "qae": "one A or inverse-A application, counted equally; 2k+1 per shot",
                "limits": "Numerical units. Tuning, preparation and runtime are separate."},
            "scope": "Five synthetic DRB scenarios, five targets; a separate IS tilt per target",
            "tuning": {"family": "q=0.05p+0.95 normalized(p exp(theta annual_loss/max_loss))",
                       "theta_interval": [0, 16], "global_optimality_claim": False,
                       "search": "17-point grid plus refinement of each grid-local minimum",
                       "cost_in_estimation_queries": False,
                       "enumeration_cost": "1,000,000 term paths per scenario, reused for all targets",
                       "objective_cost": "Each objective evaluation sums one million weighted payoffs",
                       "scenarios": tuning},
            "environment": {"python": platform.python_version(), "numpy": np.__version__},
            "provenance": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [Path(__file__), ROOT / "quantassess/benchmark.py", saved_path]},
            "sobol_note": "Non-power-of-two budgets truncate a larger scrambled net.",
            "crossover_scope": "IS paths to match the saved short-schedule ideal QAE RMSE; "
                               "excludes tuning/hardware costs; no runtime crossover claim.",
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 16384, 139264])
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("review-output/tuned-baselines"))
    args = parser.parse_args()
    if args.repeats < 2 or any(n < 3 for n in args.budgets):
        parser.error("At least two repeats and budgets of at least three paths required")
    report = build_report(args.budgets, args.repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.out / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(report["rows"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["rows"])
    lines = ["# Exact-variance baseline comparison", "",
             "| Scenario | Target | Method | Queries | RMSE |",
             "| --- | --- | --- | ---: | ---: |"]
    lines += [f'| {r["scenario"]} | {r["target"]} | {r["method"]} | '
              f'{r["queries"]} | {r["rmse"]:.8g} |' for r in report["rows"]]
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n")
    print(f'{len(report["rows"])} comparison rows written to {args.out}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
