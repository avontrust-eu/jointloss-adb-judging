"""Reproduce shared terminal sampling comparisons with full setup accounting."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
import scipy

from .benchmark import NAMES, SCENARIOS, evaluate_paths, model, run_sampling
from .terminal_sampling import AnnualBridge, TerminalSampler
from .tuned_baselines import path_law, sample_importance, tune


def run(budget=4096, repeats=32, seed_start=2026114000, bridge_repeats=32):
    if budget < 1 or budget & (budget - 1):
        raise ValueError("budget must be a positive power of two for annual Sobol")
    if repeats < 2 or not 0 <= bridge_repeats <= repeats or seed_start < 0:
        raise ValueError("Invalid repeat counts or seed start")
    report = {
        "schema": "quantassess-terminal-benchmark-v1", "budget": budget,
        "repeats": repeats, "seed_start": seed_start, "targets": NAMES,
        "protocol": {
            "proposal": "0.1p + 0.9 equal mixture of normalized target contribution laws",
            "tuning": "Fixed equal weights, group by payoff positivity then first weighted payoff. Exploratory seeds 10000..10031 and 2026112900..2026113155 preceded validation; Committed validation seeds 2026114000..2026114255 were unused in design; actual seeds are seed_start through seed_start+repeats-1.",
            "budget": "One shared draw set for five targets except tuned annual IS, which spends the budget separately per target",
            "timing": "Warm-process wall time, imports excluded. Setup and sampling reported separately and together",
            "limits": "Proposal uses exact target means and terminal law. Direct exact calculation is the operational reference. No cross-repository ranking claim",
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform()},
        "sources": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ["benchmark.py", "terminal_sampling.py", "terminal_benchmark.py", "tuned_baselines.py"]},
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        started = time.perf_counter()
        annual, terminal, payoffs = model(scenario)
        model_seconds = time.perf_counter() - started
        started = time.perf_counter()
        exact = terminal @ payoffs
        exact_seconds = time.perf_counter() - started
        started = time.perf_counter()
        sampler = TerminalSampler(terminal, payoffs)
        proposal_seconds = time.perf_counter() - started
        started = time.perf_counter()
        plain = TerminalSampler(terminal, payoffs, defensive_mass=1)
        plain_setup_seconds = time.perf_counter() - started
        started = time.perf_counter()
        bridge = AnnualBridge(annual)
        bridge_setup_seconds = time.perf_counter() - started
        if not np.allclose(bridge.terminal, terminal, rtol=1e-11, atol=1e-14):
            raise ValueError("Annual bridge disagrees with exact terminal law")
        started = time.perf_counter()
        ids, weights, values = path_law(annual, payoffs)
        fits = [tune(annual, payoffs[:, 0] / payoffs[:, 0].max(), ids, weights, values[:, j]) for j in range(5)]
        tuning_seconds = time.perf_counter() - started
        del ids, weights, values
        operations = {
            "Terminal mixture Sobol": lambda seed: sampler.estimate(budget, seed),
            "Terminal plain Sobol": lambda seed: plain.estimate(budget, seed),
            "Annual Sobol": lambda seed: run_sampling(annual, payoffs, "Sobol", budget, seed),
            "Tuned annual IS": lambda seed: np.array([sample_importance(
                annual, payoffs, j, fits[j]["theta"], budget, seed) for j in range(5)]),
        }
        draws = {name: [] for name in operations}
        seconds = {name: [] for name in operations}
        bridge_seconds = []
        for rep in range(repeats):
            seed = seed_start + rep
            for name, operation in operations.items():
                started = time.perf_counter()
                draws[name].append(operation(seed).tolist())
                seconds[name].append(time.perf_counter() - started)
            if rep < bridge_repeats:
                terminal_ids, path_weights = sampler.sample(budget, seed)
                started = time.perf_counter()
                paths = bridge.sample(terminal_ids, seed + 1000000)
                path_values = evaluate_paths(paths, payoffs)
                bridge_seconds.append(time.perf_counter() - started)
                if not np.array_equal(path_values, payoffs[terminal_ids]):
                    raise ValueError("Bridge changed terminal payoffs")
                if not np.allclose((path_values * path_weights[:, None]).mean(axis=0),
                                   draws["Terminal mixture Sobol"][-1], rtol=1e-13):
                    raise ValueError("Bridge changed estimates")
        methods = {}
        for name in operations:
            errors = (np.array(draws[name]) - exact) / exact
            setup = model_seconds
            if name == "Terminal mixture Sobol":
                setup += proposal_seconds
            if name == "Terminal plain Sobol":
                setup += plain_setup_seconds
            if name == "Tuned annual IS":
                setup += tuning_seconds
            methods[name] = {
                "estimates": draws[name], "replicate_seconds": seconds[name],
                "relative_rmse_percent": (100 * np.sqrt(np.mean(errors ** 2, axis=0))).tolist(),
                "relative_bias_percent": (100 * errors.mean(axis=0)).tolist(),
                "over_10_percent_error_counts": (np.abs(errors) > .1).sum(axis=0).tolist(),
                "median_sampling_seconds": float(np.median(seconds[name])),
                "setup_plus_median_seconds": setup + float(np.median(seconds[name])),
            }
        report["scenarios"][scenario] = {
            "exact": exact.tolist(), "model_setup_seconds": model_seconds,
            "exact_reduction_seconds": exact_seconds,
            "exact_end_to_end_seconds": model_seconds + exact_seconds,
            "proposal_setup_seconds": proposal_seconds,
            "plain_terminal_setup_seconds": plain_setup_seconds,
            "annual_is_tuning_seconds": tuning_seconds, "annual_is_fits": fits,
            "bridge_setup_seconds": bridge_setup_seconds,
            "bridge_replicate_seconds": bridge_seconds,
            "bridge_paths_checked": bridge_repeats * budget, "methods": methods,
        }
        print(f"{scenario}: {methods['Terminal mixture Sobol']['relative_rmse_percent']}", flush=True)
    return report


def markdown(report):
    lines = ["# Shared terminal importance sampler benchmark", "",
             f"{report['budget']:,} draws across {report['repeats']} fresh seeds starting at {report['seed_start']}.", "",
             "Relative RMSE in percent. Five targets share each terminal draw set.", "",
             "| Scenario | Method | Expected loss | Attachment | Exceedance | Stop loss | Exhaustion |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scenario, case in report["scenarios"].items():
        for name, result in case["methods"].items():
            lines.append(f"| {scenario} | {name} | " + " | ".join(f"{x:.6g}%" for x in result["relative_rmse_percent"]) + " |")
    lines += ["", "## Runtime", "", "Warm-process seconds, imports excluded.", "",
              "| Scenario | Exact total | Proposal setup | Mixture sampling | Mixture total | Bridge setup | Bridge extra | Annual IS tuning |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scenario, case in report["scenarios"].items():
        mixture = case["methods"]["Terminal mixture Sobol"]
        bridge_extra = float(np.median(case["bridge_replicate_seconds"])) if case["bridge_replicate_seconds"] else 0
        numbers = [case["exact_end_to_end_seconds"], case["proposal_setup_seconds"],
                   mixture["median_sampling_seconds"], mixture["setup_plus_median_seconds"],
                   case["bridge_setup_seconds"], bridge_extra, case["annual_is_tuning_seconds"]]
        lines.append(f"| {scenario} | " + " | ".join(f"{x:.6g}" for x in numbers) + " |")
    lines += ["", "Proposal construction uses exact target means. Direct exact inference remains the operational reference. Terminal draws and annual paths have different costs. Tuned annual IS uses a separate budget per target. Bridge extra time covers conditional annual reconstruction and payoff evaluation. Full seed estimates, source hashes and timings are in benchmark.json.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=2026114000)
    parser.add_argument("--bridge-repeats", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("review-output/terminal-sampler"))
    args = parser.parse_args()
    if args.budget < 1 or args.budget & (args.budget - 1):
        parser.error("budget must be a positive power of two for annual Sobol")
    if args.repeats < 2 or not 0 <= args.bridge_repeats <= args.repeats or args.seed_start < 0:
        parser.error("Require at least two repeats, nonnegative seeds and valid bridge repeats")
    report = run(args.budget, args.repeats, args.seed_start, args.bridge_repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "benchmark.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
