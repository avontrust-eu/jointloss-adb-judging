"""Consolidated four-baseline comparison on all five ADB scenarios and targets.

Query definition: one query = one simulated term path (classical) or one oracle A
application (quantum). Uses benchmark.run_sampling for the four brief baselines and
writes a single CSV/JSON table. This is a consolidation runner; it does not add a new
estimator definition.
"""
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from .benchmark import SCENARIOS, model, run_sampling, NAMES

METHODS = ["Monte Carlo", "Sobol", "Stratified", "Importance"]
BUDGETS = [1024, 4096, 16384]


def main():
    out_dir = Path(__file__).resolve().parents[1] / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows = []
    for scenario in SCENARIOS:
        annual, term, payoffs = model(scenario)
        exact = term @ payoffs
        for method in METHODS:
            for n in BUDGETS:
                estimates = np.array([run_sampling(annual, payoffs, method, n, 1000 + i) for i in range(16)])
                rmse = np.sqrt(((estimates - exact) ** 2).mean(axis=0))
                rows.append({
                    "scenario": scenario,
                    "method": method,
                    "queries_per_replicate": n,
                    "replicates": 16,
                    "targets": NAMES,
                    "exact": exact.tolist(),
                    "rmse": rmse.tolist(),
                    "mean": estimates.mean(axis=0).tolist(),
                })
    out = {
        "scope": "Four brief baselines on all five scenarios and five targets; one query = one simulated term path.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "rows": rows,
        "elapsed_seconds": time.time() - started,
    }
    (out_dir / "consolidated_baselines.json").write_text(json.dumps(out, indent=2))
    with open(out_dir / "consolidated_baselines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "method", "queries", "target", "exact", "rmse", "mean"])
        for r in rows:
            for i, name in enumerate(r["targets"]):
                w.writerow([r["scenario"], r["method"], r["queries_per_replicate"], name, r["exact"][i], r["rmse"][i], r["mean"][i]])
    print(json.dumps({"written": str(out_dir / "consolidated_baselines.json"), "rows": len(rows), "elapsed_seconds": out["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
