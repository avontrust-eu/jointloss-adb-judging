"""Adaptive cross-entropy importance sampling for the dual-exhaustion target.

A multi-level cross-entropy method (Rubinstein; compare logxio's adaptive
cross-entropy arm) tunes a product-form annual proposal q = q_1 x q_2 x q_3
for the both-bonds-exhausted event of the ADB joint-loss model:

  score     S(path) = min(country A capped loss, country B capped loss) / 80e6
            (the event is exactly S = 1);
  batches   B paths per iteration from the current product proposal;
  level     gamma_t = empirical rho-quantile of S in the batch (rho = 0.1);
  refit     q_s proportional to smoothed elite marginal counts of year s,
            elites = batch paths with S >= gamma_t (all paths once hits appear).

Every pilot path is charged to the method. Cold-start cost is the total
pilot paths; amortised cost divides it over R evaluations the tuned proposal
serves. Evaluation uses fresh seeds disjoint from every earlier seed block,
at 139,264 paths (the base-case anchor budget) and 4,096 paths (the logxio
small-budget precedent), 32 seeds each. The existing tuned importance
sampling runs on the same evaluation seeds for a like-for-like row.

Scope: classical sampler study on exact enumerations. No quantum claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from .benchmark import SCENARIOS, ST, evaluate_paths, model
from .tuned_baselines import sample_importance, tune

ROOT = Path(__file__).resolve().parents[1]

TARGET_INDEX = 4
TARGET_NAME = "Both exhausted"
RHO = 0.1
SMOOTHING_ALPHA = 0.5
MAX_BATCHES = 12
BATCH_SIZE = 139264 // 5          # 27,852 paths per pilot batch
EVAL_BUDGETS = [4096, 139264]
EVAL_SEEDS = 32
SEED_BASE = 20261601              # disjoint from 20261107-38, 20261201-32,
                                  # 20261401-464 blocks used elsewhere
QUANTILE = 0.1                    # level quantile within a batch
CAP = 80e6


def _country_losses(scenario: str, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eq_cap, rain_cap = (60e6, 20e6) if scenario == "adb-rain-cover" else (70e6, 10e6)
    loss_a = states[:, 0] * eq_cap / 4 + states[:, 2] * rain_cap
    loss_b = states[:, 1] * eq_cap / 4 + states[:, 3] * rain_cap
    return loss_a, loss_b


def _score(scenario: str, ids: np.ndarray) -> np.ndarray:
    states = np.minimum(ST[ids].sum(axis=1), [4, 4, 1, 1])
    loss_a, loss_b = _country_losses(scenario, states)
    return np.minimum(loss_a, loss_b) / CAP


def _sample_product(cdfs: list[np.ndarray], rng: np.random.Generator, n: int) -> np.ndarray:
    return np.stack(
        [np.searchsorted(cdfs[t], rng.random(n)) for t in range(3)], axis=1
    )


def cross_entropy_proposal(annual: np.ndarray, scenario: str, seed: int):
    """Run the multi-level CE loop; return (q_annual, trajectory, pilot_paths).

    The natural score S = min(capped losses)/cap has an atom at zero
    (one country suffering no loss over three years has probability ~0.9),
    so the batch-wide rho-quantile is degenerate at level 0 - a naive
    multi-level CE never leaves the atom (observed in a first run: twelve
    batches, level 0.0000 each, proposal TVD < 0.014). The level is
    therefore taken on the positive-score subset of each batch, which is
    the standard repair for score atoms; it uses no target information.
    """
    q = annual.copy()
    trajectory = []
    pilot_paths = 0
    rng = np.random.default_rng(seed)
    for batch in range(MAX_BATCHES):
        cdfs = []
        for t in range(3):
            cdf = q.cumsum()
            cdf[-1] = 1.0
            cdfs.append(cdf)
        ids = _sample_product(cdfs, rng, BATCH_SIZE)
        pilot_paths += BATCH_SIZE
        scores = _score(scenario, ids)
        positives = ids[scores > 0.0]
        if len(positives) >= 50:
            level = float(np.quantile(scores[scores > 0.0], 1.0 - RHO))
        else:
            order = np.argsort(scores)[-50:]
            level = float(scores[order].min())
        elite = ids[scores >= level]
        if len(elite) < 10:
            elite = ids[np.argsort(scores)[-10:]]
            level = float(scores[np.argsort(scores)[-10:]].min())
        counts = np.stack(
            [np.bincount(elite[:, t], minlength=len(annual)) for t in range(3)]
        )
        new_q = (counts.sum(axis=0) + SMOOTHING_ALPHA) / (
            counts.sum() + SMOOTHING_ALPHA * len(annual)
        )
        # defensive floor: never propose zero where p > 0 (infinite weights)
        floor = 1e-12
        new_q = np.maximum(new_q, floor)
        new_q /= new_q.sum()
        tvd = 0.5 * float(np.abs(new_q - q).sum())
        q = new_q
        trajectory.append({
            "batch": batch + 1,
            "level": level,
            "elite_size": int(len(elite)),
            "positive_paths_in_batch": int((scores > 0.0).sum()),
            "event_paths_in_batch": int((scores >= 1.0).sum()),
            "elite_mean_score": float(scores[scores >= level].mean()),
            "tvd_to_previous": tvd,
        })
        if level >= 1.0 and len(elite) >= 100:
            break
    return q, trajectory, pilot_paths


def run_evaluations(annual, q, values, exact, budget, seeds, seed_base):
    ratios = np.divide(annual, q, out=np.zeros_like(annual), where=q > 0)
    cdf = q.cumsum()
    cdf[-1] = 1.0
    estimates, covered = [], 0
    for rep in range(seeds):
        rng = np.random.default_rng(seed_base + rep)
        sampled = np.searchsorted(cdf, rng.random((budget, 3)))
        n = len(annual)
        path_ids = (sampled[:, 0] * n + sampled[:, 1]) * n + sampled[:, 2]
        weighted = np.prod(ratios[sampled], axis=1) * values[path_ids]
        est = float(weighted.mean())
        se = float(weighted.std(ddof=1) / math.sqrt(budget))
        if est - 1.959963984540054 * se <= exact <= est + 1.959963984540054 * se:
            covered += 1
        estimates.append(est)
    estimates = np.asarray(estimates)
    rmse = float(np.sqrt(np.mean((estimates - exact) ** 2)))
    return {
        "paths_per_replicate": budget,
        "seeds": seeds,
        "seed_range": f"{seed_base}..{seed_base + seeds - 1}",
        "empirical_rmse": rmse,
        "empirical_relative_rmse": rmse / exact,
        "bias": float(np.mean(estimates) - exact),
        "wald95_coverage": covered / seeds,
    }


def scenario_report(scenario: str) -> dict:
    annual, term, payoffs = model(scenario)
    exact = float(term @ payoffs[:, TARGET_INDEX])

    # 1e6-path enumeration for the target values (one pass, reused)
    ids_full = np.indices((len(annual),) * 3).reshape(3, -1).T
    weights = np.prod(annual[ids_full], axis=1)
    values = evaluate_paths(ids_full, payoffs)[:, TARGET_INDEX]
    if not math.isclose(float(weights @ values), exact, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError(f"{scenario}: enumeration disagrees with the term law")

    started = time.perf_counter()
    q_ce, trajectory, pilot_paths = cross_entropy_proposal(annual, scenario, SEED_BASE)
    ce_seconds = time.perf_counter() - started

    started = time.perf_counter()
    fit = tune(annual, payoffs[:, 0] / payoffs[:, 0].max(), ids_full, weights, values)
    tune_seconds = time.perf_counter() - started

    arms = {"adaptive_cross_entropy": {}, "tuned_is_same_seeds": {}}
    for budget in EVAL_BUDGETS:
        arms["adaptive_cross_entropy"][str(budget)] = run_evaluations(
            annual, q_ce, values, exact, budget, EVAL_SEEDS, SEED_BASE + 1000
        )
        est = []
        covered = 0
        for rep in range(EVAL_SEEDS):
            seed = SEED_BASE + 1000 + rep
            value = sample_importance(annual, payoffs, TARGET_INDEX, fit["theta"],
                                      budget, seed)
            est.append(value)
            # Wald interval from the empirical estimate is not available from
            # sample_importance; reuse the exact tuned variance for coverage.
            se = math.sqrt(fit["variance"] / budget)
            if value - 1.959963984540054 * se <= exact <= value + 1.959963984540054 * se:
                covered += 1
        est = np.asarray(est)
        rmse = float(np.sqrt(np.mean((est - exact) ** 2)))
        arms["tuned_is_same_seeds"][str(budget)] = {
            "paths_per_replicate": budget,
            "seeds": EVAL_SEEDS,
            "seed_range": f"{SEED_BASE + 1000}..{SEED_BASE + 1000 + EVAL_SEEDS - 1}",
            "empirical_rmse": rmse,
            "empirical_relative_rmse": rmse / exact,
            "bias": float(np.mean(est) - exact),
            "wald95_coverage": covered / EVAL_SEEDS,
        }

    r = EVAL_SEEDS
    return {
        "scenario": scenario,
        "target": TARGET_NAME,
        "exact_probability": exact,
        "adaptive_cross_entropy": {
            "family": "product-form annual proposal, non-parametric over 100 states per year",
            "rho": RHO,
            "smoothing_alpha": SMOOTHING_ALPHA,
            "max_batches": MAX_BATCHES,
            "batch_size": BATCH_SIZE,
            "batches_run": len(trajectory),
            "trajectory": trajectory,
            "final_level": trajectory[-1]["level"],
            "pilot_paths_charged": pilot_paths,
            "cold_start_paths": pilot_paths,
            "amortised_pilot_paths_per_evaluation": {
                "R=32": pilot_paths / 32,
                "R=1000": pilot_paths / 1000,
            },
            "tuning_seconds": ce_seconds,
            "tvd_to_p": 0.5 * float(np.abs(q_ce - annual).sum()),
            "arms": arms["adaptive_cross_entropy"],
        },
        "tuned_is": {
            "theta": fit["theta"],
            "objective_evaluations": fit["objective_evaluations"],
            "enumerated_paths_for_tuning": int(len(ids_full)),
            "tuning_seconds": tune_seconds,
            "exact_variance_rmse_at_anchor": math.sqrt(fit["variance"] / 139264),
            "arms": arms["tuned_is_same_seeds"],
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "adaptive-ce")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    scenarios = [scenario_report(s) for s in SCENARIOS]

    rows = []
    for s in scenarios:
        for budget in EVAL_BUDGETS:
            ce = s["adaptive_cross_entropy"]["arms"][str(budget)]
            ti = s["tuned_is"]["arms"][str(budget)]
            rows.append({
                "scenario": s["scenario"],
                "budget": budget,
                "method": "adaptive cross-entropy IS",
                "rel_rmse": ce["empirical_relative_rmse"],
                "coverage": ce["wald95_coverage"],
                "pilot_paths": s["adaptive_cross_entropy"]["pilot_paths_charged"],
                "cold_start_paths": s["adaptive_cross_entropy"]["cold_start_paths"],
            })
            rows.append({
                "scenario": s["scenario"],
                "budget": budget,
                "method": "tuned IS (existing, same seeds)",
                "rel_rmse": ti["empirical_relative_rmse"],
                "coverage": ti["wald95_coverage"],
                "pilot_paths": 0,
                "cold_start_paths": s["tuned_is"]["enumerated_paths_for_tuning"],
            })

    report = {
        "schema": "quantassess-adaptive-ce-v1",
        "experiment": "Adaptive cross-entropy IS vs existing tuned IS, dual-exhaustion target",
        "scope": "Classical sampler study on exact enumerations; pilots charged to the "
                 "adaptive method; no quantum or advantage claim.",
        "protocol": {
            "level_quantile": RHO,
            "smoothing": SMOOTHING_ALPHA,
            "pilot_batches": MAX_BATCHES,
            "batch_size": BATCH_SIZE,
            "eval_budgets": EVAL_BUDGETS,
            "eval_seeds": EVAL_SEEDS,
            "seed_base": SEED_BASE,
            "seed_disjointness": "tuning 20261107..38, schedule search 20261201..32, "
                                 "weighted-QAE study 20261401..464 all avoided",
            "logxio_precedent": "4,096-evaluation arm and 32 independent seeds follow "
                                "the logxio adaptive-cross-entropy protocol shape",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "provenance": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), ROOT / "quantassess/benchmark.py",
                      ROOT / "quantassess/tuned_baselines.py"]
        },
        "scenarios": scenarios,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.out / "comparison.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "written": str(args.out),
        "elapsed_seconds": report["elapsed_seconds"],
        "summary": [
            {
                "scenario": s["scenario"],
                "ce_pilot_paths": s["adaptive_cross_entropy"]["pilot_paths_charged"],
                "ce_rel_rmse_139k": round(s["adaptive_cross_entropy"]["arms"]["139264"]["empirical_relative_rmse"], 5),
                "tuned_rel_rmse_139k": round(s["tuned_is"]["arms"]["139264"]["empirical_relative_rmse"], 5),
                "ce_rel_rmse_4k": round(s["adaptive_cross_entropy"]["arms"]["4096"]["empirical_relative_rmse"], 5),
                "tuned_rel_rmse_4k": round(s["tuned_is"]["arms"]["4096"]["empirical_relative_rmse"], 5),
            }
            for s in scenarios
        ],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
