"""Importance-weighted QAE prototype on the dual-exhaustion target.

Three estimators are compared per scenario with one shared proposal:

  plain QAE      proposal = p (an indicator target cannot be tilted without
                 reweighting, so plain QAE is the untilted control);
  weighted QAE   proposal q (the existing tuned family), flag rotated by
                 f(x) w(x) / W with the TIGHT normalisation
                 W = max_x f(x) prod_t r_t(x_t) enumerated over all
                 1,000,000 term paths;
  classical IS   the same q with likelihood-ratio weights (the existing
                 tuned importance-sampling estimator).

Quantum arms sample the exact Grover curve of the encoded amplitude
(ideal Bernoulli, not hardware) under the frozen canonical_6_uniform_2048
schedule: powers [0, 1, 2, 4, 8, 16], 2048 shots each, A-calls per
replicate = 2048 * sum(2k+1) = 139,264. Estimators are the house
likelihood_fit MLE with nominal LR95 intervals. 64 replicates.
Classical arm: 139,264 paths on 32 fresh seeds.

The factorised normalisation W_fact = max(f) * prod_t max(r_t) is reported
beside the tight W: the gap is the Grover-power penalty a factorised
likelihood-ratio circuit would pay against the tight bound.

Scope: estimator study on exact enumerations. No hardware, no advantage
claim, no claim that weighted QAE replaces tuned classical IS.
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

from .benchmark import SCENARIOS, model
from .quantum_candidate import likelihood_fit
from .tuned_baselines import exact_variance, path_law, proposal, tune

ROOT = Path(__file__).resolve().parents[1]

POWERS = [0, 1, 2, 4, 8, 16]
SHOTS_PER_POWER = 2048
A_CALLS_PER_REPLICATE = SHOTS_PER_POWER * sum(2 * k + 1 for k in POWERS)  # 139,264
QUANTUM_REPEATS = 64
CLASSICAL_SEEDS = 32
CLASSICAL_BUDGET = A_CALLS_PER_REPLICATE
QAE_SEED_BASE = 20261401          # disjoint from tuning (20261107..38) and
IS_SEED_BASE = 20261401           # schedule-search (20261201..32) seed blocks
TARGET_INDEX = 4                  # Both exhausted
TARGET_NAME = "Both exhausted"


def _path_weights(ratios, n_states):
    """prod of three annual ratios for every term path, (k, j, i) order."""
    outer = ratios[:, None] * ratios[None, :]
    w = np.empty(n_states**3, dtype=float)
    pos = 0
    for k in range(n_states):
        w[pos:pos + n_states * n_states] = (outer * ratios[k]).reshape(-1)
        pos += n_states * n_states
    return w


def qae_curve(a_encoded):
    """Exact ideal Grover probabilities for the frozen schedule."""
    theta = math.asin(math.sqrt(min(max(a_encoded, 0.0), 1.0)))
    return [math.sin((2 * k + 1) * theta) ** 2 for k in POWERS]


def run_quantum_arm(a_encoded, seed_base, repeats):
    """Ideal-Bernoulli QAE replicates under the frozen schedule."""
    probs = np.array(qae_curve(a_encoded))
    estimates, covered_lr, covered_cp, interval_counts = [], 0, 0, []
    for rep in range(repeats):
        rng = np.random.default_rng(seed_base + rep)
        hits = rng.binomial(SHOTS_PER_POWER, np.clip(probs, 0.0, 1.0))
        fit = likelihood_fit(hits, SHOTS_PER_POWER, POWERS)
        estimates.append(fit["estimate"])
        intervals = fit["nominal_lr95_intervals"]
        interval_counts.append(len(intervals))
        if any(lo <= a_encoded <= hi for lo, hi in intervals):
            covered_lr += 1
    estimates = np.asarray(estimates)
    rmse = float(np.sqrt(np.mean((estimates - a_encoded) ** 2)))
    return {
        "encoded_probability": a_encoded,
        "repeats": repeats,
        "empirical_rmse": rmse,
        "empirical_relative_rmse": rmse / a_encoded if a_encoded else None,
        "bias": float(np.mean(estimates) - a_encoded),
        "lr95_coverage": covered_lr / repeats,
        "mean_intervals_per_fit": float(np.mean(interval_counts)),
        "A_calls_per_replicate": A_CALLS_PER_REPLICATE,
        "seeds": f"{seed_base}..{seed_base + repeats - 1}",
        "schedule": {"powers": POWERS, "shots_per_power": SHOTS_PER_POWER},
    }


def scenario_report(scenario: str) -> dict:
    annual, term, payoffs = model(scenario)
    ids, weights, values_all = path_law(annual, payoffs)
    values = values_all[:, TARGET_INDEX]
    exact = float(term @ payoffs[:, TARGET_INDEX])
    if not math.isclose(float(weights @ values), exact, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError(f"{scenario}: enumeration disagrees with the term law")

    fit = tune(annual, payoffs[:, 0] / payoffs[:, 0].max(), ids, weights, values)
    q = proposal(annual, payoffs[:, 0] / payoffs[:, 0].max(), fit["theta"])

    ratios = np.divide(annual, q, out=np.zeros_like(annual), where=q > 0)
    w_paths = _path_weights(ratios, len(annual))
    event = values > 0.5
    n_event = int(event.sum())
    w_tight = float(w_paths[event].max())
    w_fact = float(ratios.max() ** 3)
    a_weighted = exact / w_tight

    plain = run_quantum_arm(exact, QAE_SEED_BASE, QUANTUM_REPEATS)
    weighted = run_quantum_arm(a_weighted, QAE_SEED_BASE + 1000, QUANTUM_REPEATS)

    # classical IS, same proposal, fresh seeds
    cdf = q.cumsum()
    cdf[-1] = 1.0
    estimates, covered = [], 0
    for rep in range(CLASSICAL_SEEDS):
        rng = np.random.default_rng(IS_SEED_BASE + rep)
        sampled = np.searchsorted(cdf, rng.random((CLASSICAL_BUDGET, 3)))
        w = np.prod(ratios[sampled], axis=1)
        n_states = len(annual)
        path_ids = (sampled[:, 0] * n_states + sampled[:, 1]) * n_states + sampled[:, 2]
        vals = w * event[path_ids].astype(float)
        est = float(vals.mean())
        se = float(vals.std(ddof=1) / math.sqrt(CLASSICAL_BUDGET))
        if est - 1.959963984540054 * se <= exact <= est + 1.959963984540054 * se:
            covered += 1
        estimates.append(est)
    estimates = np.asarray(estimates)
    is_rmse = float(np.sqrt(np.mean((estimates - exact) ** 2)))
    classical = {
        "paths_per_replicate": CLASSICAL_BUDGET,
        "seeds": CLASSICAL_SEEDS,
        "seed_range": f"{IS_SEED_BASE}..{IS_SEED_BASE + CLASSICAL_SEEDS - 1}",
        "empirical_rmse": is_rmse,
        "empirical_relative_rmse": is_rmse / exact,
        "bias": float(np.mean(estimates) - exact),
        "wald95_coverage": covered / CLASSICAL_SEEDS,
        "exact_variance_rmse": math.sqrt(fit["variance"] / CLASSICAL_BUDGET),
    }

    return {
        "scenario": scenario,
        "target": TARGET_NAME,
        "exact_probability": exact,
        "proposal": {
            "family": "q = 0.05 p + 0.95 normalize(p exp(theta annual_loss/max_loss))",
            "theta": fit["theta"],
            "tuned_variance": fit["variance"],
            "objective_evaluations": fit["objective_evaluations"],
        },
        "W_tight": w_tight,
        "W_factorised": w_fact,
        "W_fact_over_W_tight": w_fact / w_tight,
        "event_paths": n_event,
        "encoded_probability": {
            "plain": exact,
            "weighted_tight": a_weighted,
            "weighted_factorised": exact / w_fact,
        },
        "grover_powers_for_pi2": {
            "plain": (math.pi / 2) / (2 * math.asin(math.sqrt(min(exact, 1.0)))) if exact > 0 else None,
            "weighted_tight": (math.pi / 2) / (2 * math.asin(math.sqrt(min(a_weighted, 1.0)))) if 0 < a_weighted < 1 else None,
            "weighted_factorised": (math.pi / 2) / (2 * math.asin(math.sqrt(min(exact / w_fact, 1.0)))) if 0 < exact / w_fact < 1 else None,
        },
        "setup_costs": {
            "tuning_enumerated_paths": int(len(ids)),
            "tuning_objective_evaluations": fit["objective_evaluations"],
            "tight_W_enumerated_paths": int(w_paths.size),
            "note": "Enumeration units (one pass over 1e6 term paths each); "
                    "tuning and tight-W enumeration are one-off, shared by the "
                    "quantum and classical arms that use q.",
        },
        "arms": {"plain_qae": plain, "weighted_qae": weighted, "classical_is": classical},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "weighted-qae")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    scenarios = [scenario_report(s) for s in SCENARIOS]

    anchor = scenarios[0]
    validation = {
        "gate": "plain-QAE relative RMSE on adb-base within 10% of the saved "
                "short-schedule historical value (0.1095 at 139,264 A-calls)",
        "historical_relative_rmse": 0.1095,
        "this_run_relative_rmse": anchor["arms"]["plain_qae"]["empirical_relative_rmse"],
    }
    validation["pass"] = bool(
        abs(validation["this_run_relative_rmse"] - 0.1095) / 0.1095 < 0.10
    )

    report = {
        "schema": "quantassess-weighted-qae-prototype-v1",
        "experiment": "Importance-weighted QAE vs plain QAE vs classical IS, "
                      "one shared tuned proposal per scenario, dual-exhaustion target",
        "scope": "Ideal-Bernoulli estimator study from exact enumerations; "
                 "no hardware, no shots from a circuit, no advantage claim.",
        "query_definition": {
            "classical": "one simulated three-year term path (three annual draws)",
            "qae": "one A or inverse-A application, counted equally; 2k+1 per shot",
        },
        "budget": {
            "A_calls_per_replicate": A_CALLS_PER_REPLICATE,
            "classical_paths_per_replicate": CLASSICAL_BUDGET,
            "quantum_repeats": QUANTUM_REPEATS,
            "classical_seeds": CLASSICAL_SEEDS,
            "schedule": "canonical_6_uniform_2048 (frozen; dist/estimator_schedule_search.json)",
        },
        "target": {"name": TARGET_NAME, "index": TARGET_INDEX},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "provenance": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                ROOT / "quantassess/benchmark.py",
                ROOT / "quantassess/tuned_baselines.py",
                ROOT / "quantassess/quantum_candidate.py",
            ]
        },
        "validation": validation,
        "scenarios": scenarios,
        "elapsed_seconds": time.perf_counter() - started,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    rows = []
    for s in scenarios:
        for arm, key in [
            ("plain QAE", "plain_qae"),
            ("weighted QAE (tight W)", "weighted_qae"),
            ("classical IS (same proposal)", "classical_is"),
        ]:
            a = s["arms"][key]
            rows.append({
                "scenario": s["scenario"],
                "exact": s["exact_probability"],
                "W_tight": s["W_tight"],
                "W_factorised": s["W_factorised"],
                "encoded_probability": a.get("encoded_probability", s["exact_probability"]),
                "method": arm,
                "budget": a.get("A_calls_per_replicate", a.get("paths_per_replicate")),
                "budget_unit": "A-calls" if "A_calls_per_replicate" in a else "classical paths",
                "rel_rmse": a["empirical_relative_rmse"],
                "bias": a["bias"],
                "coverage": a.get("lr95_coverage", a.get("wald95_coverage")),
                "repeats": a.get("repeats", a.get("seeds")),
            })
    with (args.out / "comparison.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "written": str(args.out),
        "validation_pass": validation["pass"],
        "elapsed_seconds": report["elapsed_seconds"],
        "summary": [
            {
                "scenario": s["scenario"],
                "W_tight": round(s["W_tight"], 6),
                "W_fact_over_W": round(s["W_fact_over_W_tight"], 2),
                "plain_qae_rel_rmse": round(s["arms"]["plain_qae"]["empirical_relative_rmse"], 5),
                "weighted_qae_rel_rmse": round(s["arms"]["weighted_qae"]["empirical_relative_rmse"], 5),
                "classical_is_rel_rmse": round(s["arms"]["classical_is"]["empirical_relative_rmse"], 5),
            }
            for s in scenarios
        ],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
