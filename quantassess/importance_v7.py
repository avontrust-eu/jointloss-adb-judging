"""Classical conditional importance-sampling pilot for joint exhaustion.
Private outcomes are integrated analytically, and independent perils separately.
Empirical variance is not a certified upper bound, especially in rare-event IS.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import time, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t
from .frontier_v7 import model
from .exact_network import local_conditionals, capped_weights

ROOT = Path(__file__).resolve().parents[1]


def prepare(mats, events):
    tables, shared, cap = local_conditionals(mats, events)
    return (
        np.array(tables),
        shared,
        cap,
        [capped_weights(rate, 3, cap) for rate, g in shared],
    )


def sample(info, N, beta, seed):
    tables, shared, cap, weights = info
    n = len(tables)
    rng = np.random.default_rng(seed)
    counts = np.zeros((N, n), np.int16)
    lw = np.zeros(N)
    for (rate, group), p in zip(shared, weights):
        logq = np.log(p) + beta * np.arange(cap + 1)
        logq -= logsumexp(logq)
        q = np.exp(logq)
        draw = np.searchsorted(np.cumsum(q), rng.random(N))
        draw = np.minimum(draw, cap)
        for i in group:
            counts[:, i] += draw
        lw += np.log(p[draw]) - logq[draw]
    for i in range(n):
        lw += np.log(tables[i, np.minimum(counts[:, i], cap), cap])
    lm = logsumexp(lw) - np.log(N)
    l2 = logsumexp(2 * lw) - np.log(N)
    return {
        "log_mean": float(lm),
        "relative_variance": float(max(0, np.expm1(l2 - 2 * lm))),
    }


def study():
    out = {
        "scope": "Conditional IS pilot, not a certified variance bound. Equal N independent paths per peril; product of separate sample means. No quantum experiment.",
        "cases": [],
    }
    for n, kind, k in [
        (8, "band", 2),
        (16, "band", 2),
        (16, "band", 3),
        (32, "random-cycles", 3),
        (64, "random-cycles", 3),
    ]:
        t = time.perf_counter()
        E, ev, R, rv = model(n, kind, k)
        infos = [prepare(E, ev), prepare(R, rv)]
        chosen = []
        training = []
        for j, info in enumerate(infos):
            pilot = [
                dict(beta=b, **sample(info, 4096, b, 7100 + j))
                for b in [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]
            ]
            training.append(pilot)
            chosen.append(min(pilot, key=lambda p: p["relative_variance"])["beta"])
        fit = time.perf_counter() - t
        rep = []
        paths = 65536 if n == 8 else 16384
        repeats = 16 if n == 8 else 8
        for seed in range(repeats):
            t = time.perf_counter()
            a = sample(infos[0], paths, chosen[0], 83000 + 2 * seed)
            b = sample(infos[1], paths, chosen[1], 83001 + 2 * seed)
            rep.append(
                {
                    "seconds": time.perf_counter() - t,
                    "log_probability_estimate": a["log_mean"] + b["log_mean"],
                    "eq_relative_variance": a["relative_variance"],
                    "rain_relative_variance": b["relative_variance"],
                    "asymptotic_pair_relative_variance": a["relative_variance"]
                    + b["relative_variance"],
                }
            )
        lm = logsumexp([r["log_probability_estimate"] for r in rep]) - np.log(len(rep))
        scaled = np.exp(np.array([r["log_probability_estimate"] for r in rep]) - lm)
        rel_se = float(scaled.std(ddof=1) / np.sqrt(repeats))
        halfwidth = float(student_t.ppf(0.975, repeats - 1) * rel_se)
        empirical_v = max(
            float(np.mean([r["asymptotic_pair_relative_variance"] for r in rep])),
            float(paths * scaled.var(ddof=1)),
        )
        frontier = json.loads((ROOT / "dist" / "frontier-v7.json").read_text())
        matching = next(
            c
            for c in frontier["cases"]
            if (c["countries"], c["topology"], c["overlap"]) == (n, kind, k)
        )
        ref = next(
            (
                runs[0]["all_exhaustion"]
                for runs in matching["methods"].values()
                if runs[0]["status"] == "completed"
            ),
            None,
        )
        relative_error = abs(float(np.exp(lm)) / ref - 1) if ref else None
        out["cases"].append(
            {
                "countries": n,
                "topology": kind,
                "overlap": k,
                "fit_seconds": fit,
                "paths_per_peril_per_repeat": paths,
                "training": training,
                "chosen_beta": chosen,
                "validation": rep,
                "probability_estimate": float(np.exp(lm)),
                "pair_seconds_per_path": float(
                    np.median([r["seconds"] / paths for r in rep])
                ),
                "median_asymptotic_relative_variance": float(
                    np.median([r["asymptotic_pair_relative_variance"] for r in rep])
                ),
                "conservative_empirical_relative_variance": empirical_v,
                "replicate_relative_se": rel_se,
                "nominal_relative_95_t_halfwidth": halfwidth,
                "exact_reference": ref,
                "relative_error_vs_exact": relative_error,
                "pilot_precision_gate": bool(
                    halfwidth <= 0.05
                    and (relative_error is None or relative_error <= 0.05)
                ),
            }
        )
        (ROOT / "dist" / "importance-v7.json").write_text(json.dumps(out, indent=2))
        print("IS", n, kind, k, chosen, flush=True)


if __name__ == "__main__":
    study()
