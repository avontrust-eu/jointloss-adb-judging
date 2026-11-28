"""Gamma priors for Poisson rates, updated with the binary trigger likelihood."""

import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, xlogy
from .benchmark import model

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261112


def rain_law(rates, years):
    rates = np.asarray(rates, dtype=float)
    if (
        rates.ndim != 2
        or rates.shape[1] != 3
        or not np.all(np.isfinite(rates))
        or np.any(rates < 0)
        or not np.isfinite(years)
        or years < 0
    ):
        raise ValueError(
            "Require nonnegative rates with shape (draws, 3) and a finite horizon"
        )
    a, b, c = rates.T
    p00 = np.exp(-years * (a + b + c))
    p10 = np.exp(-years * (b + c)) - p00
    p01 = np.exp(-years * (a + c)) - p00
    return np.column_stack([p00, p01, p10, 1 - p00 - p01 - p10])


def posterior(counts, rate_samples):
    counts = np.asarray(counts)
    if (
        counts.shape != (4,)
        or np.any(counts < 0)
        or not np.all(np.isfinite(counts))
        or np.any(counts != np.floor(counts))
        or counts.sum() == 0
    ):
        raise ValueError("Require four nonnegative integer counts with positive total")
    log_weights = np.sum(
        xlogy(counts[None, :], np.maximum(rain_law(rate_samples, 1), 0)), axis=1
    )
    if not np.any(np.isfinite(log_weights)):
        raise ValueError(
            "Observed counts are impossible under every supplied rate sample"
        )
    weights = np.exp(log_weights - logsumexp(log_weights))
    return weights, float(1 / np.sum(weights**2))


def weighted_quantile(values, weights, probability):
    order = np.argsort(values)
    return float(np.interp(probability, np.cumsum(weights[order]), values[order]))


def run(out=None):
    rng = np.random.default_rng(SEED)
    mu = -np.log(0.98)
    truth = np.array([0.75 * mu, 0.75 * mu, 0.25 * mu])
    samples = rng.gamma(shape=1, scale=truth, size=(12000, 3))
    _, reference, F = model("adb-base")
    eq = reference.reshape(25, 4).sum(axis=1)
    payoff = np.einsum("i,ijk->jk", eq, F.reshape(25, 4, 5))
    target_samples = rain_law(samples, 3) @ payoff
    exact = reference @ F
    cases = []
    for years in [20, 50, 100, 500]:
        histories = []
        for repeat in range(50):
            counts = rng.multinomial(years, rain_law(truth[None, :], 1)[0])
            weights, ess = posterior(counts, samples)
            intervals = [
                [
                    weighted_quantile(target_samples[:, j], weights, 0.025),
                    weighted_quantile(target_samples[:, j], weights, 0.975),
                ]
                for j in range(5)
            ]
            histories.append(
                {
                    "repeat": repeat,
                    "counts_00_01_10_11": counts.tolist(),
                    "posterior_effective_samples": ess,
                    "posterior_mean_targets": (weights @ target_samples).tolist(),
                    "credible95_targets": intervals,
                    "covers_truth": [
                        bool(lo <= v <= hi) for (lo, hi), v in zip(intervals, exact)
                    ],
                }
            )
        cases.append(
            {
                "history_years": years,
                "histories": histories,
                "mean_credible_width": [
                    float(
                        np.mean(
                            [
                                h["credible95_targets"][j][1]
                                - h["credible95_targets"][j][0]
                                for h in histories
                            ]
                        )
                    )
                    for j in range(5)
                ],
                "coverage_count": [
                    sum(h["covers_truth"][j] for h in histories) for j in range(5)
                ],
                "minimum_posterior_ess": min(
                    h["posterior_effective_samples"] for h in histories
                ),
            }
        )
    result = {
        "seed": SEED,
        "scope": "Synthetic annual binary rain triggers; earthquake/severity parameters fixed; independent perils",
        "method": "Gamma(shape=1, rate=1/public-brief-rate) priors; exact four-category likelihood; 12000 prior importance samples",
        "prior_means": truth.tolist(),
        "truth_targets": exact.tolist(),
        "state_order": ["00", "01", "10", "11"],
        "repetitions": 50,
        "posterior_gate": (
            "PASS"
            if min(c["minimum_posterior_ess"] for c in cases) >= 50
            else "FAIL_LOW_ESS"
        ),
        "limitations": [
            "Public-brief-centred priors are synthetic assumptions.",
            "Posterior integration is approximate; ESS does not certify accuracy.",
            "Intervals condition on fixed EQ and severity parameters.",
            "Synthetic coverage is descriptive; no real-data or superiority claim.",
        ],
        "cases": cases,
    }
    Path(out or ROOT / "dist/data-limited.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    result = run()
    print("Posterior gate:", result["posterior_gate"])
