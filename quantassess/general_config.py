"""Generalise the qjlb adapter to arbitrary official configurations.

The public seven-case path in ``official_benchmark.solve_request`` dispatches DRB
requests through ``classical_dp(scenario=...)`` keyed by a frozen config-hash
allow-list.  That is correct for the five published scenarios but it cannot serve
holdout or sensitivity configurations, which vary term horizon, sub-limits,
common-rate multipliers, precipitation terms and the portfolio threshold.

This module keeps the same exact solver and the same capped-annual-convolution
semantics, but derives the hazard inputs from the request configuration instead
of a scenario name.  It is a drop-in used by ``solve_request`` when the config
hash is not in the public allow-list.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from .config_validation import (
    require_sublimits,
    require_term_years,
    require_threshold,
)

STATES = np.array(list(itertools.product(range(5), range(5), range(2), range(2))))
CAPS = np.array([4, 4, 1, 1])
DESTINATIONS = np.ravel_multi_index(
    np.minimum(STATES[:, None, :] + STATES[None, :, :], CAPS).reshape(-1, 4).T,
    (5, 5, 2, 2),
)

# Public earthquake calibration: annual exceedance probabilities per country and
# the same-event conditional trigger probabilities (brief Tables 1-2).
ANNUAL_EXCEEDANCE = {
    "KGZ": np.array([0.03883, 0.02331, 0.01790, 0.01184]),
    "TJK": np.array([0.03925, 0.01743, 0.01332, 0.01043]),
}
CONDITIONAL_TRIGGERS = {"TJK_given_KGZ": 0.075, "KGZ_given_TJK": 0.074}


def jump_rates(tail: np.ndarray) -> np.ndarray:
    """Compound-Poisson quarter-step rates from four annual tail probabilities."""
    tail = np.asarray(tail, dtype=float)
    if tail.shape != (4,):
        raise ValueError("annual earthquake tails must contain four probabilities")
    p0 = 1.0 - tail[0]
    if not (0.0 < p0 < 1.0):
        raise ValueError("invalid annual earthquake tail")
    p = np.array(tail[:-1]) - np.array(tail[1:])
    total = -np.log(p0)
    r1 = p[0] / p0
    r2 = p[1] / p0 - r1 * r1 / 2.0
    r3 = p[2] / p0 - r1 * r2 - r1**3 / 6.0
    rates = np.array([r1, r2, r3, total - r1 - r2 - r3])
    if np.any(rates < 0) or not np.all(np.isfinite(rates)):
        raise ValueError("annual tails do not support nonnegative Poisson jump rates")
    return rates


def annual_law(config: dict, terms_path: Path) -> np.ndarray:
    """Exact 100-state annual law for an arbitrary official DRB configuration."""
    config = dict(config)
    countries = list(config["countries"])
    if countries != ["KGZ", "TJK"]:
        raise ValueError("public earthquake calibration covers KGZ and TJK in that order")

    terms = json.loads(Path(terms_path).read_text(encoding="utf-8"))
    tails = terms["annual_earthquake_exceedance_probabilities"]
    rates = [jump_rates(np.asarray(tails[c], dtype=float)) for c in countries]
    totals = np.array([r.sum() for r in rates])

    conditionals = terms["same_event_conditional_trigger_probabilities"]
    common = float(
        np.mean(
            [
                totals[0] * conditionals["TJK_given_KGZ"],
                totals[1] * conditionals["KGZ_given_TJK"],
            ]
        )
        * float(config["earthquake_common_rate_multiplier"])
    )
    if common < 0.0 or common > float(totals.min()):
        raise ValueError("shared earthquake rate exceeds a country trigger rate")

    # Annual earthquake law on 25 states, row convention, capped at 4 quarter steps.
    generator = np.zeros((25, 25))
    for a, b in itertools.product(range(5), repeat=2):
        i = 5 * a + b
        for k in range(1, 5):
            generator[i, 5 * min(a + k, 4) + b] += (totals[0] - common) * rates[0][k - 1] / totals[0]
            generator[i, 5 * a + min(b + k, 4)] += (totals[1] - common) * rates[1][k - 1] / totals[1]
            for j in range(1, 5):
                generator[i, 5 * min(a + k, 4) + min(b + j, 4)] += (
                    common * rates[0][k - 1] / totals[0] * rates[1][j - 1] / totals[1]
                )
        generator[i, i] -= generator[i].sum()
    earthquake = np.asarray(_expm(generator))[0].reshape(5, 5)

    rain_probabilities = np.asarray(
        config["precipitation_annual_trigger_probability"], dtype=float
    )
    if rain_probabilities.shape != (2,) or np.any(rain_probabilities <= 0) or np.any(rain_probabilities >= 1):
        raise ValueError("precipitation trigger probabilities must lie in (0, 1)")
    share = float(config["precipitation_common_rate_share"])
    multiplier = float(config["precipitation_rate_multiplier"])
    if not 0.0 <= share <= 1.0 or not multiplier > 0:
        raise ValueError("invalid precipitation common share or rate multiplier")
    rain_rates = -np.log1p(-rain_probabilities) * multiplier
    common_rain = share * float(rain_rates.min())
    neither = float(np.exp(-(rain_rates.sum() - common_rain)))
    a_only = float(np.exp(-rain_rates[1]) - neither)
    b_only = float(np.exp(-rain_rates[0]) - neither)
    both = 1.0 - neither - a_only - b_only
    rain = np.array([[neither, b_only], [a_only, both]])

    law = np.outer(earthquake, rain).ravel()
    law = np.maximum(law, 0.0)
    return law / law.sum()


def _expm(matrix: np.ndarray):
    from scipy.linalg import expm

    return expm(matrix)


def term_law(annual: np.ndarray, years: int) -> np.ndarray:
    """Capped annual convolution over ``years`` independent years."""
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 10:
        raise ValueError("term_years must be an integer from 1 to 10")
    term = np.asarray(annual, dtype=float).ravel()
    for _ in range(years - 1):
        term = np.bincount(
            DESTINATIONS.ravel(),
            weights=np.outer(term, annual).ravel(),
            minlength=len(STATES),
        )
    term = np.maximum(term, 0.0)
    return term / term.sum()


def config_targets(config: dict, terms_path: Path) -> np.ndarray:
    """Five DRB metrics for an arbitrary official configuration."""
    # Same input contract as the official loader; see config_validation.
    term_years = require_term_years(config["term_years"])
    eq_limit_list, rain_limit_list = require_sublimits(config)
    threshold = require_threshold(config)
    term = term_law(annual_law(config, terms_path), term_years)
    eq_limit = np.asarray(eq_limit_list, dtype=float)
    rain_limit = np.asarray(rain_limit_list, dtype=float)
    country_loss = STATES[:, :2] * eq_limit / 4.0 + STATES[:, 2:] * rain_limit
    total = country_loss.sum(axis=1)
    principal = eq_limit + rain_limit
    return np.array(
        [
            float(term @ total),
            float(term[np.all(country_loss > 0.0, axis=1)].sum()),
            float(term[total > threshold].sum()),
            float(term @ np.maximum(total - threshold, 0.0)),
            float(term[np.all(country_loss >= principal, axis=1)].sum()),
        ]
    )
