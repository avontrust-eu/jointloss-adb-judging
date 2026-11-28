"""Numpy-free exact DRB solver.

``quantassess.general_config`` reproduces the official capped-annual-convolution
model with numpy and ``scipy.linalg.expm``. Both imports cost more than the whole
computation: on the reference pod, ``import numpy`` is 0.153 s and
``numpy + scipy.linalg`` is 0.496 s, while the arithmetic itself is ~3 ms.

This module is a drop-in for ``general_config.config_targets`` that imports only
the standard library. The matrix exponential is evaluated by **uniformization**
instead of a Padé/Taylor exponential: for a generator ``G`` with
``Lambda >= max_i |G_ii|``, ``S = I + G/Lambda`` is row-stochastic and

    expm(G) = sum_k exp(-Lambda) Lambda^k / k! * S^k

Only row 0 is needed, so each term is a matrix-vector product (25x25) rather than
a full matrix exponential. ``Lambda`` here is ~0.2, so ~10 terms reach 1e-18.

Validated against ``general_config.config_targets`` (numpy + scipy) on the public
scenarios and on generated holdout/sensitivity configurations.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

from .config_validation import (
    require_sublimits,
    require_term_years,
    require_threshold,
)

STATES = list(itertools.product(range(5), range(5), range(2), range(2)))
CAPS = (4, 4, 1, 1)
_INDEX = {state: i for i, state in enumerate(STATES)}
N = len(STATES)

# Public earthquake calibration: annual exceedance probabilities per country and
# the same-event conditional trigger probabilities (brief Tables 1-2).
ANNUAL_EXCEEDANCE = {
    "KGZ": (0.03883, 0.02331, 0.01790, 0.01184),
    "TJK": (0.03925, 0.01743, 0.01332, 0.01043),
}
CONDITIONAL_TRIGGERS = {"TJK_given_KGZ": 0.075, "KGZ_given_TJK": 0.074}

def _flat(a, b, r0, r1):
    return 4 * (5 * a + b) + 2 * r0 + r1


# dest[i][j] = flattened index of min(STATES[i] + STATES[j], CAPS), built with
# integer arithmetic (the dict/tuple version cost ~5 ms of every fresh process).
DESTINATIONS = [
    [
        _flat(min(a + c, 4), min(b + d, 4), min(r0 + s0, 1), min(r1 + s1, 1))
        for (c, d, s0, s1) in STATES
    ]
    for (a, b, r0, r1) in STATES
]


def jump_rates(tail) -> list[float]:
    """Compound-Poisson quarter-step rates from four annual tail probabilities."""
    if len(tail) != 4:
        raise ValueError("annual earthquake tails must contain four probabilities")
    p0 = 1.0 - tail[0]
    if not (0.0 < p0 < 1.0):
        raise ValueError("invalid annual earthquake tail")
    p = [tail[i] - tail[i + 1] for i in range(3)]
    total = -math.log(p0)
    r1 = p[0] / p0
    r2 = p[1] / p0 - r1 * r1 / 2.0
    r3 = p[2] / p0 - r1 * r2 - r1**3 / 6.0
    rates = [r1, r2, r3, total - r1 - r2 - r3]
    if any(r < 0 for r in rates) or not all(math.isfinite(r) for r in rates):
        raise ValueError("annual tails do not support nonnegative Poisson jump rates")
    return rates


def _expm_row0(generator: list[list[float]]) -> list[float]:
    """Row 0 of ``expm(generator)`` by uniformization."""
    n = len(generator)
    lam = max(-generator[i][i] for i in range(n))
    if lam == 0.0:
        return [1.0] + [0.0] * (n - 1)

    # S = I + G/lam, row-stochastic.
    s_row = [[(1.0 if i == j else 0.0) + generator[i][j] / lam for j in range(n)] for i in range(n)]

    weight = math.exp(-lam)
    term = [1.0] + [0.0] * (n - 1)
    acc = [weight * x for x in term]
    for k in range(1, 200):
        term = [sum(term[i] * s_row[i][j] for i in range(n)) for j in range(n)]
        weight *= lam / k
        if weight < 1e-20:
            break
        acc = [a + weight * t for a, t in zip(acc, term)]
    return acc


def annual_law(config: dict, terms_path: Path) -> list[float]:
    """Exact 100-state annual law for an arbitrary official DRB configuration."""
    countries = list(config["countries"])
    if countries != ["KGZ", "TJK"]:
        raise ValueError("public earthquake calibration covers KGZ and TJK in that order")

    terms = json.loads(Path(terms_path).read_text(encoding="utf-8"))
    tails = terms["annual_earthquake_exceedance_probabilities"]
    rates = [jump_rates(tails[c]) for c in countries]
    totals = [sum(r) for r in rates]

    conditionals = terms["same_event_conditional_trigger_probabilities"]
    common = (
        (totals[0] * conditionals["TJK_given_KGZ"]
         + totals[1] * conditionals["KGZ_given_TJK"])
        / 2.0
        * float(config["earthquake_common_rate_multiplier"])
    )
    if common < 0.0 or common > min(totals):
        raise ValueError("shared earthquake rate exceeds a country trigger rate")

    generator = [[0.0] * 25 for _ in range(25)]
    for a, b in itertools.product(range(5), repeat=2):
        i = 5 * a + b
        row = generator[i]
        for k in range(1, 5):
            rk0 = rates[0][k - 1] / totals[0]
            row[5 * min(a + k, 4) + b] += (totals[0] - common) * rk0
            row[5 * a + min(b + k, 4)] += (totals[1] - common) * rates[1][k - 1] / totals[1]
            for j in range(1, 5):
                row[5 * min(a + k, 4) + min(b + j, 4)] += (
                    common * rk0 * rates[1][j - 1] / totals[1]
                )
        row[i] -= sum(row)
    earthquake = _expm_row0(generator)

    rain_probabilities = config["precipitation_annual_trigger_probability"]
    if len(rain_probabilities) != 2 or any(p <= 0 or p >= 1 for p in rain_probabilities):
        raise ValueError("precipitation trigger probabilities must lie in (0, 1)")
    share = float(config["precipitation_common_rate_share"])
    multiplier = float(config["precipitation_rate_multiplier"])
    if not 0.0 <= share <= 1.0 or not multiplier > 0:
        raise ValueError("invalid precipitation common share or rate multiplier")
    rain_rates = [-math.log1p(-p) * multiplier for p in rain_probabilities]
    common_rain = share * min(rain_rates)
    neither = math.exp(-(rain_rates[0] + rain_rates[1] - common_rain))
    a_only = math.exp(-rain_rates[1]) - neither
    b_only = math.exp(-rain_rates[0]) - neither
    both = 1.0 - neither - a_only - b_only
    rain = (neither, b_only, a_only, both)

    law = [0.0] * N
    for a in range(5):
        for b in range(5):
            e = earthquake[5 * a + b]
            base = 4 * (5 * a + b)
            for r in range(4):
                law[base + r] = e * rain[r]
    law = [x if x > 0.0 else 0.0 for x in law]
    total = sum(law)
    return [x / total for x in law]


def term_law(annual: list[float], years: int) -> list[float]:
    """Capped annual convolution over ``years`` independent years."""
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 10:
        raise ValueError("term_years must be an integer from 1 to 10")
    term = list(annual)
    for _ in range(years - 1):
        new = [0.0] * N
        for i in range(N):
            ti = term[i]
            if ti == 0.0:
                continue
            dest = DESTINATIONS[i]
            for j in range(N):
                new[dest[j]] += ti * annual[j]
        term = new
    term = [x if x > 0.0 else 0.0 for x in term]
    total = sum(term)
    return [x / total for x in term]


def config_targets(config: dict, terms_path: Path) -> list[float]:
    """Five DRB metrics for an arbitrary official configuration."""
    # Reject fractional horizons and non-positive sub-limits here: this path
    # bypasses the official loader, which would otherwise never see the request.
    term_years = require_term_years(config["term_years"])
    eq_limit, rain_limit = require_sublimits(config)
    threshold = require_threshold(config)
    term = term_law(annual_law(config, terms_path), term_years)
    principal0 = eq_limit[0] + rain_limit[0]
    principal1 = eq_limit[1] + rain_limit[1]

    expected = 0.0
    joint_attachment = 0.0
    exceedance = 0.0
    stop_loss = 0.0
    both_exhausted = 0.0
    for i, (a, b, r0, r1) in enumerate(STATES):
        w = term[i]
        if w == 0.0:
            continue
        loss0 = a * eq_limit[0] / 4.0 + r0 * rain_limit[0]
        loss1 = b * eq_limit[1] / 4.0 + r1 * rain_limit[1]
        total_loss = loss0 + loss1
        expected += w * total_loss
        if loss0 > 0.0 and loss1 > 0.0:
            joint_attachment += w
        if total_loss > threshold:
            exceedance += w
            stop_loss += w * (total_loss - threshold)
        if loss0 >= principal0 and loss1 >= principal1:
            both_exhausted += w
    return [expected, joint_attachment, exceedance, stop_loss, both_exhausted]
