"""Validation for official configuration values.

The optimised DRB path (``pure_drb.config_targets``) and the numpy reference
(``general_config.config_targets``) both compute targets directly from a raw
configuration dictionary, without constructing the official ``qjlb`` model.
They must therefore enforce the same input constraints the official loader
enforces, otherwise the two paths silently disagree on inputs that the official
harness would refuse.

Two constraints are enforced here:

* ``term_years`` must be an integer in 1..10. A fractional horizon such as 3.7
  is rejected rather than truncated by ``int()``: truncation would report the
  metrics of a three-year bond for a request describing a 3.7-year one.
* Each sub-limit list must contain exactly two finite, strictly positive
  values. Checking only the length accepts ``[0, 0]`` or negative limits and
  produces plausible-looking but meaningless numbers.
* ``portfolio_threshold_usd`` must be finite and nonnegative. Zero is permitted
  (the official loader passes ``allow_zero=True``); a negative threshold is not.

The official loader (``qjlb.bond.Bond.__init__``) applies these same rules, so
rejection here matches harness behaviour instead of diverging from it.
"""

from __future__ import annotations

import math

TERM_YEARS_ERROR = "term_years must be an integer from 1 to 10"
SUBLIMIT_ERROR = "{name} must contain two positive values"
THRESHOLD_ERROR = "portfolio_threshold_usd must be a finite nonnegative value"


def require_term_years(value: object) -> int:
    """Return ``value`` if it is an integer horizon in 1..10, else raise."""
    # bool is an int subclass; True would otherwise pass as a one-year term.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(TERM_YEARS_ERROR)
    if not 1 <= value <= 10:
        raise ValueError(TERM_YEARS_ERROR)
    return value


def require_sublimits(config: dict) -> tuple[list[float], list[float]]:
    """Return ``(earthquake_limits, precipitation_limits)`` validated positive."""
    limits: list[list[float]] = []
    for name in ("earthquake_sublimit_usd", "precipitation_sublimit_usd"):
        values = config[name]
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError(SUBLIMIT_ERROR.format(name=name))
        checked = []
        for value in values:
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(SUBLIMIT_ERROR.format(name=name))
            checked.append(number)
        limits.append(checked)
    return limits[0], limits[1]


def require_threshold(config: dict) -> float:
    """Return ``portfolio_threshold_usd`` as a finite, nonnegative value.

    Zero is allowed: the official loader passes ``allow_zero=True`` for this
    field. A negative threshold is not.
    """
    value = float(config["portfolio_threshold_usd"])
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(THRESHOLD_ERROR)
    return value
