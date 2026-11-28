"""Intervals for unweighted independent binomial counts."""

from scipy.stats import beta


def clopper_pearson(successes, trials, confidence=0.95):
    if (
        not isinstance(successes, int)
        or not isinstance(trials, int)
        or trials <= 0
        or not 0 <= successes <= trials
        or not 0 < confidence < 1
    ):
        raise ValueError("Invalid binomial inputs")
    alpha = 1 - confidence
    return (
        (
            0.0
            if successes == 0
            else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
        ),
        (
            1.0
            if successes == trials
            else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
        ),
    )
