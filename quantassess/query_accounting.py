"""Explicit counts for distinct amplitude-estimation resource primitives."""
from numbers import Integral

NOISE_POWERS = (0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60)
NOISE_SHOTS = 376


def schedule_queries(powers, shots, primitive="A"):
    powers = tuple(powers)
    if not powers or any(isinstance(k, bool) or not isinstance(k, Integral) or k < 0
                         for k in powers):
        raise ValueError("Powers must be nonnegative integers")
    if isinstance(shots, Integral) and not isinstance(shots, bool):
        shots = (shots,) * len(powers)
    else:
        try:
            shots = tuple(shots)
        except TypeError as error:
            raise ValueError("Shots must be an integer or per-power sequence") from error
    if len(shots) != len(powers) or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in shots
    ):
        raise ValueError("Positive integer shots required at every power")
    if primitive not in ("A", "objective_oracle"):
        raise ValueError("Unknown query primitive")
    multiplier = 2 if primitive == "A" else 3
    return sum(n * (multiplier * k + 1) for n, k in zip(shots, powers))


def fixed_noise_queries():
    return schedule_queries(NOISE_POWERS, NOISE_SHOTS, "objective_oracle")
