"""Phase 2 exact marked-Poisson extension with joint EQ/rain frontier states.
Each event's peril mark is shared by all countries in its group. EQ severities
are independent across countries conditional on marks, as in the brief model.
"""

from dataclasses import dataclass
import argparse
import itertools
from math import prod
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from .tensor_engine import inputs, contract_joint_targets


@dataclass(frozen=True)
class SharedEventGroup:
    rate: float
    countries: tuple
    perils: tuple
    p_eq: float = 1.0
    p_rain: float = 1.0
    p_both: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("Rate must be finite and nonnegative")
        if not self.countries or len(set(self.countries)) != len(self.countries):
            raise ValueError("Countries must be nonempty and unique")
        if any(not isinstance(i, int) or i < 0 for i in self.countries):
            raise ValueError("Country indices must be nonnegative integers")
        if (
            not self.perils
            or len(set(self.perils)) != len(self.perils)
            or not set(self.perils) <= {"eq", "rain"}
        ):
            raise ValueError("Perils must contain eq, rain or both")
        self.marks()

    def marks(self):
        p = self.p_eq if "eq" in self.perils else 0.0
        q = self.p_rain if "rain" in self.perils else 0.0
        b = p * q if self.p_both is None else self.p_both
        if not all(np.isfinite(x) for x in (p, q, b)) or not (
            0 <= p <= 1 and 0 <= q <= 1
        ):
            raise ValueError("Invalid mark probabilities")
        if not max(0.0, p + q - 1) <= b <= min(p, q):
            raise ValueError("Both probability violates marginal bounds")
        return [(0, 0, 1 - p - q + b), (1, 0, p - b), (0, 1, q - b), (1, 1, b)]

    def states(self):
        return list(
            itertools.product(
                range(5 if "eq" in self.perils else 1),
                range(2 if "rain" in self.perils else 1),
            )
        )

    def law(self, years):
        states = self.states()
        index = {state: i for i, state in enumerate(states)}
        generator = np.zeros((len(states), len(states)))
        for i, (a, r) in enumerate(states):
            for e, v, prob in self.marks():
                if prob == 0:
                    continue
                j = index[min(a + e, 4), min(r + v, 1)]
                generator[i, j] += self.rate * prob
            generator[i, i] -= self.rate
        return expm(years * generator)[0]


def validate(eq, rain, groups, years, order):
    n = len(eq)
    if n < 1 or len(rain) != n or not np.isfinite(years) or years < 0:
        raise ValueError("Invalid model dimensions or horizon")
    if sorted(order) != list(range(n)):
        raise ValueError("Order must be a country permutation")
    for matrix, size in [(x, 5) for x in eq] + [(x, 2) for x in rain]:
        if (
            matrix.shape != (size, size)
            or not np.all(np.isfinite(matrix))
            or np.min(matrix) < 0
            or not np.allclose(matrix.sum(axis=1), 1)
        ):
            raise ValueError("Invalid local transition matrix")
    for matrix, cap in [(x, 4) for x in eq] + [(x, 1) for x in rain]:
        saturated = np.zeros_like(matrix)
        saturated[:, -1] = 1
        if not np.allclose(
            np.linalg.matrix_power(matrix, cap), saturated, atol=1e-13, rtol=0
        ):
            raise ValueError("Count-cap reduction requires saturation after cap events")
    for group in groups:
        if max(group.countries) >= n:
            raise ValueError("Group country index exceeds portfolio")


def local_event(eq, rain, mark):
    e, r = mark
    return np.kron(eq if e else np.eye(5), rain if r else np.eye(2))


def build_joint_network(eq, rain, groups, years=3, order=None):
    """Exact frontier construction. One mixed-radix index per crossing group."""
    n = len(eq)
    order = list(range(n)) if order is None else list(order)
    validate(eq, rain, groups, years, order)
    shared = [g for g in groups if g.rate > 0 and len(g.countries) > 1]
    pos = {site: i for i, site in enumerate(order)}
    spans = [
        (min(pos[i] for i in g.countries), max(pos[i] for i in g.countries))
        for g in shared
    ]
    states = [g.states() for g in shared]
    weights = [g.law(years) for g in shared]
    bases = []
    for site in range(n):
        generator = np.zeros((10, 10))
        for group in groups:
            if group.countries == (site,):
                for e, r, prob in group.marks():
                    generator += (
                        group.rate
                        * prob
                        * (local_event(eq[site], rain[site], (e, r)) - np.eye(10))
                    )
        bases.append(expm(years * generator)[0])
    cores = []
    front = []
    for step, site in enumerate(order):
        right = [j for j, (a, b) in enumerate(spans) if a <= step < b]
        active = sorted(set(front) | set(right))
        left_size = prod(len(states[j]) for j in front)
        right_size = prod(len(states[j]) for j in right)
        assignments_count = prod(len(states[j]) for j in active)
        if (
            left_size * 10 * right_size * 8 > 128 * 1024**2
            or assignments_count > 1000000
        ):
            raise MemoryError("Joint frontier exceeds prototype allocation guard")
        core = np.zeros((left_size, 10, right_size))
        table = {}
        for assignment in itertools.product(*(range(len(states[j])) for j in active)):
            chosen = dict(zip(active, assignment))
            left = 0
            for j in front:
                left = left * len(states[j]) + chosen[j]
            rr = 0
            for j in right:
                rr = rr * len(states[j]) + chosen[j]
            count_eq = count_rain = 0
            weight = 1.0
            for j in active:
                if site in shared[j].countries:
                    a, b = states[j][chosen[j]]
                    count_eq += a
                    count_rain += b
                if j not in front:
                    weight *= weights[j][chosen[j]]
            key = (min(count_eq, 4), min(count_rain, 1))
            if key not in table:
                transition = np.kron(
                    np.linalg.matrix_power(eq[site], key[0]),
                    np.linalg.matrix_power(rain[site], key[1]),
                )
                table[key] = bases[site] @ transition
            core[left, :, rr] += weight * table[key]
        cores.append(core)
        front = right
    return cores, {
        "order": order,
        "bond_ranks": [c.shape[2] for c in cores[:-1]],
        "group_state_sizes": [len(s) for s in states],
        "core_bytes": sum(c.nbytes for c in cores),
    }


def dense_reference(eq, rain, groups, years=3):
    """Independent global CTMC reference, restricted to at most two countries."""
    n = len(eq)
    validate(eq, rain, groups, years, list(range(n)))
    if n > 2:
        raise ValueError("Dense reference is limited to two countries")
    size = 10**n
    generator = np.zeros((size, size))
    for group in groups:
        for e, r, prob in group.marks():
            operator = np.ones((1, 1))
            for i in range(n):
                local = (
                    local_event(eq[i], rain[i], (e, r))
                    if i in group.countries
                    else np.eye(10)
                )
                operator = np.kron(operator, local)
            generator += group.rate * prob * (operator - np.eye(size))
    return expm(years * generator)[0]


def brief_extension(n=2, scenario="adb-base", rate=0.002, p=0.6, q=0.4, both=None):
    if n < 2:
        raise ValueError("Brief extension requires at least two countries")
    eq, ev, rain, rv = inputs(n, scenario, "global")
    joint = SharedEventGroup(rate, tuple(range(n)), ("eq", "rain"), p, q, both)
    groups = []
    for events, peril, deduction in [(ev, "eq", rate * p), (rv, "rain", rate * q)]:
        for value, countries in events:
            residual = value - deduction if len(countries) == 1 else value
            if residual < 0:
                raise ValueError(
                    "Cross-peril rate exceeds private rate; cannot preserve marginals"
                )
            groups.append(SharedEventGroup(residual, tuple(countries), (peril,)))
    groups.append(joint)
    return eq, rain, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", type=int, default=2)
    parser.add_argument("--scenario", default="adb-base")
    parser.add_argument("--shared-rate", type=float, default=0.002)
    parser.add_argument("--p", type=float, default=0.6)
    parser.add_argument("--q", type=float, default=0.4)
    parser.add_argument("--both-prob", type=float)
    parser.add_argument(
        "--out", type=Path, default=Path("review-output/cross-peril.json")
    )
    args = parser.parse_args()
    if args.scenario not in [
        "adb-base",
        "adb-independent",
        "adb-common-shock",
        "adb-rain-stress",
        "adb-rain-cover",
    ]:
        parser.error("Unknown scenario")
    eq, rain, groups = brief_extension(
        args.countries, args.scenario, args.shared_rate, args.p, args.q, args.both_prob
    )
    cores, info = build_joint_network(eq, rain, groups)
    values, diagnostics = contract_joint_targets(cores, args.scenario)
    report = {
        "scope": "Phase 2 synthetic cross-peril extension; exact classical calculation",
        "seed": None,
        "seed_note": "Deterministic calculation; no random sampling",
        "parameters": vars(args) | {"out": str(args.out)},
        "targets": values.tolist(),
        "network": info,
        "diagnostics": diagnostics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
