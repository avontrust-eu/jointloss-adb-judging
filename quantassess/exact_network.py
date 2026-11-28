"""Exact nonnegative shared-count networks for capped compound-Poisson losses.
Classical latent-variable elimination and tensor contraction are equivalent here.
"""

import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson
from .tensor_engine import (
    inputs,
    product_cores,
    contract_targets,
    contract_joint_targets,
)
from .model_config import contract_config


def capped_weights(rate, years, cap):
    w = np.r_[
        poisson.pmf(np.arange(cap), rate * years), poisson.sf(cap - 1, rate * years)
    ]
    return w


def local_conditionals(mats, events, years=3):
    """Exact local distributions indexed by total capped shared-event count."""
    cap = len(mats[0]) - 1
    tables = []
    for i, T in enumerate(mats):
        solo = sum(rate for rate, group in events if group == (i,))
        row = expm(years * solo * (T - np.eye(cap + 1)))[0]
        v = [row]
        for k in range(cap):
            v.append(v[-1] @ T)
        tables.append(np.array(v))
    shared = [(rate, tuple(g)) for rate, g in events if len(g) > 1 and rate > 0]
    return tables, shared, cap


def build_network(mats, events, years=3, order=None):
    """Frontier tensor train: latent axes are the event groups crossing each cut.
    Weights enter exactly once, when a group first appears. No dense joint state.
    Supports any site order and hyperedges; width/rank may grow exponentially.
    """
    n = len(mats)
    order = list(range(n)) if order is None else list(order)
    if sorted(order) != list(range(n)):
        raise ValueError("order must be a permutation")
    tables, shared, cap = local_conditionals(mats, events, years)
    b = cap + 1
    pos = {site: i for i, site in enumerate(order)}
    spans = [
        (min(pos[i] for i in group), max(pos[i] for i in group))
        for rate, group in shared
    ]
    weights = [capped_weights(rate, years, cap) for rate, g in shared]
    cores = []
    front = []
    max_width = 0
    for step, site in enumerate(order):
        right = [g for g, (a, z) in enumerate(spans) if a <= step < z]
        both = sorted(set(front) | set(right))
        max_width = max(max_width, len(both))
        if len(both) > 6:
            raise MemoryError("frontier exceeds bounded prototype width")
        shape = (b ** len(front), b, b ** len(right))
        if 8 * int(np.prod(shape)) > 128 * 1024**2:
            raise MemoryError("single core exceeds 128 MiB allocation guard")
        C = np.zeros(shape)
        assignments = (
            np.indices((b,) * len(both)).reshape(len(both), -1).T
            if both
            else np.zeros((1, 0), dtype=int)
        )
        col = {g: j for j, g in enumerate(both)}
        left = np.zeros(len(assignments), dtype=int)
        rr = left.copy()
        for g in front:
            left = left * b + assignments[:, col[g]]
        for g in right:
            rr = rr * b + assignments[:, col[g]]
        k = np.zeros(len(assignments), dtype=int)
        w = np.ones(len(assignments))
        for g in both:
            if site in shared[g][1]:
                k += assignments[:, col[g]]
        k = np.minimum(k, cap)
        for g in right:
            if g not in front:
                w *= weights[g][assignments[:, col[g]]]
        C[left, :, rr] = w[:, None] * tables[site][k]
        cores.append(C)
        front = right
    return cores, {
        "core_values": sum(c.size for c in cores),
        "core_bytes": sum(c.nbytes for c in cores),
        "max_frontier_groups": max_width,
        "bond_ranks": [c.shape[2] for c in cores[:-1]],
        "order": order,
    }


def solve_network(n=2, scenario="adb-base", topology="global", order=None):
    e, ev, r, rv = inputs(n, scenario, topology)
    if (
        order is not None
        and topology == "adjacent"
        and assess_order(n, order)["paired_core_bytes"] > 128 * 1024**2
    ):
        raise MemoryError("paired core budget exceeds 128 MiB; change site order")
    E, ei = build_network(e, ev, order=order)
    R, ri = build_network(r, rv, order=order)
    v, di = contract_targets(E, R, scenario)
    return v, {
        "eq": ei,
        "rain": ri,
        "histogram_mass": di["histogram_mass"],
        "histogram_negative_mass": di["histogram_negative_mass"],
        "core_bytes": ei["core_bytes"] + ri["core_bytes"],
        "histogram": di["histogram"],
    }


def classical_dp(n=2, scenario="adb-base", topology="global", years=3):
    """Independent non-TT count-state DP. No core objects or SVD.
    Uses the same exact saturated latent counts. Supports global and adjacent.
    Builds local payout probabilities on the fly and shifts loss messages.
    """
    e, ev, r, rv = inputs(n, scenario, topology)
    return classical_dp_from_inputs(e, ev, r, rv, scenario, topology, years)


def classical_dp_from_inputs(
    e, ev, r, rv, scenario="adb-base", topology="global", years=3
):
    """Same DP on prepared inputs, exposing setup/inference timing."""
    n = len(e)
    if not np.isfinite(years) or years < 0:
        raise ValueError("Invalid horizon")
    et, es, ec = local_conditionals(e, ev, years)
    rt, rs, rc = local_conditionals(r, rv, years)
    for shared in (es, rs):
        if shared and any(
            not np.isclose(rate, shared[0][0], rtol=0, atol=1e-15)
            for rate, group in shared
        ):
            raise ValueError(
                "classical_dp requires uniform shared rates; use build_network"
            )
    if n == 1:
        values, details = contract_joint_targets(
            [np.outer(et[0][0], rt[0][0]).reshape(1, 10, 1)], scenario
        )
        return values, details | {"core_bytes": 0}
    if topology not in ("global", "adjacent"):
        raise ValueError("unsupported topology")
    config = contract_config(scenario)
    eqtick, raintick = config.eq_tick, config.rain_tick
    ticks = np.array([eqtick * a + raintick * b for a in range(5) for b in range(2)])
    # Every boundary variable pairs capped EQ and rain counts (10 states).
    ew = capped_weights(es[0][0], years, 4) if es else np.array([1.0, 0, 0, 0, 0])
    rw = capped_weights(rs[0][0], years, 1) if rs else np.array([1.0, 0])
    w = np.outer(ew, rw).ravel()
    states = np.array([(a, b) for a in range(5) for b in range(2)])
    dp = np.ones((1, 1))
    att = np.ones(1)
    ex = np.ones(1)
    for i in range(n):
        nl = 1 if i == 0 else 10
        nr = 1 if i == n - 1 else 10
        q = np.zeros((nl, 10, nr))
        if topology == "global":
            local = (
                et[i][states[:, 0], :, None] * rt[i][states[:, 1], None, :]
            ).reshape(10, 10)
            if i == 0:
                q[0, :, :] = (local * w[:, None]).T
            elif i == n - 1:
                q[:, :, 0] = local
            else:
                q[np.arange(10), :, np.arange(10)] = local
        else:
            left = states[:nl] if i else np.zeros((1, 2), dtype=int)
            right = states[:nr] if i < n - 1 else np.zeros((1, 2), dtype=int)
            counts = np.minimum(left[:, None, :] + right[None, :, :], [4, 1])
            q = (
                (et[i][counts[:, :, 0], :, None] * rt[i][counts[:, :, 1], None, :])
                .reshape(nl, nr, 10)
                .transpose(0, 2, 1)
            )
            if i < n - 1:
                q = q * w[None, None, :]
        nxt = np.zeros((len(dp) + config.principal_ticks, nr))
        for j, tick in enumerate(ticks):
            nxt[tick : tick + len(dp)] += dp @ q[:, j, :]
        dp = nxt
        att = att @ q[:, ticks > 0, :].sum(axis=1)
        ex = ex @ q[:, 9, :]
    hist = dp[:, 0]
    money = np.arange(len(hist)) * config.money_per_tick
    threshold = config.threshold_per_country * n
    vals = np.array(
        [
            hist @ money,
            att[0],
            hist[money > threshold].sum(),
            hist @ np.maximum(money - threshold, 0),
            ex[0],
        ]
    )
    return vals, {
        "histogram": hist.tolist(),
        "histogram_mass": float(hist.sum()),
        "histogram_negative_mass": float(-hist[hist < 0].sum()),
        "core_bytes": 0,
    }


def estimate_order_bytes(events, order, cap):
    """Upper bound on dense core bytes from the frontier width, before allocation."""
    pos = {site: i for i, site in enumerate(order)}
    spans = [
        (min(pos[i] for i in g), max(pos[i] for i in g))
        for rate, g in events
        if len(g) > 1 and rate > 0
    ]
    ranks = [
        (cap + 1) ** sum(a <= cut < z for a, z in spans)
        for cut in range(len(order) - 1)
    ]
    bonds = [1] + ranks + [1]
    return {
        "core_bytes": 8
        * sum(bonds[i] * (cap + 1) * bonds[i + 1] for i in range(len(order))),
        "ranks": ranks,
    }


def choose_order(n, events):
    """Topology-only heuristic; no reference values or timed solver results used."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    graph = np.zeros((n, n), dtype=int)
    for rate, g in events:
        if rate > 0 and len(g) > 1:
            for i in g:
                for j in g:
                    if i != j:
                        graph[i, j] = 1
    rcm = reverse_cuthill_mckee(csr_matrix(graph), symmetric_mode=True).tolist()
    orders = [list(range(n)), list(reversed(range(n))), rcm, list(reversed(rcm))]
    return min(orders, key=lambda o: estimate_order_bytes(events, o, 4)["core_bytes"])


def assess_order(n, order):
    e, ev, r, rv = inputs(n, topology="adjacent")
    ee = estimate_order_bytes(ev, order, 4)
    rr = estimate_order_bytes(rv, order, 1)
    bonds = [1] + [a * b for a, b in zip(ee["ranks"], rr["ranks"])] + [1]
    paired = 8 * sum(bonds[i] * 10 * bonds[i + 1] for i in range(n))
    return {
        "order": order,
        "peril_core_bytes": ee["core_bytes"] + rr["core_bytes"],
        "paired_core_bytes": paired,
        "eq_ranks": ee["ranks"],
        "rain_ranks": rr["ranks"],
    }
