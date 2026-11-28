"""Bounded exact-solver frontier: representation failure is not hardness proof."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import json, time, sys, subprocess, argparse, math
from . import platform_resources as resource
from pathlib import Path
import numpy as np
from .tensor_engine import inputs, contract_targets
from .exact_network import (
    build_network,
    local_conditionals,
    capped_weights,
    choose_order,
)

ROOT = Path(__file__).resolve().parents[1]


def groups_for(n, kind, overlap=1):
    if kind == "global":
        return [tuple(range(n))]
    if kind == "band":
        return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + overlap + 1))]
    if kind == "random-cycles":
        rng = np.random.default_rng(1729 + n + overlap)
        edges = set()
        for _ in range(overlap):
            for attempt in range(10000):
                perm = rng.permutation(n)
                candidate = {
                    tuple(sorted((int(perm[i]), int(perm[(i + 1) % n]))))
                    for i in range(n)
                }
                if not edges.intersection(candidate):
                    edges |= candidate
                    break
            else:
                raise ValueError("could not generate edge-disjoint cycles")
        return sorted(edges)
    if kind == "star":
        return [(0, j) for j in range(1, n)]
    if kind == "grid":
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError("square grid required")
        return [
            (i, j)
            for i in range(n)
            for j in (i + 1, i + side)
            if j < n and (j != i + 1 or i // side == j // side)
        ]
    raise ValueError(kind)


def model(n, kind="band", overlap=1):
    E, oldE, R, oldR = inputs(n, "adb-independent")
    groups = groups_for(n, kind, overlap)
    degree = [sum(i in g for g in groups) for i in range(n)]
    maxd = max(degree, default=0)
    totals = [next(rate for rate, g in oldE if g == (i,)) for i in range(n)]
    rain = [next(rate for rate, g in oldR if g == (i,)) for i in range(n)]
    er = 0.15 * min(totals) / maxd if maxd else 0
    rr = 0.5 * min(rain) / maxd if maxd else 0
    ev = [(totals[i] - degree[i] * er, (i,)) for i in range(n)] + [
        (er, g) for g in groups
    ]
    rv = [(rain[i] - degree[i] * rr, (i,)) for i in range(n)] + [
        (rr, g) for g in groups
    ]
    return E, ev, R, rv


def steps(n, groups, order):
    pos = {s: i for i, s in enumerate(order)}
    spans = [(min(pos[i] for i in g), max(pos[i] for i in g)) for g in groups]
    left = []
    out = []
    for j, site in enumerate(order):
        right = [g for g, (a, z) in enumerate(spans) if a <= j < z]
        union = sorted(set(left) | set(right))
        out.append((site, left, right, union))
        left = right
    return out


def profile(n, kind, overlap=1):
    E, ev, R, rv = model(n, kind, overlap)
    groups = groups_for(n, kind, overlap)
    order = choose_order(n, ev)
    st = steps(n, groups, order)
    degrees = [sum(i in g for g in groups) for i in range(n)]
    width = max(len(r) for _, l, r, u in st)
    union = max(len(u) for _, l, r, u in st)
    dense = [80 * 10 ** (len(l) + len(r)) for _, l, r, u in st]
    eq = [40 * 5 ** (len(l) + len(r)) for _, l, r, u in st]
    rain = [16 * 2 ** (len(l) + len(r)) for _, l, r, u in st]
    return {
        "countries": n,
        "topology": kind,
        "overlap": overlap,
        "groups": len(groups),
        "max_incident_groups": max(degrees),
        "order": order,
        "frontier_width": width,
        "union_width": union,
        "dense_paired_max_core_bytes": max(dense),
        "dense_paired_total_bytes": sum(dense),
        "separate_peril_total_core_bytes": sum(eq) + sum(rain),
        "histogram_one_message_bytes_upper": 8 * (32 * n + 1) * 10**width,
        "sparse_eq_assignments": sum(5 ** len(u) for _, l, r, u in st),
        "sparse_eq_peak_message_bytes": 8 * 5**width,
        "dense_preflight_pass": bool(
            max(dense) <= 128 * 1024**2 and sum(dense) <= 256 * 1024**2 and union <= 6
        ),
        "vertex_state_axes": vertex_axes(n, groups, order),
        "vertex_preflight_pass": 5 ** vertex_axes(n, groups, order) <= 2000000,
        "sparse_preflight_pass": bool(
            sum(5 ** len(u) for _, l, r, u in st) <= 20000000
            and 8 * 5**width <= 64 * 1024**2
        ),
    }


def vertex_axes(n, groups, order):
    if any(len(g) != 2 for g in groups):
        return n
    pos = {v: i for i, v in enumerate(order)}
    active = set()
    peak = 0
    for i in order:
        active.add(i)
        for g in groups:
            if i in g:
                j = g[1] if g[0] == i else g[0]
                if pos[j] > pos[i]:
                    active.add(j)
        peak = max(peak, len(active))
        active.remove(i)
    return peak


def vertex_peril_exhaustion(mats, events, order):
    tables, shared, cap = local_conditionals(mats, events)
    b = cap + 1
    groups = [g for rate, g in shared]
    if any(len(g) != 2 for g in groups):
        raise ValueError("pair shocks required")
    if b ** vertex_axes(len(mats), groups, order) > 2000000:
        raise MemoryError("two-million-state work-array guard")
    pos = {v: i for i, v in enumerate(order)}
    active = []
    msg = np.ones(())
    for site in order:
        outgoing = [
            (rate, g[1] if g[0] == site else g[0])
            for rate, g in shared
            if site in g and pos[g[1] if g[0] == site else g[0]] > pos[site]
        ]
        for v in [site] + [j for rate, j in outgoing]:
            if v not in active:
                msg = np.stack(
                    [msg] + [np.zeros_like(msg) for _ in range(cap)], axis=-1
                )
                active.append(v)
        axis = active.index(site)
        for rate, j in outgoing:
            other = active.index(j)
            shape = msg.shape
            flat = msg.ravel()
            idx = np.arange(flat.size, dtype=np.int64)
            a = b ** (len(active) - axis - 1)
            c = b ** (len(active) - other - 1)
            ia = idx // a % b
            ic = idx // c % b
            out = np.zeros_like(flat)
            for k, w in enumerate(capped_weights(rate, 3, cap)):
                dest = (
                    idx
                    + (np.minimum(ia + k, cap) - ia) * a
                    + (np.minimum(ic + k, cap) - ic) * c
                )
                out += np.bincount(dest, weights=flat * w, minlength=flat.size)
            msg = out.reshape(shape)
        factor_shape = [1] * len(active)
        factor_shape[axis] = b
        msg = (msg * tables[site][:, cap].reshape(factor_shape)).sum(axis=axis)
        active.pop(axis)
    return float(msg)


def sparse_peril_exhaustion(mats, events, order, chunk=8192):
    tables, shared, cap = local_conditionals(mats, events)
    b = cap + 1
    groups = [g for rate, g in shared]
    weights = [capped_weights(rate, 3, cap) for rate, g in shared]
    st = steps(len(mats), groups, order)
    if sum(b ** len(u) for _, l, r, u in st) > 20000000:
        raise MemoryError("20-million-assignment work guard")
    if 8 * b ** max(len(r) for _, l, r, u in st) > 64 * 1024**2:
        raise MemoryError("64 MiB message guard")
    msg = np.ones(1)
    norm = np.ones(1)
    for site, left, right, union in st:
        count = b ** len(union)
        out = np.zeros(b ** len(right))
        mass = np.zeros_like(out)
        col = {g: j for j, g in enumerate(union)}
        for start in range(0, count, chunk):
            index = np.arange(start, min(start + chunk, count), dtype=np.int64)
            digits = [index // (b**j) % b for j in range(len(union))]
            li = np.zeros(len(index), np.int64)
            ri = li.copy()
            loss = li.copy()
            w = np.ones(len(index))
            for g in left:
                li = li * b + digits[col[g]]
            for g in right:
                ri = ri * b + digits[col[g]]
            for g in union:
                if site in groups[g]:
                    loss += digits[col[g]]
            for g in right:
                if g not in left:
                    w *= weights[g][digits[col[g]]]
            out += np.bincount(
                ri,
                weights=msg[li] * w * tables[site][np.minimum(loss, cap), cap],
                minlength=len(out),
            )
            mass += np.bincount(ri, weights=norm[li] * w, minlength=len(out))
        msg, norm = out, mass
    return float(msg[0]), abs(float(norm[0]) - 1)


def solve(n, kind, overlap, method):
    start = time.perf_counter()
    p = profile(n, kind, overlap)
    E, ev, R, rv = model(n, kind, overlap)
    if method == "dense-five":
        if not p["dense_preflight_pass"]:
            return {
                "status": "preflight_guard",
                "reason": "dense-core/total-storage/union guard",
                "seconds": time.perf_counter() - start,
            }
        e, _ = build_network(E, ev, order=p["order"])
        r, _ = build_network(R, rv, order=p["order"])
        v, d = contract_targets(e, r)
        value = float(v[-1])
        mass = abs(d["histogram_mass"] - 1)
    elif method == "vertex-exhaustion":
        if kind == "global":
            return {
                "status": "not_applicable",
                "reason": "pair-shock method; use latent global conditioning",
            }
        if not p["vertex_preflight_pass"]:
            return {
                "status": "preflight_guard",
                "reason": "two-million-state work-array guard",
                "seconds": time.perf_counter() - start,
            }
        value = vertex_peril_exhaustion(E, ev, p["order"]) * vertex_peril_exhaustion(
            R, rv, p["order"]
        )
        mass = None
    else:
        if not p["sparse_preflight_pass"]:
            return {
                "status": "preflight_guard",
                "reason": "sparse assignment/message guard",
                "seconds": time.perf_counter() - start,
            }
        e, em = sparse_peril_exhaustion(E, ev, p["order"])
        r, rm = sparse_peril_exhaustion(R, rv, p["order"])
        value = e * r
        mass = max(em, rm)
    return {
        "status": "completed",
        "seconds": time.perf_counter() - start,
        "all_exhaustion": value,
        "mass_error": mass,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }


def run():
    configs = (
        [(n, "band", k) for n in [8, 12, 16, 32, 64] for k in [1, 2, 3, 4, 6, 8]]
        + [(n, "random-cycles", k) for n in [16, 32, 64] for k in [2, 3]]
        + [(n, "global", 1) for n in [8, 16, 64]]
        + [(n, "star", 1) for n in [8, 16]]
        + [(n, "grid", 1) for n in [4, 9, 16, 25, 64]]
    )
    out = {
        "date": "2026-11-06",
        "limits": {
            "timeout_seconds": 8,
            "dense_max_core_MiB": 128,
            "dense_total_MiB": 256,
            "max_union_groups_dense": 6,
            "sparse_max_assignments": 20000000,
            "sparse_max_message_MiB": 64,
            "vertex_max_states": 2000000,
        },
        "claim": "Failure of these implementations/order heuristics, not a lower bound on all exact classical algorithms. Sparse and vertex comparators compute joint exhaustion only. The vertex method was added after the initial frontier pilot revealed representation-specific failures.",
        "cases": [],
    }
    for n, kind, k in configs:
        p = profile(n, kind, k)
        p["methods"] = {}
        for method in ["dense-five", "sparse-exhaustion", "vertex-exhaustion"]:
            reps = []
            for rep in range(3):
                try:
                    child = subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--worker",
                            "--countries",
                            str(n),
                            "--topology",
                            kind,
                            "--overlap",
                            str(k),
                            "--method",
                            method,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=8,
                    )
                    if child.returncode:
                        reps.append(
                            {"status": "error", "message": child.stderr[-1000:]}
                        )
                    else:
                        reps.append(json.loads(child.stdout))
                except subprocess.TimeoutExpired:
                    reps.append({"status": "timeout", "seconds_limit": 8})
                if reps[-1]["status"] != "completed":
                    break
            p["methods"][method] = reps
        out["cases"].append(p)
        (ROOT / "dist" / "frontier-v7.json").write_text(json.dumps(out, indent=2))
        print(
            n,
            kind,
            k,
            p["frontier_width"],
            {m: r[0]["status"] for m, r in p["methods"].items()},
            flush=True,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--countries", type=int)
    p.add_argument("--topology")
    p.add_argument("--overlap", type=int, default=1)
    p.add_argument("--method")
    a = p.parse_args()
    if a.worker:
        print(json.dumps(solve(a.countries, a.topology, a.overlap, a.method)))
    else:
        run()
