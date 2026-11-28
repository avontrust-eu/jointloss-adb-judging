"""Hybrid classical / MPS-QMC-IS router for joint catastrophe-loss targets.

CLASSICAL MPS NOTE
------------------
The matrix-product-state (MPS) contraction in this module is entirely classical:
it is dense tensor-train arithmetic on CPU, built from the existing
``tensor_engine.inputs`` / ``exact_network.build_network`` /
``tensor_engine.product_cores`` machinery.  No quantum hardware, no quantum
simulator and no quantum circuit is used or required.  "QMC" below refers only
to the scrambled-Sobol quadrature points that drive the importance sampler.

Budget convention
-----------------
``--budget B`` is the per-scenario-target estimate budget.  Every method
materialises exactly ``5 * B`` annual paths per scenario, so the comparison is
at matched TOTAL sample budget:

* tuned IS, cross-entropy IS and subset simulation spend ``B`` paths on each of
  the five targets (5B total);
* the hybrid router redistributes the same ``5 * B`` across the five targets
  (bulk targets by scrambled Sobol, rare joint-tail targets by MPS-QMC-IS);
* Monte Carlo and scrambled Sobol amortise one shared draw across all five
  targets, so at matched total they are run with the full ``5 * B`` paths.

A secondary table re-runs the two amortising methods with only ``B`` physical
paths, so that every method-target cell is backed by ``B`` paths.  Both views
are reported; the per-scenario materialised path counts are always recorded.

Budget accounting and pilot policy
----------------------------------
Every pilot / adaptive-training draw is charged to the method's own budget:
``pilot_paths_used + main_paths_used == total_paths == 5*budget`` for every
method, and no method exceeds the budget (see ``budget_accounting`` in the
output).  The router's Neyman pilot is 1024 paths per rare target; the
cross-entropy method's training batches are charged the same way; subset
simulation has no separate pilot because its level-0 seeds are part of the
estimator itself.

Zero-rare-event pilot policy: a rare target whose pilot observes no event
(payoff > 0) is flagged ``pilot_zero_events: true`` and receives a floor of
10% of the rare pool instead of its Neyman share.  A general minimum floor of
1% of the rare pool also applies to every rare target, because a raw Neyman
share can round to zero paths when one target's payoff scale dwarfs the
others.  Exact DP / enumeration is available and cheap, but it is the scoring
oracle for every method, so it is deliberately NOT used as the fallback
(routing a target to it would leak the answer); the floor branch is used and
counted.

Run:
    python -m quantassess.hybrid_router --budget 139264 --repeats 16 \
        --out review-output/hybrid-router
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc

from .benchmark import NAMES, SCENARIOS, evaluate_paths, model
from .exact_network import build_network
from .model_config import contract_config
from .tensor_engine import contract_joint_targets, dense as tt_dense, inputs, product_cores
from .tuned_baselines import path_law, proposal, tune

ROOT = Path(__file__).resolve().parents[1]

BULK_TARGETS = (0, 1)
RARE_TARGETS = (2, 3, 4)
N_TARGETS = 5
METHODS = (
    "Monte Carlo",
    "Scrambled Sobol",
    "Tuned importance sampling",
    "Adaptive cross-entropy IS",
    "Subset simulation",
    "Hybrid router",
)
# These two read all five targets off one shared set of paths, so at matched
# TOTAL materialised paths they are run with the full 5*budget paths.
AMORTISED = ("Monte Carlo", "Scrambled Sobol")


# --------------------------------------------------------------------------
# MPS helpers (classical dense tensor-train arithmetic)
# --------------------------------------------------------------------------

def _annual_index(v):
    """Reorder a 2-site (10, 10) MPS tensor into benchmark annual-state order.

    ``product_cores`` yields sites ordered (country EQ, country rain) with local
    index ``2*a + r``; ``benchmark.model`` orders the flattened annual law as
    ``(eq1, eq2, rain1, rain2)``.
    """
    return tt_dense(v).reshape(5, 2, 5, 2).transpose(0, 2, 1, 3).ravel()


def annual_mps(scenario):
    """Annual law as a matrix-product state plus contraction diagnostics."""
    eq_mats, eq_events, rain_mats, rain_events = inputs(2, scenario, "global")
    E, eq_info = build_network(eq_mats, eq_events, years=1)
    R, rain_info = build_network(rain_mats, rain_events, years=1)
    cores = product_cores(E, R)
    vec = _annual_index(cores)
    return cores, vec, {
        "bond_ranks": [int(c.shape[2]) for c in cores[:-1]],
        "core_values": int(sum(c.size for c in cores)),
        "core_bytes": int(sum(c.nbytes for c in cores)),
        "eq_network": eq_info,
        "rain_network": rain_info,
    }


def local_loss_vector(scenario):
    """Per-site annual loss for local state ``j = 2*a + r`` (10 states)."""
    cfg = contract_config(scenario)
    return np.array(
        [(cfg.eq_tick * a + cfg.rain_tick * r) * cfg.money_per_tick
         for a in range(5) for r in range(2)]
    )


def tilted_annual(cores, local_loss, theta):
    """Exponentially tilted annual law evaluated by MPS contraction.

    The annual loss is a sum of per-country local losses, so
    ``exp(theta * annual_loss)`` factorises over the two country sites and the
    tilted MPS is obtained by an exact diagonal rescaling of each core.  The
    local score is normalised by the maximum annual loss so that ``theta`` uses
    the same scale as ``tuned_baselines.proposal``.  The normaliser is the MPS
    contraction against an all-ones tensor.
    """
    scale = 2.0 * float(local_loss.max())
    factor = np.exp(theta * local_loss / scale)
    tilted = [c * factor[None, :, None] for c in cores]
    raw = _annual_index(tilted)
    z = float(raw.sum())
    return raw / z, z


def tilted_proposal(annual, cores, local_loss, theta):
    """The tuned_baselines proposal family, with the tilt supplied by the MPS."""
    pure, z = tilted_annual(cores, local_loss, theta)
    q = 0.05 * annual + 0.95 * pure
    return q, z


def payoff_tensor(F):
    """Dense 3-year path payoff tensor ``P[i, j, k, t]``."""
    idx = np.arange(100)
    I, J, K = np.meshgrid(idx, idx, idx, indexing="ij")
    ids = np.stack((I.ravel(), J.ravel(), K.ravel()), axis=1)
    return evaluate_paths(ids, F).reshape(100, 100, 100, N_TARGETS)


def mps_contract_paths(annual_vector, P):
    """Contract the 3-year path MPS (rank-1 bonds between years) with payoffs."""
    T = np.tensordot(annual_vector, P, axes=(0, 0))   # (100, 100, 5)
    T = np.tensordot(annual_vector, T, axes=(0, 0))   # (100, 5)
    return np.tensordot(annual_vector, T, axes=(0, 0))  # (5,)


def term_mps_targets(scenario):
    """Exact 3-year targets by classical MPS contraction of the 3-year network."""
    eq_mats, eq_events, rain_mats, rain_events = inputs(2, scenario, "global")
    E, _ = build_network(eq_mats, eq_events, years=3)
    R, _ = build_network(rain_mats, rain_events, years=3)
    vals, diag = contract_joint_targets(product_cores(E, R), scenario)
    return vals, diag


# --------------------------------------------------------------------------
# Quadrature helpers
# --------------------------------------------------------------------------

def sobol_points(n, seed):
    n = int(n)
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    m = max(1, int(math.ceil(math.log2(n))))
    return qmc.Sobol(3, scramble=True, seed=int(seed) % (2**31)).random_base2(m)[:n]


def _cdf(p):
    c = np.cumsum(np.asarray(p, dtype=float))
    c[-1] = 1.0
    return c


def _path_weights(annual, q, ids):
    ratio = np.divide(annual[ids], q[ids], out=np.zeros(ids.shape, dtype=float),
                      where=q[ids] > 0)
    return ratio.prod(axis=1)


# --------------------------------------------------------------------------
# Estimators.  Each returns a length-5 vector of target estimates.
# --------------------------------------------------------------------------

def est_monte_carlo(annual, F, n, seed):
    rng = np.random.default_rng(int(seed))
    ids = np.searchsorted(_cdf(annual), rng.random((int(n), 3)))
    return evaluate_paths(ids, F).mean(axis=0)


def est_sobol(annual, F, n, seed):
    ids = np.searchsorted(_cdf(annual), sobol_points(n, seed))
    return evaluate_paths(ids, F).mean(axis=0)


def est_tuned_is(annual, F, thetas, n, seed):
    """Per-target tuned tilt (existing tuned_baselines family) with Sobol draws."""
    out = np.zeros(N_TARGETS)
    score = F[:, 0] / F[:, 0].max()
    for j in range(N_TARGETS):
        q = proposal(annual, score, thetas[j])
        ids = np.searchsorted(_cdf(q), sobol_points(n, seed + 101 * j))
        w = _path_weights(annual, q, ids)
        out[j] = float((evaluate_paths(ids, F)[:, j] * w).mean())
    return out


def _solve_theta(annual, score, target):
    """Solve ``E_{q_theta}[score] = target`` for the 1-parameter CE family."""
    def gap(theta):
        return float(np.dot(proposal(annual, score, theta), score)) - target

    if gap(0.0) >= 0.0:
        return 0.0
    hi = 1.0
    while gap(hi) < 0.0 and hi < 256.0:
        hi *= 2.0
    if gap(hi) < 0.0:
        return float(hi)
    return float(brentq(gap, 0.0, hi, xtol=1e-8, rtol=1e-10))


def ce_split(n, n_iter):
    """Split a per-target budget into (training, final) draws for cross-entropy."""
    n = int(n)
    train = max(1, n // (2 * int(n_iter)))
    while train * int(n_iter) >= n:
        train = max(1, train // 2)
    return train, n - train * int(n_iter)


def est_cross_entropy(annual, F, n, seed, n_iter=20):
    """Adaptive fixed-parametric cross-entropy IS (<=20 updates, budget n/target).

    Half of the budget trains the tilt (``n_iter`` equal batches); the remaining
    half is a single final batch drawn from the converged proposal, so the
    estimator itself uses half the budget rather than one training batch.
    All draws (training + final) are charged to the method's budget.
    """
    score = F[:, 0] / F[:, 0].max()
    train, final_n = ce_split(n, n_iter)
    out = np.zeros(N_TARGETS)
    for j in range(N_TARGETS):
        theta = 0.0
        for it in range(n_iter):
            q = proposal(annual, score, theta)
            ids = np.searchsorted(_cdf(q), sobol_points(train, seed + 1009 * it + 7 * j))
            w = _path_weights(annual, q, ids)
            f = evaluate_paths(ids, F)[:, j]
            num = w * f
            total = float(num.sum())
            if total <= 0.0:
                continue
            alpha = num / total
            s_path = score[ids].sum(axis=1)
            theta = _solve_theta(annual, score, float(alpha @ s_path) / 3.0)
        q = proposal(annual, score, theta)
        ids = np.searchsorted(_cdf(q), sobol_points(final_n, seed + 777777 + 7 * j))
        w = _path_weights(annual, q, ids)
        out[j] = float((evaluate_paths(ids, F)[:, j] * w).mean())
    return out


def est_subset(annual, F, n, seed, n_levels=5, pc=0.2):
    """Subset simulation with fixed conditional levels (<=5), budget n per target.

    Levels are conditional quantiles: ``b_l`` is the ``1-pc`` quantile of the
    payoff over the level ``l-1`` sample, and the level-``l`` sample is drawn by
    resampling the level-``l-1`` seeds that exceed ``b_l``.  Writing
    ``A_l = {f > b_l}``, ``P_l = P(A_l)`` (the chain product) and ``m`` for a
    sample mean, the expectation is decomposed over the disjoint bands

        E[f] = E[f 1{f <= b_1}] + sum_{l=1}^{L-2} P_l E[f 1{b_l < f <= b_{l+1}}]
               + P_{L-1} E[f | f > b_{L-1}]

    where the first term uses the level-0 sample and the ``l``-th term uses the
    level-``l`` sample (which is distributed as ``p | A_l``).  Every one of the
    ``n`` paths is used exactly once.
    """
    out = np.zeros(N_TARGETS)
    for j in range(N_TARGETS):
        per = int(n) // n_levels
        counts = [per] * n_levels
        counts[-1] += int(n) - sum(counts)
        ids = np.searchsorted(_cdf(annual), sobol_points(counts[0], seed + 31 * j))
        f = evaluate_paths(ids, F)[:, j]
        b = max(float(np.quantile(f, 1.0 - pc)), 0.0)
        thresh = [b]
        level_ids = [ids]
        level_f = [f]
        cond = [float(np.mean(f > b))]
        for l in range(1, n_levels):
            prev_f = level_f[l - 1]
            b_prev = thresh[l - 1]
            mask = prev_f > b_prev
            if not mask.any():
                mask = prev_f == prev_f.max()
            idx = np.flatnonzero(mask)
            rng = np.random.default_rng(int(seed) + 104729 * l + 31 * j)
            pick = rng.integers(0, idx.size, size=counts[l])
            ids = level_ids[l - 1][idx[pick]]
            f = evaluate_paths(ids, F)[:, j]
            b = max(float(np.quantile(f, 1.0 - pc)), b_prev)
            thresh.append(b)
            level_ids.append(ids)
            level_f.append(f)
            cond.append(mask.sum() / float(prev_f.size))
        p = [0.0] * (n_levels)
        p[0] = 1.0
        for l in range(1, n_levels):
            p[l] = p[l - 1] * cond[l - 1]
        total = float(level_f[0][level_f[0] <= thresh[0]].sum()) / level_f[0].size
        for l in range(1, n_levels - 1):
            band = (level_f[l] > thresh[l - 1]) & (level_f[l] <= thresh[l])
            total += p[l] * float(level_f[l][band].sum()) / level_f[l].size
        total += p[n_levels - 1] * float(level_f[n_levels - 1].mean())
        out[j] = float(total)
    return out


# --------------------------------------------------------------------------
# Hybrid router
# --------------------------------------------------------------------------

def router_allocation(annual, F, thetas, local_loss, cores, total, pilot_paths,
                      rare_fraction, seed, zero_event_floor_fraction=0.10):
    """Pilot Neyman allocation of the router's budget across the five targets.

    ``total`` is the router's full scenario budget (5*budget).  The pilot draws
    are charged against it: only ``total - pilot_paths * len(RARE_TARGETS)``
    remains for the main estimation draw, and that remainder is what the
    allocation sums to.

    Rare targets (2, 3, 4) share the rare pool by Neyman allocation on their
    per-target pilot standard deviation; the bulk targets (0, 1) split the
    remainder equally.

    Zero-rare-event pilot policy: a rare target with no pilot hit (payoff > 0)
    is flagged and is guaranteed a floor of ``zero_event_floor_fraction`` of the
    rare pool (every other rare target gets a 1% floor).  The floors are
    reserved before the Neyman remainder is distributed, so the realised
    fraction is never diluted by normalization.  Exact DP / enumeration is
    deliberately NOT used as the fallback even though it is cheap, because it
    is the scoring oracle for every method (using it inside an estimator would
    leak the answer); the floor branch is used instead.
    """
    pilot_sd = {}
    pilot_hits = {}
    pilot_zero = {}
    # Keep the pilot small relative to the budget; at the production budget this
    # cap is inactive and the requested pilot size is used.
    pilot_eff = max(8, min(int(pilot_paths), int(total) // 100))
    for j in RARE_TARGETS:
        q, _ = tilted_proposal(annual, cores, local_loss, thetas[j])
        ids = np.searchsorted(_cdf(q), sobol_points(pilot_eff, seed + 17 * j))
        w = _path_weights(annual, q, ids)
        f = evaluate_paths(ids, F)[:, j]
        contrib = w * f
        pilot_sd[j] = float(contrib.std(ddof=1)) if contrib.size > 1 else 0.0
        pilot_hits[j] = int(np.sum(f > 0))
        pilot_zero[j] = pilot_hits[j] == 0
    pilot_total = int(pilot_eff) * len(RARE_TARGETS)
    main_total = int(total) - pilot_total
    if main_total <= 0:
        raise ValueError("pilot draws exhaust the router budget")
    rare_pool = int(round(main_total * rare_fraction))
    bulk_pool = int(main_total) - rare_pool
    base_floor_frac = 0.01
    zero_floor_frac = float(zero_event_floor_fraction)
    # Floors are fractions of the rare pool and are guaranteed AFTER
    # normalization.  An earlier version raised the Neyman shares and then
    # divided by their sum, which diluted every floor (a promised 10% could
    # realise 9.09%).  The construction below reserves the floors first and
    # distributes only the remainder, so the realised fraction never falls
    # below the promised one.
    required = {
        j: (zero_floor_frac if pilot_zero[j] else base_floor_frac) for j in RARE_TARGETS
    }
    if sum(required.values()) > 1.0:
        raise ValueError("rare-target floors exceed the rare pool")
    floor_paths = {j: int(np.ceil(rare_pool * required[j])) for j in RARE_TARGETS}
    remainder = rare_pool - sum(floor_paths.values())
    if remainder < 0:
        raise ValueError("rare-target floors exceed the rare pool")
    s = sum(pilot_sd[j] for j in RARE_TARGETS)
    if s > 0.0:
        extra = {j: remainder * pilot_sd[j] / s for j in RARE_TARGETS}
    else:
        extra = {j: remainder / len(RARE_TARGETS) for j in RARE_TARGETS}
    rare = {j: floor_paths[j] + int(np.floor(extra[j])) for j in RARE_TARGETS}
    leftover = rare_pool - sum(rare.values())
    order = sorted(
        RARE_TARGETS, key=lambda j: extra[j] - np.floor(extra[j]), reverse=True
    )
    for k in range(leftover):
        rare[order[k % len(order)]] += 1
    for j in RARE_TARGETS:
        rare[j] = max(rare[j], 1)
    drift = rare_pool - sum(rare.values())
    if drift != 0:
        # Rounding can only leave the sum short by a handful of paths; give the
        # remainder to the largest Neyman share so the pool is conserved.
        rare[max(RARE_TARGETS, key=lambda j: pilot_sd[j])] += drift
    share = {j: rare[j] / float(rare_pool) for j in RARE_TARGETS}
    half = bulk_pool // 2
    bulk = {0: half, 1: bulk_pool - half}
    alloc = {}
    alloc.update({j: int(rare[j]) for j in RARE_TARGETS})
    alloc.update({j: int(bulk[j]) for j in BULK_TARGETS})
    if min(alloc.values()) < 1:
        raise ValueError(f"router produced a zero path allocation: {alloc}")
    if sum(alloc.values()) != main_total:
        raise ValueError("router allocation does not match the net budget")
    return alloc, {
        "pilot_paths_requested": int(pilot_paths),
        "pilot_paths_per_rare_target": int(pilot_eff),
        "pilot_total_paths": pilot_total,
        "main_paths": int(main_total),
        "total_paths": int(total),
        "pilot_hits": {str(j): pilot_hits[j] for j in RARE_TARGETS},
        "pilot_zero_events": {str(j): bool(pilot_zero[j]) for j in RARE_TARGETS},
        "pilot_zero_event_count": int(sum(pilot_zero.values())),
        "base_floor_fraction_of_rare_pool": base_floor_frac,
        "zero_event_floor_fraction_of_rare_pool": zero_floor_frac,
        "pilot_sd": {str(j): pilot_sd[j] for j in RARE_TARGETS},
        "rare_fraction": float(rare_fraction),
        "rare_pool": int(rare_pool),
        "bulk_pool": int(bulk_pool),
        "allocation_paths": {str(j): alloc[j] for j in range(N_TARGETS)},
        "allocation_fraction": {str(j): alloc[j] / float(total) for j in range(N_TARGETS)},
        "allocation_total": int(sum(alloc.values())),
    }


def est_hybrid(annual, F, thetas, alloc, seed, cores=None, local_loss=None):
    """Bulk targets by scrambled Sobol; rare joint-tail targets by MPS-QMC-IS.

    When ``cores`` and ``local_loss`` are supplied the rare-branch proposal is
    built by the MPS tilt (``tilted_proposal``); otherwise the equivalent dense
    ``tuned_baselines.proposal`` is used.
    """
    out = np.zeros(N_TARGETS)
    for j in BULK_TARGETS:
        ids = np.searchsorted(_cdf(annual), sobol_points(alloc[j], seed + 53 * j))
        out[j] = evaluate_paths(ids, F)[:, j].mean()
    score = F[:, 0] / F[:, 0].max()
    for j in RARE_TARGETS:
        if cores is None:
            q = proposal(annual, score, thetas[j])
        else:
            q, _ = tilted_proposal(annual, cores, local_loss, thetas[j])
        ids = np.searchsorted(_cdf(q), sobol_points(alloc[j], seed + 53 * j))
        w = _path_weights(annual, q, ids)
        out[j] = float((evaluate_paths(ids, F)[:, j] * w).mean())
    return out


# --------------------------------------------------------------------------
# Comparison driver
# --------------------------------------------------------------------------

def _rmse(estimates, exact):
    arr = np.asarray(estimates, dtype=float)
    return np.sqrt(np.mean((arr - np.asarray(exact)[None, :]) ** 2, axis=0))


def _bootstrap(estimates, exact_by_scenario, n_boot, seed):
    """Nonparametric bootstrap over replicates for the two headline claims.

    (a) the hybrid router's both-exhaustion relative RMSE, resampling replicates
        within each scenario (stratified) and recomputing the scenario-pooled
        relative RMSE;
    (b) the win margin (hybrid cell wins minus the best rival's cell wins),
        resampling replicates independently per method and scenario and
        recomputing the full 5x5 win matrix.
    """
    rng = np.random.default_rng(int(seed))
    n_boot = int(n_boot)
    rel = []
    for s in SCENARIOS:
        arr = np.asarray(estimates["Hybrid router"][s], dtype=float)[:, 4]
        rel.append((arr, float(exact_by_scenario[s][4])))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        acc = 0.0
        for arr, ex in rel:
            idx = rng.integers(0, arr.size, arr.size)
            acc += float(np.mean(((arr[idx] - ex) / ex) ** 2))
        stats[b] = math.sqrt(acc / len(rel))
    arrays = {m: {s: np.asarray(estimates[m][s], dtype=float) for s in SCENARIOS}
              for m in METHODS}
    exacts = {s: np.asarray(exact_by_scenario[s], dtype=float) for s in SCENARIOS}
    margins = np.empty(n_boot)
    for b in range(n_boot):
        w = {m: 0 for m in METHODS}
        for s in SCENARIOS:
            ex = exacts[s]
            per = {}
            for m in METHODS:
                arr = arrays[m][s]
                idx = rng.integers(0, arr.shape[0], arr.shape[0])
                per[m] = np.sqrt(np.mean((arr[idx] - ex) ** 2, axis=0))
            for j in range(N_TARGETS):
                w[min(per, key=lambda m: per[m][j])] += 1
        rival = max(w[m] for m in METHODS if m != "Hybrid router")
        margins[b] = w["Hybrid router"] - rival
    return {
        "bootstrap_iterations": n_boot,
        "bootstrap_seed": int(seed),
        "replicates_per_scenario": int(len(estimates["Hybrid router"][SCENARIOS[0]])),
        "hybrid_both_exhaustion_relative_rmse_mean": float(stats.mean()),
        "hybrid_both_exhaustion_relative_rmse_ci95": [
            float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))],
        "win_margin_vs_best_rival_mean": float(margins.mean()),
        "win_margin_vs_best_rival_ci95": [
            float(np.percentile(margins, 2.5)), float(np.percentile(margins, 97.5))],
        "win_margin_definition": ("hybrid cell wins minus the best rival's cell wins "
                                  "over the 5x5 = 25 scenario-target cells; negative "
                                  "means the hybrid wins fewer cells than that rival"),
    }


def run(budget, repeats, out_dir, pilot_paths=1024, rare_fraction=0.5,
        ce_iters=20, ss_levels=5, seed_base=20261123,
        zero_event_floor_fraction=0.10, bootstrap_iterations=5000,
        bootstrap_seed=20261123):
    budget = int(budget)
    repeats = int(repeats)
    exact_by_scenario = {}
    mps_diag = {}
    estimates = {m: {s: [] for s in SCENARIOS} for m in METHODS}
    times = {m: {s: [] for s in SCENARIOS} for m in METHODS}
    estimates_sec = {m: {s: [] for s in SCENARIOS} for m in AMORTISED}
    times_sec = {m: {s: [] for s in SCENARIOS} for m in AMORTISED}
    thetas_by_scenario = {}
    alloc_by_scenario = {}

    for s_idx, scenario in enumerate(SCENARIOS):
        t_scene = time.perf_counter()
        annual, term, F = model(scenario)
        exact = term @ F
        exact_by_scenario[scenario] = exact.tolist()

        cores, mps_annual, info = annual_mps(scenario)
        local_loss = local_loss_vector(scenario)
        P = payoff_tensor(F)
        mps_exact = mps_contract_paths(mps_annual, P)
        del P
        term_vals, term_diag = term_mps_targets(scenario)
        mps_diag[scenario] = {
            "annual_mps_max_abs_error": float(np.abs(mps_annual - annual).max()),
            "annual_mps_mass": float(mps_annual.sum()),
            "path_mps_max_abs_error": float(np.abs(mps_exact - exact).max()),
            "path_mps_rel_error": float(np.abs(mps_exact - exact).max() / np.abs(exact).max()),
            "term_mps_max_abs_error": float(np.abs(term_vals - exact).max()),
            "term_mps_histogram_mass": float(term_diag["histogram_mass"]),
            "term_mps_histogram_negative_mass": float(term_diag["histogram_negative_mass"]),
            "bond_ranks": info["bond_ranks"],
            "core_values": info["core_values"],
            "core_bytes": info["core_bytes"],
        }

        ids, weights, values = path_law(annual, F)
        score = F[:, 0] / F[:, 0].max()
        thetas = {}
        tune_seconds = 0.0
        for j in range(N_TARGETS):
            t0 = time.perf_counter()
            fit = tune(annual, score, ids, weights, values[:, j])
            tune_seconds += time.perf_counter() - t0
            thetas[j] = float(fit["theta"])
        thetas_by_scenario[scenario] = thetas
        mps_diag[scenario]["tuned_theta"] = {str(j): thetas[j] for j in range(N_TARGETS)}
        mps_diag[scenario]["tuning_seconds"] = tune_seconds
        tilt_check = 0.0
        tilt_z = {}
        for j in RARE_TARGETS:
            q_mps, z = tilted_proposal(annual, cores, local_loss, thetas[j])
            tilt_check = max(tilt_check,
                             float(np.abs(q_mps - proposal(annual, score, thetas[j])).max()))
            tilt_z[str(j)] = float(z)
        mps_diag[scenario]["tilted_proposal_max_abs_error"] = tilt_check
        mps_diag[scenario]["tilted_proposal_normalizer"] = tilt_z
        del ids, weights, values

        total = budget * N_TARGETS
        alloc, alloc_info = router_allocation(
            annual, F, thetas, local_loss, cores, total, pilot_paths,
            rare_fraction, seed_base + 1000 * s_idx, zero_event_floor_fraction)
        alloc_by_scenario[scenario] = alloc_info

        for rep in range(repeats):
            seed = seed_base + 1000 * s_idx + rep
            for method in METHODS:
                n_paths = total if method in AMORTISED else budget
                t0 = time.perf_counter()
                if method == "Monte Carlo":
                    est = est_monte_carlo(annual, F, n_paths, seed + 1)
                elif method == "Scrambled Sobol":
                    est = est_sobol(annual, F, n_paths, seed + 2)
                elif method == "Tuned importance sampling":
                    est = est_tuned_is(annual, F, thetas, n_paths, seed + 3)
                elif method == "Adaptive cross-entropy IS":
                    est = est_cross_entropy(annual, F, n_paths, seed + 4, n_iter=ce_iters)
                elif method == "Subset simulation":
                    est = est_subset(annual, F, n_paths, seed + 5, n_levels=ss_levels)
                else:
                    est = est_hybrid(annual, F, thetas, alloc, seed + 6, cores, local_loss)
                dt = time.perf_counter() - t0
                estimates[method][scenario].append(est)
                times[method][scenario].append(dt)
            # Secondary view: the amortising methods at the per-target budget.
            for method in AMORTISED:
                t0 = time.perf_counter()
                if method == "Monte Carlo":
                    est = est_monte_carlo(annual, F, budget, seed + 11)
                else:
                    est = est_sobol(annual, F, budget, seed + 12)
                dt = time.perf_counter() - t0
                estimates_sec[method][scenario].append(est)
                times_sec[method][scenario].append(dt)
        print(f"  {scenario}: {time.perf_counter() - t_scene:.1f}s", flush=True)

    rmse = {m: {s: _rmse(estimates[m][s], exact_by_scenario[s]).tolist()
                for s in SCENARIOS} for m in METHODS}
    rel = {m: {s: (np.asarray(rmse[m][s]) / np.maximum(np.abs(np.asarray(exact_by_scenario[s])), 1e-300)).tolist()
               for s in SCENARIOS} for m in METHODS}

    wins = {m: 0 for m in METHODS}
    wins_matrix = []
    for scenario in SCENARIOS:
        for j in range(N_TARGETS):
            cell = {m: rmse[m][scenario][j] for m in METHODS}
            winner = min(cell, key=lambda m: cell[m])
            wins[winner] += 1
            wins_matrix.append({
                "scenario": scenario, "target": NAMES[j], "target_index": j,
                "winner": winner,
                "rmse": {m: float(cell[m]) for m in METHODS},
            })

    # Both-exhaustion (target index 4) special reporting.
    both = []
    for m in METHODS:
        sq = []
        misses = 0
        total_reps = 0
        per_scenario = {}
        for scenario in SCENARIOS:
            ex = float(exact_by_scenario[scenario][4])
            arr = np.asarray(estimates[m][scenario], dtype=float)[:, 4]
            r = float(np.sqrt(np.mean((arr - ex) ** 2)))
            miss = int(np.sum(np.abs(arr - ex) / ex > 0.1))
            sq.append((r / ex) ** 2)
            misses += miss
            total_reps += arr.size
            per_scenario[scenario] = {
                "exact": ex, "rmse": r, "relative_rmse": r / ex,
                "misses_over_10pct": miss, "replicates": int(arr.size),
            }
        both.append({
            "method": m,
            "relative_rmse": float(math.sqrt(sum(sq) / len(sq))),
            "misses_over_10pct": misses,
            "replicates": total_reps,
            "per_scenario": per_scenario,
        })

    timing = {}
    for m in METHODS:
        flat = [t for s in SCENARIOS for t in times[m][s]]
        timing[m] = {
            "median_seconds_per_estimate": float(np.median(flat)),
            "mean_seconds_per_estimate": float(np.mean(flat)),
            "min_seconds_per_estimate": float(np.min(flat)),
            "max_seconds_per_estimate": float(np.max(flat)),
            "estimates": len(flat),
            "per_scenario_median": {s: float(np.median(times[m][s])) for s in SCENARIOS},
        }
    t_ref = float(np.median([timing[m]["median_seconds_per_estimate"] for m in METHODS]))
    rmse_time = {m: {s: [float(rmse[m][s][j] * math.sqrt(timing[m]["median_seconds_per_estimate"] / t_ref))
                        for j in range(N_TARGETS)] for s in SCENARIOS} for m in METHODS}

    total_paths = {m: budget * N_TARGETS for m in METHODS}
    total_paths["Hybrid router"] = int(sum(alloc_by_scenario[SCENARIOS[0]]["allocation_paths"].values()))
    total_paths_per_target_budget = dict(total_paths)
    for m in AMORTISED:
        total_paths_per_target_budget[m] = int(budget)

    # Secondary view: amortising methods at the per-target budget (B paths).
    rmse_sec = {m: {s: rmse[m][s] for s in SCENARIOS} for m in METHODS}
    wins_sec = {m: 0 for m in METHODS}
    for m in AMORTISED:
        rmse_sec[m] = {s: _rmse(estimates_sec[m][s], exact_by_scenario[s]).tolist()
                       for s in SCENARIOS}
    for scenario in SCENARIOS:
        for j in range(N_TARGETS):
            cell = {m: rmse_sec[m][scenario][j] for m in METHODS}
            wins_sec[min(cell, key=lambda m: cell[m])] += 1
    timing_sec = {}
    for m in AMORTISED:
        flat = [t for s in SCENARIOS for t in times_sec[m][s]]
        timing_sec[m] = {
            "median_seconds_per_estimate": float(np.median(flat)),
            "paths_per_scenario": int(budget),
            "estimates": len(flat),
        }

    # ---- budget accounting: pilot / training draws charged to the budget ----
    total = budget * N_TARGETS
    ce_train, ce_final = ce_split(budget, ce_iters)
    budget_accounting = {
        "requested_total_paths_per_scenario": int(total),
        "rule": ("every method is capped at 5*budget paths per scenario; pilot and "
                 "adaptive-training draws are subtracted from that cap before the main "
                 "estimation draw, so pilot_paths_used + main_paths_used == total_paths "
                 "== 5*budget for every method, and no method exceeds the budget"),
        "methods": {},
    }
    for m in METHODS:
        if m == "Hybrid router":
            pilot = int(alloc_by_scenario[SCENARIOS[0]]["pilot_total_paths"])
            main_paths = int(alloc_by_scenario[SCENARIOS[0]]["main_paths"])
        elif m == "Adaptive cross-entropy IS":
            pilot = int(ce_train) * int(ce_iters) * N_TARGETS
            main_paths = int(ce_final) * N_TARGETS
        else:
            pilot = 0
            main_paths = int(total)
        budget_accounting["methods"][m] = {
            "pilot_paths_used": int(pilot),
            "main_paths_used": int(main_paths),
            "total_paths": int(pilot + main_paths),
            "within_budget": bool(pilot + main_paths == total),
        }
    budget_accounting["all_within_budget"] = all(
        v["within_budget"] for v in budget_accounting["methods"].values())
    budget_accounting["non_sampled_tuning_note"] = (
        "tuned IS and the hybrid router tune their exponential tilt by exact "
        "enumeration of the 1,000,000-path annual law (1e6 deterministic path "
        "evaluations per scenario, shared across targets).  This is not a sampled "
        "draw and is not charged to the sampled budget; it is disclosed here as a "
        "separate tuning cost.")
    budget_accounting["pilot_zero_event_branch_count"] = int(sum(
        alloc_by_scenario[s]["pilot_zero_event_count"] for s in SCENARIOS))
    budget_accounting["pilot_zero_event_targets"] = {
        s: [int(j) for j in RARE_TARGETS
            if alloc_by_scenario[s]["pilot_zero_events"][str(j)]]
        for s in SCENARIOS}

    boot = _bootstrap(estimates, exact_by_scenario, bootstrap_iterations, bootstrap_seed)

    hybrid_both = next(b for b in both if b["method"] == "Hybrid router")["relative_rmse"]
    classical = [m for m in METHODS if m != "Hybrid router"]
    # Two distinct "best classical" notions: the cell-win leader (most of the 25
    # scenario-target cells) and the both-exhaustion leader (lowest relative RMSE
    # on the rarest target).  Name them explicitly so the report cannot be read
    # as if the exhaustion leader also led the win count.
    best_rival = max(classical, key=lambda m: wins[m])
    best_rival_wins = wins[best_rival]
    exhaustion_leaders = [
        (b["method"], b["relative_rmse"]) for b in both if b["method"] in classical
    ]
    best_classical_both_method, best_classical_both = min(
        exhaustion_leaders, key=lambda item: item[1]
    )
    losses_retained = []
    for w in wins_matrix:
        if w["winner"] == "Hybrid router":
            continue
        gap = float(w["rmse"]["Hybrid router"] - w["rmse"][w["winner"]])
        losses_retained.append({
            "scenario": w["scenario"], "target": w["target"],
            "target_index": w["target_index"], "winner": w["winner"],
            "hybrid_rmse": float(w["rmse"]["Hybrid router"]),
            "rival_rmse": float(w["rmse"][w["winner"]]),
            "rmse_gap": gap,
            "relative_gap": gap / float(w["rmse"][w["winner"]]),
        })

    report = {
        "schema": "quantassess-hybrid-router-v1",
        "budget": budget,
        "budget_basis": (
            "every method materialises exactly 5*budget annual paths per scenario "
            "(matched TOTAL budget). Per-target methods (tuned IS, cross-entropy IS, "
            "subset simulation) spend `budget` paths on each of the five targets; the "
            "hybrid router redistributes the same 5*budget across the five targets; "
            "Monte Carlo and scrambled Sobol amortise one shared draw across all five "
            "targets and are therefore run with the full 5*budget paths. Pilot and "
            "adaptive-training draws are charged to the budget (see budget_accounting)"),
        "repeats": repeats,
        "scenarios": list(SCENARIOS),
        "targets": list(NAMES),
        "methods": list(METHODS),
        "bulk_targets": list(BULK_TARGETS),
        "rare_targets": list(RARE_TARGETS),
        "exact": exact_by_scenario,
        "mps": mps_diag,
        "allocation": alloc_by_scenario,
        "thetas": {s: {str(j): thetas_by_scenario[s][j] for j in range(N_TARGETS)}
                   for s in SCENARIOS},
        "rmse": rmse,
        "relative_rmse": rel,
        "wins": wins,
        "wins_matrix": wins_matrix,
        "losses_retained": losses_retained,
        "both_exhaustion": both,
        "bootstrap": boot,
        "budget_accounting": budget_accounting,
        "hybrid_both_exhaustion_relative_rmse": float(hybrid_both),
        "best_classical_both_exhaustion_relative_rmse": float(best_classical_both),
        "best_classical_both_exhaustion_method": best_classical_both_method,
        "best_rival_method": best_rival,
        "best_rival_wins": int(best_rival_wins),
        "zero_event_floor_fraction_of_rare_pool": float(zero_event_floor_fraction),
        "timings": timing,
        "timing_basis": ("in-process wall clock, estimation only (tuning and pilot "
                         "excluded); one estimate = one method x scenario x replicate "
                         "producing all five targets"),
        "matched_time_seconds": t_ref,
        "rmse_at_matched_time": rmse_time,
        "matched_time_basis": ("RMSE * sqrt(t_method / t_ref) with t_ref the median "
                               "per-estimate time across methods; assumes RMSE ~ t^-1/2"),
        "total_paths_per_scenario": total_paths,
        "total_paths_per_scenario_per_target_budget": total_paths_per_target_budget,
        "rmse_per_target_budget": rmse_sec,
        "wins_per_target_budget": wins_sec,
        "timings_per_target_budget": timing_sec,
        "per_target_budget_basis": (
            "secondary view: the amortising methods (Monte Carlo, scrambled Sobol) "
            "are re-run with only `budget` physical paths, so every method-target "
            "cell is backed by `budget` paths; the per-target methods and the "
            "hybrid router are unchanged from the primary table"),
        "parameters": {
            "pilot_paths": pilot_paths,
            "rare_fraction": rare_fraction,
            "ce_iterations": ce_iters,
            "ss_levels": ss_levels,
            "seed_base": seed_base,
            "zero_event_floor_fraction_of_rare_pool": zero_event_floor_fraction,
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": bootstrap_seed,
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    report["verdict"] = build_verdict(report)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hybrid-router.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out_dir / "hybrid-router.md").write_text(render_markdown(report) + "\n")
    return report


def build_verdict(report):
    wins = report["wins"]
    hybrid = wins["Hybrid router"]
    classical = [m for m in report["methods"] if m != "Hybrid router"]
    best_rival = max(classical, key=lambda m: wins[m])
    best_rival_wins = wins[best_rival]
    both = {b["method"]: b for b in report["both_exhaustion"]}
    hybrid_both = both["Hybrid router"]["relative_rmse"]
    best_classical_both = min(both[m]["relative_rmse"] for m in classical)
    wins_ok = hybrid > best_rival_wins
    both_ok = hybrid_both <= best_classical_both
    advantage = bool(wins_ok and both_ok)
    boot = report["bootstrap"]
    order = sorted(report["methods"], key=lambda m: wins[m], reverse=True)
    parts = [
        f"Primary (matched TOTAL materialised budget, 5*budget paths per method): "
        f"win counts over the 25 scenario-target cells: "
        + ", ".join(f"{m} {wins[m]}" for m in order) + ".",
        f"Secondary (every cell backed by `budget` paths, amortising methods "
        f"re-run at `budget`): win counts: "
        + ", ".join(f"{m} {report['wins_per_target_budget'][m]}" for m in
                    sorted(report["methods"],
                           key=lambda m: report["wins_per_target_budget"][m],
                           reverse=True)) + ".",
        f"Both-exhaustion relative RMSE: hybrid {hybrid_both:.4g} vs best classical "
        f"{best_classical_both:.4g} ({min(classical, key=lambda m: both[m]['relative_rmse'])}).",
        f"Bootstrap 95% CI, hybrid both-exhaustion relative RMSE: "
        f"[{boot['hybrid_both_exhaustion_relative_rmse_ci95'][0]:.4g}, "
        f"{boot['hybrid_both_exhaustion_relative_rmse_ci95'][1]:.4g}]; win margin vs "
        f"best rival ({best_rival}): {boot['win_margin_vs_best_rival_mean']:.2f} "
        f"[{boot['win_margin_vs_best_rival_ci95'][0]:.0f}, "
        f"{boot['win_margin_vs_best_rival_ci95'][1]:.0f}] cells "
        f"(seed {boot['bootstrap_seed']}, {boot['bootstrap_iterations']} resamples).",
    ]
    win_cells = [w for w in report["wins_matrix"] if w["winner"] == "Hybrid router"]
    win_txt = "; ".join(f"{w['scenario']}/{w['target']}" for w in win_cells) or "none"
    gaps = sorted(report["losses_retained"], key=lambda d: -d["relative_gap"])
    gap_txt = "; ".join(f"{d['scenario']}/{d['target']} loses to {d['winner']} by "
                        f"{d['relative_gap']:.3g}x" for d in gaps[:6])
    reason = (
        f"hybrid_advantage requires BOTH strictly more cell wins than every rival "
        f"({hybrid} vs best rival {best_rival} {best_rival_wins}) AND a "
        f"both-exhaustion relative RMSE no worse than the best classical method "
        f"({hybrid_both:.4g} vs {best_classical_both:.4g}); neither holds "
        f"(wins_ok={wins_ok}, both_ok={both_ok}). The hybrid wins only "
        f"{win_txt}. Its largest relative losses: {gap_txt}. "
        + " ".join(parts))
    return {"hybrid_advantage": advantage, "reason": reason,
            "wins_ok": bool(wins_ok), "both_exhaustion_ok": bool(both_ok)}


def render_markdown(report):
    lines = [
        "# Hybrid router vs classical baselines (matched budget)",
        "",
        f"- Budget: **{report['budget']}** paths per scenario-target estimate "
        f"({report['budget_basis']}).",
        f"- Repeats: {report['repeats']}; scenarios: {', '.join(report['scenarios'])}.",
        f"- MPS note: the MPS contraction is classical dense tensor-train arithmetic "
        f"on CPU; no quantum hardware or simulator is used.",
        "",
        "## Router allocation (paths per scenario)",
        "",
        "| Scenario | T0 Expected | T1 Joint attach | T2 Loss>80m | T3 Stop loss | T4 Both exhausted | total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["scenarios"]:
        a = report["allocation"][s]["allocation_paths"]
        lines.append(f"| {s} | {a['0']} | {a['1']} | {a['2']} | {a['3']} | {a['4']} | "
                     f"{sum(a.values())} |")
    lines += [
        "",
        "Pilot Neyman allocation on the three rare targets "
        f"({report['allocation'][report['scenarios'][0]]['pilot_paths_per_rare_target']} "
        "pilot paths each, charged to the budget; rare fraction "
        f"{report['parameters']['rare_fraction']}); the remainder is split "
        "equally between the two bulk targets. Allocation totals below are the "
        "post-pilot main draws.",
        "",
        "## Budget accounting (pilots charged to the budget)",
        "",
        f"Requested total per scenario: **{report['budget_accounting']['requested_total_paths_per_scenario']}** "
        "paths (5 x budget). Pilot and adaptive-training draws are subtracted before "
        "the main estimation draw.",
        "",
        "| Method | pilot paths | main paths | total | within budget |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for m in report["methods"]:
        a = report["budget_accounting"]["methods"][m]
        lines.append(f"| {m} | {a['pilot_paths_used']} | {a['main_paths_used']} | "
                     f"{a['total_paths']} | {str(a['within_budget']).lower()} |")
    ba = report["budget_accounting"]
    lines += [
        "",
        f"All methods within budget: {str(ba['all_within_budget']).lower()}.",
        "",
        "Zero-rare-event pilot policy: a rare target whose pilot sees no event "
        "(payoff > 0) is flagged `pilot_zero_events` and receives a floor of "
        f"{report['zero_event_floor_fraction_of_rare_pool']:.2f} of the rare pool. "
        "A general minimum floor of "
        f"{report['allocation'][report['scenarios'][0]]['base_floor_fraction_of_rare_pool']:.2f} "
        "of the rare pool applies to every rare target, because a raw Neyman share "
        "can round to zero paths when one target's payoff scale dwarfs the others. "
        "Exact DP / enumeration is available and cheap but is the scoring oracle "
        "for every method, so it is deliberately NOT used as the fallback (that "
        "would leak the answer); the floor branch is used instead.",
        "",
        f"Zero-event branches triggered: **{ba['pilot_zero_event_branch_count']}** "
        f"scenario-target pairs. Per scenario, flagged target indices: "
        + "; ".join(f"{s} {ba['pilot_zero_event_targets'][s]}"
                    for s in report["scenarios"]) + ".",
        "",
        f"Non-sampled tuning: {ba['non_sampled_tuning_note']}",
        "",
        "## RMSE (matched budget)",
        "",
        "| Scenario | Target | " + " | ".join(report["methods"]) + " |",
        "| --- | --- |" + " ---: |" * len(report["methods"]),
    ]
    for s in report["scenarios"]:
        for j, name in enumerate(report["targets"]):
            row = [f"| {s} | {name} "]
            vals = [report["rmse"][m][s][j] for m in report["methods"]]
            best = min(vals)
            for m, v in zip(report["methods"], vals):
                row.append(f"| {v:.6g}{'*' if v == best else ''} ")
            lines.append("".join(row) + "|")
    lines += [
        "",
        "\\* lowest RMSE in the row. Win counts: "
        + ", ".join(f"{m} {report['wins'][m]}" for m in report["methods"]) + ".",
        "",
        "Every method materialises 5*budget = "
        f"{5 * report['budget']} paths per scenario in this primary table; the "
        "amortising methods read all five targets off that one shared draw.",
        "",
        "## RMSE, secondary view (every cell backed by `budget` paths)",
        "",
        "Monte Carlo and scrambled Sobol re-run with only `budget` physical paths;",
        "all other methods unchanged.",
        "",
        "| Scenario | Target | " + " | ".join(report["methods"]) + " |",
        "| --- | --- |" + " ---: |" * len(report["methods"]),
    ]
    for s in report["scenarios"]:
        for j, name in enumerate(report["targets"]):
            row = [f"| {s} | {name} "]
            vals = [report["rmse_per_target_budget"][m][s][j] for m in report["methods"]]
            best = min(vals)
            for m, v in zip(report["methods"], vals):
                row.append(f"| {v:.6g}{'*' if v == best else ''} ")
            lines.append("".join(row) + "|")
    lines += [
        "",
        "Win counts (secondary): "
        + ", ".join(f"{m} {report['wins_per_target_budget'][m]}" for m in report["methods"])
        + ".",
        "",
        "## Both-exhaustion target (target 4)",
        "",
        "| Method | relative RMSE | replicates with >10% error | replicates |",
        "| --- | ---: | ---: | ---: |",
    ]
    for b in report["both_exhaustion"]:
        lines.append(f"| {b['method']} | {b['relative_rmse']:.6g} | "
                     f"{b['misses_over_10pct']} | {b['replicates']} |")
    boot = report["bootstrap"]
    lines += [
        "",
        "Bootstrap 95% intervals over replicates "
        f"(seed {boot['bootstrap_seed']}, {boot['bootstrap_iterations']} resamples, "
        f"{boot['replicates_per_scenario']} replicates per scenario):",
        "",
        f"- hybrid both-exhaustion relative RMSE: "
        f"{boot['hybrid_both_exhaustion_relative_rmse_mean']:.4g} "
        f"[{boot['hybrid_both_exhaustion_relative_rmse_ci95'][0]:.4g}, "
        f"{boot['hybrid_both_exhaustion_relative_rmse_ci95'][1]:.4g}]",
        f"- win margin vs best rival ({report['best_rival_method']}): "
        f"{boot['win_margin_vs_best_rival_mean']:.2f} cells "
        f"[{boot['win_margin_vs_best_rival_ci95'][0]:.0f}, "
        f"{boot['win_margin_vs_best_rival_ci95'][1]:.0f}]",
        "",
        "## Losses retained (every cell the hybrid does NOT win)",
        "",
        f"Hybrid both-exhaustion relative RMSE {report['hybrid_both_exhaustion_relative_rmse']:.4g} "
        f"vs best classical {report['best_classical_both_exhaustion_relative_rmse']:.4g} "
        f"({report['best_classical_both_exhaustion_method']}); cell-win rival is "
        f"{report['best_rival_method']}.",
        "",
        "| Scenario | Target | winner | hybrid RMSE | rival RMSE | gap | relative gap |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for d in report["losses_retained"]:
        lines.append(f"| {d['scenario']} | {d['target']} | {d['winner']} | "
                     f"{d['hybrid_rmse']:.6g} | {d['rival_rmse']:.6g} | "
                     f"{d['rmse_gap']:.6g} | {d['relative_gap']:.4g} |")
    lines += [
        "",
        "## Wall clock (in-process, estimation only)",
        "",
        "| Method | median s/estimate | mean s/estimate |",
        "| --- | ---: | ---: |",
    ]
    for m in report["methods"]:
        t = report["timings"][m]
        lines.append(f"| {m} | {t['median_seconds_per_estimate']:.4g} | "
                     f"{t['mean_seconds_per_estimate']:.4g} |")
    lines += [
        "",
        f"## RMSE scaled to a common time ({report['matched_time_seconds']:.4g} s)",
        "",
        "RMSE * sqrt(t_method / t_ref); assumes RMSE ~ t^-1/2.",
        "",
        "| Scenario | Target | " + " | ".join(report["methods"]) + " |",
        "| --- | --- |" + " ---: |" * len(report["methods"]),
    ]
    for s in report["scenarios"]:
        for j, name in enumerate(report["targets"]):
            row = [f"| {s} | {name} "]
            for m in report["methods"]:
                row.append(f"| {report['rmse_at_matched_time'][m][s][j]:.6g} ")
            lines.append("".join(row) + "|")
    lines += [
        "",
        "## MPS diagnostics",
        "",
        "| Scenario | annual MPS abs err | 3y path MPS abs err | 3y term MPS abs err | tilted-prop abs err | bond ranks |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in report["scenarios"]:
        d = report["mps"][s]
        lines.append(f"| {s} | {d['annual_mps_max_abs_error']:.3g} | "
                     f"{d['path_mps_max_abs_error']:.3g} | {d['term_mps_max_abs_error']:.3g} | "
                     f"{d['tilted_proposal_max_abs_error']:.3g} | {d['bond_ranks']} |")
    lines += [
        "",
        "## Verdict",
        "",
        f"**hybrid_advantage: {str(report['verdict']['hybrid_advantage']).lower()}**",
        "",
        report["verdict"]["reason"],
        "",
        f"Total materialised paths per scenario (primary): "
        + ", ".join(f"{m} {report['total_paths_per_scenario'][m]}" for m in report["methods"])
        + ".",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=139264,
                    help="paths per scenario-target estimate (default 139264)")
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("review-output/hybrid-router"))
    ap.add_argument("--pilot-paths", type=int, default=1024)
    ap.add_argument("--rare-fraction", type=float, default=0.5)
    ap.add_argument("--ce-iters", type=int, default=20)
    ap.add_argument("--ss-levels", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--zero-event-floor", type=float, default=0.10,
                    help="floor, as a fraction of the rare pool, for a rare target "
                         "whose pilot sees zero events")
    ap.add_argument("--bootstrap-iterations", type=int, default=5000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261123)
    args = ap.parse_args(argv)
    if args.repeats < 2 or args.budget < 8:
        ap.error("need >=2 repeats and a budget of at least 8 paths")
    if not 0.0 < args.rare_fraction < 1.0:
        ap.error("--rare-fraction must lie in (0, 1)")
    report = run(args.budget, args.repeats, args.out,
                 pilot_paths=args.pilot_paths, rare_fraction=args.rare_fraction,
                 ce_iters=args.ce_iters, ss_levels=args.ss_levels, seed_base=args.seed,
                 zero_event_floor_fraction=args.zero_event_floor,
                 bootstrap_iterations=args.bootstrap_iterations,
                 bootstrap_seed=args.bootstrap_seed)
    print(json.dumps({
        "budget": report["budget"],
        "wins": report["wins"],
        "wins_per_target_budget": report["wins_per_target_budget"],
        "hybrid_advantage": report["verdict"]["hybrid_advantage"],
        "budget_accounting": report["budget_accounting"],
        "zero_event_floor_fraction_of_rare_pool":
            report["zero_event_floor_fraction_of_rare_pool"],
        "pilot_zero_event_branch_count":
            report["budget_accounting"]["pilot_zero_event_branch_count"],
        "bootstrap": report["bootstrap"],
        "both_exhaustion": [{"method": b["method"],
                             "relative_rmse": b["relative_rmse"],
                             "misses_over_10pct": b["misses_over_10pct"]}
                            for b in report["both_exhaustion"]],
        "losses_retained_count": len(report["losses_retained"]),
        "out": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
