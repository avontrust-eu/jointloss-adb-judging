"""Direct probability tensor propagation by uniformization.
No dense joint tensor is constructed in propagate_tt or contract_targets.
TT rounding is deterministic and can introduce signed mass: diagnostics are mandatory.
"""

import math, time
import numpy as np
from scipy.stats import poisson
from scipy.linalg import expm
from .benchmark import rates
from .model_config import contract_config


def inputs(n=2, scenario="adb-base", topology="global"):
    if n < 1 or topology not in ("global", "adjacent"):
        raise ValueError("Invalid country count or topology")
    contract_config(scenario)
    seeds = [
        rates(np.array([0.03883, 0.02331, 0.01790, 0.01184])),
        rates(np.array([0.03925, 0.01743, 0.01332, 0.01043])),
    ]
    rr = [seeds[i % 2] for i in range(n)]
    totals = np.array([v.sum() for v in rr])
    weights = [v / v.sum() for v in rr]
    c = (
        (0.075 * totals[0] + 0.074 * totals[1 % n])
        / 2
        * ({"adb-independent": 0, "adb-common-shock": 2}.get(scenario, 1))
    )
    mu = -np.log(0.98) * (2 if scenario == "adb-rain-stress" else 1)
    cr = mu * (0 if scenario == "adb-independent" else 0.25)
    groups = (
        [tuple(range(n))]
        if topology == "global"
        else [(i, i + 1) for i in range(n - 1)]
    )
    eq_mats = []
    for w in weights:
        a = np.zeros((5, 5))
        for old in range(5):
            for k in range(1, 5):
                a[old, min(old + k, 4)] += w[k - 1]
        eq_mats.append(a)
    rain_mats = [np.array([[0.0, 1.0], [0.0, 1.0]]) for _ in range(n)]

    def events(total, shared):
        ev = []
        for i, L in enumerate(total):
            solo = L - shared * sum(i in g for g in groups)
            assert solo >= 0
            ev.append((float(solo), (i,)))
        return ev + [(float(shared), g) for g in groups if shared]

    return eq_mats, events(totals, c), rain_mats, events([mu] * n, cr)


def delta(n, m):
    cores = [np.zeros((1, m, 1)) for _ in range(n)]
    for a in cores:
        a[0, 0, 0] = 1
    return cores


def add(A, B, wa=1.0, wb=1.0):
    n = len(A)
    if n == 1:
        return [wa * A[0] + wb * B[0]]
    C = [np.concatenate([wa * A[0], wb * B[0]], axis=2)]
    for a, b in zip(A[1:-1], B[1:-1]):
        c = np.zeros((a.shape[0] + b.shape[0], a.shape[1], a.shape[2] + b.shape[2]))
        c[: a.shape[0], :, : a.shape[2]] = a
        c[a.shape[0] :, :, a.shape[2] :] = b
        C.append(c)
    C.append(np.concatenate([A[-1], B[-1]], axis=0))
    return C


def rounding(A, rank, tol=1e-13):
    C = [a.copy() for a in A]
    for i in range(len(C) - 1):
        l, m, r = C[i].shape
        q, z = np.linalg.qr(C[i].reshape(l * m, r), mode="reduced")
        C[i] = q.reshape(l, m, q.shape[1])
        C[i + 1] = np.tensordot(z, C[i + 1], axes=(1, 0))
    discarded = 0.0
    for i in range(len(C) - 1, 0, -1):
        l, m, r = C[i].shape
        u, s, v = np.linalg.svd(C[i].reshape(l, m * r), full_matrices=False)
        k = max(1, min(rank, int(np.sum(s > tol))))
        discarded += float(np.sum(s[k:] ** 2))
        C[i] = v[:k].reshape(k, m, r)
        C[i - 1] = np.tensordot(C[i - 1], u[:, :k] * s[:k], axes=(2, 0))
    return C, math.sqrt(discarded)


def mass(A):
    v = np.ones(1)
    for a in A:
        v = v @ a.sum(axis=1)
    return float(v[0])


def propagate_tt(mats, events, rank=8, years=3, tail=1e-14):
    nu = sum(rate for rate, g in events)
    K = int(poisson.isf(tail, years * nu))
    p = delta(len(mats), len(mats[0]))
    out = [a.copy() for a in p]
    weight = np.exp(-years * nu)
    out[0] *= weight
    discard = 0.0
    applications = 0
    peak_coeff = sum(a.size for a in out)
    for k in range(1, K + 1):
        terms = []
        for rate, group in events:
            if rate == 0:
                continue
            b = [a.copy() for a in p]
            for i in group:
                b[i] = np.einsum("air,ij->ajr", b[i], mats[i])
                applications += 1
            terms.append((rate / nu, b))
        pnew = terms[0][1]
        pnew[0] *= terms[0][0]
        for scale, b in terms[1:]:
            pnew = add(pnew, b, 1, scale)
        peak_coeff = max(peak_coeff, sum(a.size for a in pnew))
        p, err = rounding(pnew, rank)
        discard += err
        weight *= years * nu / k
        out = add(out, p, 1, weight)
        peak_coeff = max(peak_coeff, sum(a.size for a in out))
        out, err = rounding(out, rank)
        discard += err
    raw_mass = mass(out)
    out[0] /= raw_mass
    return out, {
        "poisson_terms": K + 1,
        "poisson_omitted_mass": float(poisson.sf(K, years * nu)),
        "normalization_before": raw_mass,
        "rounding_local_residual_sum": discard,
        "local_matrix_applications": applications,
        "ranks": [a.shape[2] for a in out[:-1]],
        "stored_coefficients": sum(a.size for a in out),
        "max_intermediate_tt_coefficients": peak_coeff,
    }


def product_cores(E, R):
    return [
        np.einsum("aib,cjd->acijbd", e, r).reshape(
            e.shape[0] * r.shape[0], 10, e.shape[2] * r.shape[2]
        )
        for e, r in zip(E, R)
    ]


def contract_targets(E, R, scenario="adb-base"):
    return contract_joint_targets(product_cores(E, R), scenario)


def contract_joint_targets(C, scenario="adb-base"):
    """Contract joint local EQ/rain cores, ordered as 2*a+r."""
    n = len(C)
    config = contract_config(scenario)
    eqtick, raintick = config.eq_tick, config.rain_tick
    ticks = np.array([eqtick * a + raintick * r for a in range(5) for r in range(2)])
    dp = np.ones((1, 1))
    attached = np.ones(1)
    exhaust = np.ones(1)
    for core in C:
        nxt = np.zeros((dp.shape[0] + config.principal_ticks, core.shape[2]))
        for j, t in enumerate(ticks):
            nxt[t : t + len(dp)] += dp @ core[:, j, :]
        dp = nxt
        attached = attached @ core[:, ticks > 0, :].sum(axis=1)
        exhaust = exhaust @ core[:, 9, :]
    hist = dp[:, 0]
    money = np.arange(len(hist)) * config.money_per_tick
    threshold = n * config.threshold_per_country
    vals = np.array(
        [
            hist @ money,
            attached[0],
            hist[money > threshold].sum(),
            hist @ np.maximum(money - threshold, 0),
            exhaust[0],
        ]
    )
    return vals, {
        "histogram_negative_mass": float(-hist[hist < 0].sum()),
        "histogram_mass": float(hist.sum()),
        "combined_core_coefficients": sum(c.size for c in C),
        "histogram": hist.tolist(),
    }


def dense(A):
    v = A[0]
    for a in A[1:]:
        v = np.tensordot(v, a, axes=(-1, 0))
    return v.ravel()


def dense_uniform(mats, events, years=3):
    shape = [len(a) for a in mats]
    p = np.zeros(shape)
    p.flat[0] = 1
    nu = sum(r for r, g in events)
    if nu == 0:
        return p
    K = int(poisson.isf(1e-15, years * nu))
    weight = np.exp(-years * nu)
    out = weight * p
    for k in range(1, K + 1):
        nxt = np.zeros_like(p)
        for rate, group in events:
            b = p
            for i in group:
                b = np.moveaxis(np.tensordot(b, mats[i], axes=(i, 0)), -1, i)
            nxt += rate / nu * b
        p = nxt
        weight *= years * nu / k
        out += weight * p
    return out / out.sum()


def dense_targets(eq, rain, scenario="adb-base"):
    n = eq.ndim
    es = np.indices(eq.shape).reshape(n, -1).T
    rs = np.indices(rain.shape).reshape(n, -1).T
    config = contract_config(scenario)
    eqtick, raintick = config.eq_tick, config.rain_tick
    vals = np.zeros(5)
    for r, prob in zip(rs, rain.ravel()):
        local = eqtick * es + raintick * r
        loss = local.sum(axis=1) * config.money_per_tick
        w = eq.ravel() * prob
        vals += np.array(
            [
                w @ loss,
                w[np.all(local > 0, axis=1)].sum(),
                w[loss > config.threshold_per_country * n].sum(),
                w @ np.maximum(loss - config.threshold_per_country * n, 0),
                w[np.all(local == config.principal_ticks, axis=1)].sum(),
            ]
        )
    return vals


def conditioned_components(mats, events, years=3):
    """Strong classical baseline for one global common shock; no global state tensor."""
    n = len(mats)
    shared = [(r, g) for r, g in events if len(g) > 1]
    assert len(shared) <= 1 and (not shared or len(shared[0][1]) == n)
    c = shared[0][0] if shared else 0
    K = int(poisson.isf(1e-15, years * c)) if c else 0
    components = []
    for k in range(K + 1):
        weight = float(poisson.pmf(k, years * c)) if c else 1.0
        vec = []
        for i, a in enumerate(mats):
            solo = sum(r for r, g in events if g == (i,))
            q = expm(years * solo * (a - np.eye(len(a))))[0] @ np.linalg.matrix_power(
                a, k
            )
            vec.append(q)
        components.append((weight, vec))
    return components


def conditional_targets(mats, events, rmats, revents, scenario="adb-base"):
    E = conditioned_components(mats, events)
    R = conditioned_components(rmats, revents)
    vals = np.zeros(5)
    config = contract_config(scenario)
    eqtick, raintick = config.eq_tick, config.rain_tick
    n = len(mats)
    for ew, es in E:
        for rw, rs in R:
            hist = np.ones(1)
            attach = exhaust = 1.0
            for e, r in zip(es, rs):
                p = np.outer(e, r).ravel()
                h = np.zeros(config.principal_ticks + 1)
                for a in range(5):
                    for b in range(2):
                        h[eqtick * a + raintick * b] += p[2 * a + b]
                hist = np.convolve(hist, h)
                attach *= 1 - p[0]
                exhaust *= p[9]
            money = np.arange(len(hist)) * config.money_per_tick
            vals += (
                ew
                * rw
                * np.array(
                    [
                        hist @ money,
                        attach,
                        hist[money > config.threshold_per_country * n].sum(),
                        hist @ np.maximum(money - config.threshold_per_country * n, 0),
                        exhaust,
                    ]
                )
            )
    return vals, {
        "components_eq": len(E),
        "components_rain": len(R),
        "stored_values": sum(1 + sum(v.size for v in vs) for w, vs in E + R),
        "omitted_mass_bound": float(
            poisson.sf(len(E) - 1, 3 * sum(r for r, g in events if len(g) > 1))
            + poisson.sf(len(R) - 1, 3 * sum(r for r, g in revents if len(g) > 1))
        ),
    }
