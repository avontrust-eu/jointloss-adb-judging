"""Independent implementation of ADB brief. CPU-only. No quantum hardware.
Run: python -m quantassess.benchmark --out dist/results.json
TT-SVD is fitted to an enumerated term tensor: compression study, not scalable learning.
"""

import argparse, itertools, json, time, platform
import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc

ST = np.array(list(itertools.product(range(5), range(5), range(2), range(2))))
NAMES = [
    "Expected loss",
    "Joint attachment",
    "Loss > $80m",
    "Stop loss > $80m",
    "Both exhausted",
]
SCENARIOS = [
    "adb-base",
    "adb-independent",
    "adb-common-shock",
    "adb-rain-stress",
    "adb-rain-cover",
]


def rates(t):
    p0 = 1 - t[0]
    p = np.array(t[:-1]) - t[1:]
    L = -np.log(p0)
    l1 = p[0] / p0
    l2 = p[1] / p0 - l1 * l1 / 2
    l3 = p[2] / p0 - l1 * l2 - l1**3 / 6
    return np.array([l1, l2, l3, L - l1 - l2 - l3])


def model(s):
    r1 = rates(np.array([0.03883, 0.02331, 0.01790, 0.01184]))
    r2 = rates(np.array([0.03925, 0.01743, 0.01332, 0.01043]))
    L1, L2 = r1.sum(), r2.sum()
    w1, w2 = r1 / L1, r2 / L2
    c = (
        (0.075 * L1 + 0.074 * L2)
        / 2
        * ({"adb-independent": 0, "adb-common-shock": 2}.get(s, 1))
    )
    G = np.zeros((25, 25))
    for a, b in itertools.product(range(5), repeat=2):
        i = 5 * a + b
        for k in range(1, 5):
            G[i, 5 * min(a + k, 4) + b] += (L1 - c) * w1[k - 1]
            G[i, 5 * a + min(b + k, 4)] += (L2 - c) * w2[k - 1]
            for j in range(1, 5):
                G[i, 5 * min(a + k, 4) + min(b + j, 4)] += c * w1[k - 1] * w2[j - 1]
        G[i, i] -= G[i].sum()
    mu = -np.log(0.98) * (2 if s == "adb-rain-stress" else 1)
    cr = mu * (0 if s == "adb-independent" else 0.25)

    def distribution(t):
        eq = expm(t * G)[0]
        p00 = np.exp(-t * (2 * mu - cr))
        one = np.exp(-t * mu) - p00
        rain = np.array([p00, one, one, 1 - p00 - 2 * one])
        p = np.outer(eq, rain).ravel()
        return np.maximum(p, 0) / p.sum()

    eqcap, raincap = (60e6, 20e6) if s == "adb-rain-cover" else (70e6, 10e6)
    losses = ST[:, :2] * eqcap / 4 + ST[:, 2:] * raincap
    loss = losses.sum(axis=1)
    F = np.array(
        [
            loss,
            np.all(losses > 0, axis=1),
            loss > 80e6,
            np.maximum(loss - 80e6, 0),
            np.all(np.isclose(losses, 80e6), axis=1),
        ]
    ).T.astype(float)
    return distribution(1), distribution(3), F


def tt(p, rank):
    shape = (5, 5, 2, 2)
    r = 1
    rest = p.reshape(shape)
    cores = []
    for n in shape[:-1]:
        u, s, v = np.linalg.svd(rest.reshape(r * n, -1), full_matrices=False)
        k = min(rank, len(s))
        cores.append(u[:, :k].reshape(r, n, k))
        rest = s[:k, None] * v[:k]
        r = k
    cores.append(rest.reshape(r, shape[-1], 1))
    out = cores[0]
    for core in cores[1:]:
        out = np.tensordot(out, core, axes=(-1, 0))
    raw = out.ravel()
    negative = float(-raw[raw < 0].sum())
    q = np.maximum(raw, 0)
    q /= q.sum()
    return q, {
        "rank_cap": rank,
        "ranks": [c.shape[2] for c in cores[:-1]],
        "parameters": sum(c.size for c in cores),
        "negative_mass_before_clip": negative,
        "tv_distance": float(abs(p - q).sum() / 2),
    }


def evaluate_paths(ids, F):
    states = np.minimum(ST[ids].sum(axis=1), [4, 4, 1, 1])
    ind = ((states[:, 0] * 5 + states[:, 1]) * 2 + states[:, 2]) * 2 + states[:, 3]
    return F[ind]


def run_sampling(p, F, method, n, seed):
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(p)
    cdf[-1] = 1
    if method == "Sobol":
        u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    else:
        u = rng.random((n, 3))
    if method == "Importance":
        tilt = p * F[:, 0]
        tilt /= tilt.sum()
        q = 0.5 * p + 0.5 * tilt
        ids = np.searchsorted(np.cumsum(q), u)
        weight = np.prod(p[ids] / q[ids], axis=1)
        return (evaluate_paths(ids, F) * weight[:, None]).mean(axis=0)
    if method == "Stratified":
        result = np.zeros(5)
        p0 = p[0]
        conditional = p.copy()
        conditional[0] = 0
        conditional /= conditional.sum()
        cc = np.cumsum(conditional)
        cc[-1] = 1
        for k, indices in enumerate(np.array_split(np.arange(n), 3)):
            ids = np.searchsorted(cdf, u[indices])
            ids[:, :k] = 0
            ids[:, k] = np.searchsorted(cc, u[indices, k])
            result += p0**k * (1 - p0) * evaluate_paths(ids, F).mean(axis=0)
        return result
    return evaluate_paths(np.searchsorted(cdf, u), F).mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist/results.json")
    a = ap.parse_args()
    start = time.perf_counter()
    out = {
        "model": "Independent implementation of ADB brief; not official repository integration",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "targets": NAMES,
        "replicates": 16,
        "scenarios": {},
    }
    published = [
        [10.06e6, 0.04414, 0.01205, 282355, 0.000032],
        [10.06e6, 0.02716, 0.00719, 171266, 0.000004],
        [10.06e6, 0.05053, 0.01607, 385043, 0.000044],
        [11.17e6, 0.07046, 0.01322, 306286, 0.000069],
        [9.97e6, 0.04414, 0.007, 170927, 0.000032],
    ]
    for scenario, ref in zip(SCENARIOS, published):
        annual, p, F = model(scenario)
        exact = p @ F
        # Brief table is rounded. Tolerances cover displayed precision, not official full-precision parity.
        tol = np.array([10000, 1e-5, 1e-5, 5, 1e-6])
        assert np.all(abs(exact - ref) < tol), (scenario, exact, ref)
        assert abs(p.sum() - 1) < 1e-12 and np.min(p) >= 0
        # Independent capped annual convolution must agree with exp(3G).
        accum = np.zeros(100)
        accum[0] = 1
        dest = np.minimum(ST[:, None, :] + ST[None, :, :], [4, 4, 1, 1])
        idx = ((dest[:, :, 0] * 5 + dest[:, :, 1]) * 2 + dest[:, :, 2]) * 2 + dest[
            :, :, 3
        ]
        for _ in range(3):
            accum = np.bincount(
                idx.ravel(), weights=(accum[:, None] * annual).ravel(), minlength=100
            )
        assert np.max(abs(accum - p)) < 1e-12
        tts = []
        for rank in [1, 2, 3, 4, 5, 8]:
            q, info = tt(p, rank)
            info.update(
                estimate=(q @ F).tolist(), absolute_error=abs(q @ F - exact).tolist()
            )
            tts.append(info)
        assert tts[-1]["tv_distance"] < 1e-12
        samples = []
        for n in [1024, 4096, 16384]:
            for method in ["Monte Carlo", "Sobol", "Stratified", "Importance"]:
                t = time.perf_counter()
                ests = np.array(
                    [run_sampling(annual, F, method, n, 1000 + i) for i in range(16)]
                )
                samples.append(
                    {
                        "method": method,
                        "paths_per_replicate": n,
                        "annual_draws_per_replicate": n * 3,
                        "mean": ests.mean(axis=0).tolist(),
                        "rmse": np.sqrt(((ests - exact) ** 2).mean(axis=0)).tolist(),
                        "replicate_sd": ests.std(axis=0, ddof=1).tolist(),
                        "seconds_total": time.perf_counter() - t,
                    }
                )
        out["scenarios"][scenario] = {
            "exact": exact.tolist(),
            "published_rounded": ref,
            "annual": annual.tolist(),
            "term": p.tolist(),
            "payoffs": F.tolist(),
            "tensor_train": tts,
            "sampling": samples,
        }
    out["elapsed_seconds"] = time.perf_counter() - start
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(
        json.dumps(
            {
                "elapsed_seconds": out["elapsed_seconds"],
                "base": out["scenarios"]["adb-base"]["exact"],
                "checks": "5 rounded-reference checks, probability normalization, convolution parity, full-rank TT parity passed",
            }
        )
    )


if __name__ == "__main__":
    main()
