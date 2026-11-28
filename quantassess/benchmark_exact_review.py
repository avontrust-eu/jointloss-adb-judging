"""Repeated exact DP/network comparison with separate setup and inference."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import json, platform, time, statistics
from pathlib import Path
import numpy as np
from .tensor_engine import inputs, contract_targets
from .exact_network import classical_dp_from_inputs, build_network

SEED = 20261112


def run():
    rng = np.random.default_rng(SEED)
    records = []
    for n, topology in [(2, "global"), (2, "adjacent"), (8, "global"), (8, "adjacent")]:
        runs = {"DP": [], "network": []}
        reference = None
        for repeat in range(7):
            for method in rng.permutation(["DP", "network"]):
                start = time.perf_counter()
                eq, ev, rain, rv = inputs(n, topology=topology)
                setup = time.perf_counter() - start
                start = time.perf_counter()
                if method == "DP":
                    values, _ = classical_dp_from_inputs(
                        eq, ev, rain, rv, topology=topology
                    )
                else:
                    E, _ = build_network(eq, ev)
                    R, _ = build_network(rain, rv)
                    values, _ = contract_targets(E, R)
                inference = time.perf_counter() - start
                if reference is None:
                    reference = values
                np.testing.assert_allclose(values, reference, rtol=1e-10, atol=1e-7)
                runs[method].append(
                    {
                        "repeat": repeat,
                        "setup_seconds": setup,
                        "inference_seconds": inference,
                        "total_seconds": setup + inference,
                    }
                )
        records.append(
            {
                "countries": n,
                "topology": topology,
                "targets": reference.tolist(),
                "methods": {
                    method: {
                        "runs": v,
                        "median_setup_seconds": statistics.median(
                            r["setup_seconds"] for r in v
                        ),
                        "median_inference_seconds": statistics.median(
                            r["inference_seconds"] for r in v
                        ),
                        "median_total_seconds": statistics.median(
                            r["total_seconds"] for r in v
                        ),
                        "min_total_seconds": min(r["total_seconds"] for r in v),
                        "max_total_seconds": max(r["total_seconds"] for r in v),
                    }
                    for method, v in runs.items()
                },
            }
        )
    result = {
        "seed": SEED,
        "scope": "Exact five-target fixed-base comparison; imports and equality checks excluded",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "threads": 1,
        },
        "repetitions": 7,
        "cases": records,
    }
    (Path(__file__).resolve().parents[1] / "dist/data/exact-review-timings.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    run()
