"""Analytical resource sensitivity using the existing logical resource model."""

import argparse, json
from pathlib import Path
from .quantum_resources import estimate, classical_cost


def run(countries=64, throughput=1e8):
    if countries < 2 or throughput <= 0:
        raise ValueError("Invalid inputs")
    rows = []
    for exponent in range(2, 21):
        p = 10.0**-exponent
        quantum = estimate(countries, 3 * countries, min(6, countries - 1), p)
        classical = classical_cost(
            p, 0.05, 1e-6 * countries / 64, variance_reduction=100
        )
        seconds = quantum["total_t_budget"] / throughput
        rows.append(
            {
                "p": p,
                "logical_qubits": quantum["logical_qubits_budget"],
                "T_count": quantum["total_t_budget"],
                "quantum_throughput_floor_seconds": seconds,
                "classical_IS_planning_seconds": classical["seconds"],
                "floor_beats_IS_assumption": seconds < classical["seconds"],
            }
        )
    return {
        "seed": None,
        "scope": "Analytical independent-peril budget, not a compiled cross-peril oracle",
        "assumptions": {
            "countries": countries,
            "groups_per_peril": 3 * countries,
            "relative_error": 0.05,
            "T_per_second": throughput,
            "IS_variance_reduction": 100,
            "classical_seconds_per_sample": 1e-6 * countries / 64,
            "confidence": "Existing AE failure budget and classical 95% CLT planning approximation",
        },
        "rows": rows,
        "first_passing_tail_probability": next(
            (r["p"] for r in rows if r["floor_beats_IS_assumption"]), None
        ),
        "advantage": "STOP: omits depth, QEC, input construction and exact classical comparator",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--countries", type=int, default=64)
    p.add_argument("--throughput", type=float, default=1e8)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dist/resource-crossover.json",
    )
    a = p.parse_args()
    d = run(a.countries, a.throughput)
    a.out.write_text(json.dumps(d, indent=2) + "\n")
    print(d["advantage"])
