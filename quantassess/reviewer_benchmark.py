"""Reproduce the ADB worked-example benchmark with QuantAssess's exact solvers."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .benchmark import SCENARIOS, ST, model
from .exact_network import classical_dp, solve_network


TABLE_5 = Path(__file__).resolve().parents[1] / "config/table5_reference.json"
SCOPE = "ADB challenge brief, Table 5: five synthetic three-year bond scenarios"
MARGINAL_TOLERANCE = 1e-12
METRIC_NAMES = (
    "expected_principal_loss_usd",
    "joint_attachment",
    "loss_above_80m",
    "stop_loss_above_80m_usd",
    "both_exhausted",
)
METHODS = ("annual_convolution", "exact_dp", "exact_tensor")


def capped_convolution(annual):
    """Apply the annual law for three years, preserving the caps at every step."""
    states = np.minimum(ST[:, None] + ST[None, :], (4, 4, 1, 1))
    destinations = np.ravel_multi_index(np.moveaxis(states, -1, 0), (5, 5, 2, 2))
    term = annual
    for _ in range(2):
        term = np.bincount(
            destinations.ravel(), weights=np.outer(term, annual).ravel(), minlength=len(ST)
        )
    return term


def country_marginals(law):
    """Each marginal retains the country's joint earthquake and rain payout law."""
    joint = law.reshape(5, 5, 2, 2)
    return joint.sum(axis=(1, 3)), joint.sum(axis=(0, 2))


def compare(value, reference, tolerance):
    value = float(value)
    reference = float(reference)
    tolerance = float(tolerance)
    error = abs(value - reference)
    return {
        "value": value if np.isfinite(value) else None,
        "absolute_error": error if np.isfinite(error) else None,
        "absolute_tolerance": tolerance,
        "within_tolerance": bool(error <= tolerance),
    }


def law_check(left, right):
    return compare(np.max(np.abs(left - right)), 0, MARGINAL_TOLERANCE)


def independence_control(base, independent_term, rows):
    annual, term, payoffs = base
    kgz, tjk = country_marginals(annual)
    control_annual = (kgz[:, None, :, None] * tjk[None, :, None, :]).ravel()
    control_term = capped_convolution(control_annual)
    checks = {
        "annual_country_marginals": [
            law_check(original, changed)
            for original, changed in zip(country_marginals(annual), country_marginals(control_annual))
        ],
        "term_country_marginals": [
            law_check(original, changed)
            for original, changed in zip(country_marginals(term), country_marginals(control_term))
        ],
        "matches_independent_scenario_term_law": [law_check(control_term, independent_term)],
    }
    metrics = []
    for row, value in zip(rows, control_term @ payoffs):
        exact = compare(value, row["exact_reference"], row["exact_absolute_tolerance"])
        rounded = compare(value, row["rounded_table_5"], row["rounding_half_unit"])
        metrics.append(
            {
                "metric": row["metric"],
                "base_value": row["exact_reference"],
                "control_value": float(value),
                "base_over_control": row["exact_reference"] / value if value > 0 else None,
                "behaves_as_expected": (
                    exact["within_tolerance"] and rounded["within_tolerance"]
                    if row["metric"] == "expected_principal_loss_usd"
                    else value < row["exact_reference"]
                    and not exact["within_tolerance"]
                    and not rounded["within_tolerance"]
                ),
                "against_exact_base": exact,
                "against_rounded_base": rounded,
            }
        )
    passed = all(check["within_tolerance"] for group in checks.values() for check in group)
    return {
        "status": "PASS" if passed and all(row["behaves_as_expected"] for row in metrics) else "FAIL",
        "description": "Replace the adb-base annual country joint law by the product of its country marginals.",
        "checks": checks,
        "metrics": metrics,
    }


def run():
    table_bytes = TABLE_5.read_bytes()
    table = json.loads(table_bytes)
    if table["target_order"] != list(METRIC_NAMES) or set(table["values"]) != set(SCENARIOS):
        raise ValueError("Table 5 fixture does not match the benchmark metric and scenario list")

    models = {scenario: model(scenario) for scenario in SCENARIOS}
    cases = {}
    for scenario, (annual, term, payoffs) in models.items():
        convolved = capped_convolution(annual)
        dp, dp_info = classical_dp(scenario=scenario)
        tensor, tensor_info = solve_network(scenario=scenario)
        diagnostics = {
            "convolution_term_law": law_check(convolved, term),
            "dp_histogram_mass": compare(dp_info["histogram_mass"], 1, MARGINAL_TOLERANCE),
            "dp_histogram_negative_mass": compare(
                dp_info["histogram_negative_mass"], 0, MARGINAL_TOLERANCE
            ),
            "tensor_histogram_mass": compare(tensor_info["histogram_mass"], 1, MARGINAL_TOLERANCE),
            "tensor_histogram_negative_mass": compare(
                tensor_info["histogram_negative_mass"], 0, MARGINAL_TOLERANCE
            ),
        }
        rows = []
        for metric, printed, half_unit, exact, conv, dp_value, tensor_value in zip(
            METRIC_NAMES,
            table["values"][scenario],
            table["rounding_half_units"],
            term @ payoffs,
            convolved @ payoffs,
            dp,
            tensor,
            strict=True,
        ):
            tolerance = 1e-6 if metric.endswith("_usd") else 1e-12
            checks = {}
            for method, value in zip(METHODS, (conv, dp_value, tensor_value), strict=True):
                checks[method] = {
                    "against_exact": compare(value, exact, tolerance),
                    "against_table_5": compare(value, printed, half_unit),
                }
            rows.append(
                {
                    "metric": metric,
                    "exact_reference": float(exact),
                    "exact_absolute_tolerance": tolerance,
                    "rounded_table_5": printed,
                    "rounding_half_unit": half_unit,
                    "exact_reference_against_table_5": compare(exact, printed, half_unit),
                    "methods": checks,
                }
            )
        cases[scenario] = {"metrics": rows, "diagnostics": diagnostics}

    rows = [row for case in cases.values() for row in case["metrics"]]
    control = independence_control(
        models["adb-base"], models["adb-independent"][1], cases["adb-base"]["metrics"]
    )
    reference_passes = sum(
        row["exact_reference_against_table_5"]["within_tolerance"] for row in rows
    )
    exact_passes = sum(
        checks["against_exact"]["within_tolerance"]
        for row in rows
        for checks in row["methods"].values()
    )
    rounded_passes = sum(
        checks["against_table_5"]["within_tolerance"]
        for row in rows
        for checks in row["methods"].values()
    )
    method_comparisons = len(rows) * len(METHODS)
    diagnostics_passed = all(
        check["within_tolerance"] for case in cases.values() for check in case["diagnostics"].values()
    )
    passed = (
        reference_passes == len(rows)
        and exact_passes == rounded_passes == method_comparisons
        and diagnostics_passed
        and control["status"] == "PASS"
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "scope": SCOPE,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "reference": {
            "printed_page": table["page"],
            "brief_sha256": table["source_sha256"],
            "table_5_fixture_sha256": hashlib.sha256(table_bytes).hexdigest(),
        },
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("benchmark.py", "exact_network.py", "tensor_engine.py", "reviewer_benchmark.py")
        },
        "summary": {
            "scenarios": len(cases),
            "metric_cells": len(rows),
            "reference_table_5_passes": reference_passes,
            "method_comparisons_per_reference": method_comparisons,
            "exact_method_passes": exact_passes,
            "table_5_method_passes": rounded_passes,
            "law_diagnostics_passed": diagnostics_passed,
        },
        "cases": cases,
        "independence_control": control,
    }


def number(value):
    return "invalid" if value is None else f"{value:.12g}"


def markdown(report):
    summary = report["summary"]
    control = report["independence_control"]
    count = summary["method_comparisons_per_reference"]
    lines = [
        "# QuantAssess reviewer benchmark",
        "",
        f"**{report['status']}** · {report['scope']}",
        "",
        f"- Exact reference vs. printed Table 5 — {summary['reference_table_5_passes']}/{summary['metric_cells']} metric cells.",
        f"- Three solver paths vs. the exact reference — {summary['exact_method_passes']}/{count} comparisons.",
        f"- Three solver paths vs. printed Table 5 — {summary['table_5_method_passes']}/{count} comparisons.",
        f"- Term-law and histogram diagnostics — {'PASS' if summary['law_diagnostics_passed'] else 'FAIL'}.",
        f"- Country-independence negative control — {control['status']}.",
        "",
        "The three solver paths each evaluate the same five metrics per scenario. "
        "The exact reference uses the continuous-time term law. "
        "See benchmark.json for full precision, tolerances and per-method verdicts.",
        "",
        f"Reference brief SHA-256 `{report['reference']['brief_sha256']}`.",
        f"Table 5 fixture SHA-256 `{report['reference']['table_5_fixture_sha256']}`.",
        "",
        "| Scenario | Metric | Printed Table 5 | Exact reference | Annual convolution | Exact DP | Exact tensor |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario, case in report["cases"].items():
        for row in case["metrics"]:
            values = [row["rounded_table_5"], row["exact_reference"]]
            values.extend(row["methods"][m]["against_exact"]["value"] for m in METHODS)
            lines.append(f"| {scenario} | {row['metric']} | " + " | ".join(map(number, values)) + " |")
    lines.extend(
        [
            "",
            "## Country-independence negative control",
            "",
            control["description"],
            "",
            "| Metric | Exact base | Independence control | Base / control | Base-case parity |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in control["metrics"]:
        verdict = "Accepted" if row["against_exact_base"]["within_tolerance"] else "Rejected"
        values = [row["base_value"], row["control_value"], row["base_over_control"]]
        lines.append(f"| {row['metric']} | " + " | ".join(map(number, values)) + f" | {verdict} |")
    lines.extend(
        [
            "",
            "The control passes when both country marginals and expected loss agree, "
            "the term law matches the independent scenario, and all four joint-tail metrics fall "
            "below the base and are rejected by both reference gates.",
            "",
            "Scope covers classical CPU reproduction of the five bond scenarios in the challenge brief. "
            "The organizer's annual event-loss-table cases, quantum hardware and quantum advantage are outside this benchmark.",
            "",
        ]
    )
    lines.extend(
        f"- `{name}` SHA-256 `{digest}`" for name, digest in report["source_sha256"].items()
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("review-output/joint-loss-benchmark"))
    args = parser.parse_args()

    report = run()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rendered = markdown(report)
    (args.out / "benchmark.md").write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
