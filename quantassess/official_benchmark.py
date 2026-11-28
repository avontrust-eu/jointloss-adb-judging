"""Run QuantAssess against the pinned public ADB benchmark archive."""

import hashlib
import json
import math
import time
from pathlib import Path

EXECUTIONS = ("classical_cpu", "quantum_simulator", "quantum_hardware", "hybrid")

ARCHIVE_SHA256 = "89d4139f809c316294b6115f115724b2af2304cba1992774e2d5086e49f7c79b"
ARCHIVE_ROOT = "adb-challenge-quantum-joint-loss-scenario-public-main"
DRB_CASES = (
    "adb-base", "adb-common-shock", "adb-independent", "adb-rain-cover", "adb-rain-stress",
)
ELT_CASES = ("kaz-kgz-base", "tjk-uzb-base")
DRB_CONFIG_HASHES = dict(zip(
    (
        "91e4ca8e0ac73beb504b8a13bc80d5668c1f3005637d6e867bdc7bc31bfd1eb8",
        "02eef9574f7193d66623dd8187d2c3224752dba0be8f12c83ef5c68eb704039a",
        "7c00787e47e69a7dd62a175b08cf7005b8d8d7bd7460068ceeab366d0113dd50",
        "4e90443ebebb8aa7ee321f29ff7ab741fef810a3ddc69597769488387bcddaf1",
        "63126a131cbb9e250f3ade8fca9dd41af8930c4c64c82d9291d4f1fde608c735",
    ),
    DRB_CASES,
    strict=True,
))
DATA_HASHES = {
    "adb_terms.json": "50bdb628d0a67d14966d16bda35b4ab9d6b2fc473bdec42c9a664db10cc2b69b",
    "seismic.npz": "ec8a93254dc4d9471792941022941d6ed5d76ab80e8950c21624393743a4bd25",
    "flood.npz": "a843078285068838db0a7b83ba96aaecebceb4e69ba9774b99395a6e216bbaa1",
    "audit.json": "11c3931d374b53a7091a88dcea5184660ffe13bf159146f5327bcaaee9690cb8",
}
ADAPTER = Path(__file__).resolve().parents[1] / "team_solver.py"
DRB_TARGETS = (
    "term_expected_principal_loss_usd",
    "term_joint_attachment_probability",
    "term_portfolio_loss_exceedance_probability",
    "term_portfolio_stop_loss_usd",
    "term_both_bonds_exhausted_probability",
)
ELT_TARGETS = (
    "annual_economic_loss_usd",
    "annual_layer_payment_usd",
    "joint_layer_exceedance_rate_per_year",
    "portfolio_layer_exceedance_rate_per_year",
    "annual_layer_stop_loss_usd",
)


def extract_verified_archive(archive, destination):
    from zipfile import ZipFile

    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Official archive SHA-256 mismatch")
        source.seek(0)
        with ZipFile(source) as bundle:
            bundle.extractall(destination)
    return destination / ARCHIVE_ROOT


def validate_request(request, root):
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    if type(request.get("schema_version")) is not int or request["schema_version"] != 1:
        raise ValueError("Unsupported request schema_version")
    run_id = request.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Invalid run_id")
    problem_id = request.get("problem_id")
    if not isinstance(problem_id, str) or len(problem_id) != 64 \
            or any(c not in "0123456789abcdef" for c in problem_id):
        raise ValueError("Invalid problem_id")
    track = request.get("track")
    if track not in ("adb_drb", "worldbank_elt"):
        raise ValueError("Invalid track")
    targets = DRB_TARGETS if track == "adb_drb" else ELT_TARGETS
    if request.get("targets") != list(targets):
        raise ValueError("Invalid targets or metric order")
    for field in ("seed", "samples"):
        value = request.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {field}")
    relative = request.get("config_file")
    if not isinstance(relative, str) or not relative:
        raise ValueError("Invalid config_file")
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or ".." in path.parts or root not in resolved.parents:
        raise ValueError("config_file must stay inside the working directory")
    if not resolved.is_file():
        raise ValueError("config_file does not exist")
    return resolved


def annual_elt(config, directory):
    """Sum annual event rates times the event loss and layer payoff functions."""
    import numpy as np

    countries = config["countries"]
    limits = np.asarray(config["limit_usd"], dtype=float)
    attachments = np.asarray(config["attachment_usd"], dtype=float)
    exhaustions = np.asarray(config["exhaustion_usd"], dtype=float)
    threshold = float(config["portfolio_threshold_usd"])
    values = np.zeros(len(ELT_TARGETS))
    event_count = 0
    for peril, attachment, exhaustion in zip(
        config["peril_order"], attachments, exhaustions, strict=True
    ):
        if peril not in ("seismic", "flood") or np.any(exhaustion <= attachment):
            raise ValueError("Invalid ELT peril or layer terms")
        with np.load(directory / f"{peril}.npz", allow_pickle=False) as data:
            order = data["countries"].tolist()
            losses = data["loss_usd"][:, [order.index(country) for country in countries]]
            rates = data["annual_rate"]
        paid = limits * np.clip((losses - attachment) / (exhaustion - attachment), 0, 1)
        total = paid.sum(axis=1)
        values += (
            rates @ losses.sum(axis=1),
            rates @ total,
            rates[np.all(paid > 0, axis=1)].sum(),
            rates[total > threshold].sum(),
            rates @ np.maximum(total - threshold, 0),
        )
        event_count += rates.size
    return values, event_count


def _finite_number(value, name, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{name} must be {'nonnegative ' if nonnegative else ''}finite")
    return float(value)


def check_submission(submission, problem_id, metric_names):
    """Local stand-in for ``qjlb.validation.check_submission``.

    The official validator does ``from .model import ELT_METRICS``, and
    ``qjlb.model`` pulls in ``scipy.stats`` (~0.8 s of a fresh process). The
    invariants enforced here are the same; the official package is still used by
    the test suite and the parity runs, so this stays a mirror, not a replacement.
    """
    if not isinstance(submission, dict):
        raise ValueError("results must be a JSON object")
    if submission.get("problem_id") != problem_id:
        raise ValueError("problem_id does not match the selected configuration and data")
    if not isinstance(submission.get("method"), str) or not submission["method"].strip():
        raise ValueError("method must be a nonempty name")
    if (not isinstance(submission.get("execution"), str)
            or submission["execution"] not in EXECUTIONS):
        raise ValueError(
            "execution must be classical_cpu, quantum_simulator, quantum_hardware or hybrid"
        )
    estimates = submission.get("estimates")
    if not isinstance(estimates, dict) or set(estimates) != set(metric_names):
        raise ValueError("estimates must contain exactly the target names for this scenario")
    for name, value in estimates.items():
        _finite_number(value, name)
    intervals = submission.get("intervals", {})
    if not isinstance(intervals, dict) or set(intervals) - set(metric_names):
        raise ValueError("intervals must map known target names to [lower, upper]")
    for name, interval in intervals.items():
        if interval is None:
            continue
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(f"{name}: interval must be [lower, upper] or null")
        lo, hi = [_finite_number(x, f"{name} interval") for x in interval]
        if lo > hi:
            raise ValueError(f"{name}: interval lower bound exceeds upper bound")
    resources = submission.get("resources")
    required = {"elapsed_seconds", "preparation_seconds", "shots", "qubits"}
    if not isinstance(resources, dict) or not required <= set(resources):
        raise ValueError(
            "resources must include elapsed_seconds, preparation_seconds, shots and qubits"
        )
    for name in required:
        value = resources[name]
        if value is None:
            continue
        _finite_number(value, name, nonnegative=True)
        if name in ("shots", "qubits") and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer or null")
    elapsed, preparation = resources["elapsed_seconds"], resources["preparation_seconds"]
    if elapsed is not None and preparation is not None and preparation > elapsed:
        raise ValueError("preparation_seconds cannot exceed elapsed_seconds")
    try:
        json.dumps(submission, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("results must contain only valid finite JSON values") from error
    return submission


def verify_data(path):
    """Return the file's SHA-256, or raise if it differs from the official value."""
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != DATA_HASHES[path.name]:
        raise ValueError(f"{path.name}: SHA-256 mismatch")
    return actual


def _sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def qjlb_fingerprint(config_path, data_sha256=None):
    """Recompute the official model fingerprint without importing qjlb.

    ``qjlb.model`` pulls in scipy.stats (~0.8 s of every fresh process), so the
    solver cannot call ``load_model`` just to check an identity. The fingerprint is
    a pure function of the configuration file and the dataset hashes, so it is
    reproduced here exactly as ``BondModel``/``ELTModel`` build it:

        sha256(json.dumps({"definition_version", "config", "data_sha256"},
                          sort_keys=True, separators=(",", ":"), allow_nan=False))

    ``data_sha256`` may be supplied when the caller has already verified (and
    therefore hashed) the datasets -- the World Bank catalogue holds two 19 MB
    arrays, so hashing them twice would show up in the measured runtime.

    Verified equal to ``model.fingerprint`` for every scenario, generated holdout
    case and sensitivity configuration tested.
    """
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    track = config.get("track")
    data_dir = config_path.parent.parent / "data"
    if track == "adb_drb":
        version = "adb-quarter-step-principal-v1"
        hashes = {"adb_terms": None} if data_sha256 is None else dict(data_sha256)
    elif track == "worldbank_elt":
        version = ("elt-mean-loss-v1" if len(config["countries"]) == 2
                   else "elt-all-country-v1")
        hashes = {peril: None for peril in ("seismic", "flood")} \
            if data_sha256 is None else dict(data_sha256)
    else:
        raise ValueError(f"unsupported track: {track!r}")
    if data_sha256 is None:
        hashes = {name: _sha256(data_dir / f"{name}.npz" if track == "worldbank_elt"
                                else data_dir / "adb_terms.json")
                  for name in hashes}
    raw = json.dumps(
        {"definition_version": version, "config": config, "data_sha256": hashes},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def solve_request(request, root):
    started = time.perf_counter()
    config_path = validate_request(request, root)
    track = request["track"]
    names = ("adb_terms.json",) if track == "adb_drb" else ("seismic.npz", "flood.npz", "audit.json")
    data_sha256 = {}
    for name in names:
        digest = verify_data(config_path.parent.parent / "data" / name)
        if name != "audit.json":          # the ELT fingerprint hashes the two catalogues only
            key = "adb_terms" if track == "adb_drb" else name[: -len(".npz")]
            data_sha256[key] = digest
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("track") != track:
        raise ValueError("Request track does not match the configuration")
    # Recompute the official fingerprint from the configuration and dataset hashes.
    # Copying request["problem_id"] into the response would make this check vacuous;
    # the value must be re-derived from the inputs it claims to identify.
    expected_fingerprint = qjlb_fingerprint(config_path, data_sha256)
    if request["problem_id"] != expected_fingerprint:
        raise ValueError("Request problem_id does not match the loaded model")
    preparation_seconds = time.perf_counter() - started

    if track == "adb_drb":
        from . import pure_drb

        # Numpy/scipy-free: same capped-annual-convolution model as
        # general_config.config_targets, validated to <=1.3e-15 on the public
        # scenarios and 400 random configurations.
        values = pure_drb.config_targets(config, config_path.parent.parent / "data" / "adb_terms.json")
        model_evaluations = pure_drb.N
    else:
        values, model_evaluations = annual_elt(config, config_path.parent.parent / "data")

    values = [float(v) for v in values]
    if not all(math.isfinite(v) for v in values) or any(v < 0 for v in values):
        raise ValueError("Solver returned invalid metrics")
    estimates = dict(zip(request["targets"], map(float, values), strict=True))
    result = {
        "problem_id": expected_fingerprint,
        "method": "quantassess_exact_classical",
        "execution": "classical_cpu",
        "estimates": estimates,
        "intervals": {name: [value, value] for name, value in estimates.items()},
        "resources": {
            "elapsed_seconds": time.perf_counter() - started,
            "preparation_seconds": preparation_seconds,
            "model_evaluations": model_evaluations,
            "qubits": 0,
            "shots": 0,
        },
        **{key: request[key] for key in ("run_id", "seed", "track", "targets")},
    }
    check_submission(result, request["problem_id"], request["targets"])
    return result


def run(root):
    import os
    import subprocess
    import sys
    import tempfile

    from qjlb.cli import load_model, methods_for
    from qjlb.evaluation import strict_submission, tolerances

    relative_config = {name: f"scenarios/{name}.json" for name in DRB_CASES + ELT_CASES}
    cases = {}
    for name, config in relative_config.items():
        model, _ = load_model(root / config)
        request = {
            "schema_version": 1,
            "run_id": name,
            "problem_id": model.fingerprint,
            "track": model.config["track"],
            "config_file": config,
            "seed": 0,
            "samples": 8192,
            "targets": list(model.metric_names),
        }
        with tempfile.TemporaryDirectory(prefix="quantassess-request-") as temporary:
            request_path = Path(temporary) / "request.json"
            result_path = Path(temporary) / "result.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            started = time.perf_counter()
            subprocess.run(
                [sys.executable, str(ADAPTER), "--request", str(request_path),
                 "--output", str(result_path)],
                cwd=root,
                env={**os.environ, "QJLB_SOURCE_ROOT": str(root / "src")},
                timeout=60,
                check=True,
            )
            wall = time.perf_counter() - started
            submission = json.loads(result_path.read_text(encoding="utf-8"))
        checker = strict_submission(submission, request, model, "classical_cpu", wall)
        if checker != "code_review_required":
            raise ValueError(f"{name}: unexpected checker status {checker!r}")
        reference = methods_for(model)["exact"](model, 0, 0)
        tolerance = tolerances(model, reference)
        metrics = {}
        for target, value in submission["estimates"].items():
            exact = float(reference["estimates"][target]["estimate"])
            limit = float(tolerance[target])
            metrics[target] = {
                "value": value,
                "reference": exact,
                "tolerance": limit,
                "pass": abs(value - exact) <= limit,
            }
        cases[name] = {"submission": submission, "checker": checker, "metrics": metrics}
    matched_cases = sum(all(row["pass"] for row in case["metrics"].values()) for case in cases.values())
    matched_metrics = sum(row["pass"] for case in cases.values() for row in case["metrics"].values())
    return {
        "archive_sha256": ARCHIVE_SHA256,
        "cases_passed": matched_cases,
        "cases_total": len(cases),
        "metrics_passed": matched_metrics,
        "metrics_total": sum(len(case["metrics"]) for case in cases.values()),
        "cases": cases,
    }



def write_evaluation_table(report, destination):
    """Render the existing qjlb-checked result fields without a second schema."""
    import csv

    fields = ("case", "target", "estimate", "reference", "absolute_error",
              "tolerance", "pass", "checker")
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, case in report["cases"].items():
            for target, metric in case["metrics"].items():
                writer.writerow({
                    "case": name, "target": target, "estimate": metric["value"],
                    "reference": metric["reference"],
                    "absolute_error": abs(metric["value"] - metric["reference"]),
                    "tolerance": metric["tolerance"], "pass": metric["pass"],
                    "checker": case["checker"],
                })

def main():
    import argparse
    import sys
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("review-output/official-benchmark.json"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="quantassess-official-") as temporary:
        root = extract_verified_archive(args.archive, Path(temporary))
        sys.path.insert(0, str(root / "src"))
        try:
            report = run(root)
        finally:
            sys.path.pop(0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_evaluation_table(report, args.out.with_suffix(".csv"))
    print(f'{report["cases_passed"]}/{report["cases_total"]} cases, '
          f'{report["metrics_passed"]}/{report["metrics_total"]} metrics. Report: {args.out}')
    return int(report["metrics_passed"] != report["metrics_total"])


if __name__ == "__main__":
    raise SystemExit(main())
