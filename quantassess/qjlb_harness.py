"""Official 13-case qjlb evaluation-v1 harness for QuantAssess.

Runs the unchanged official ``qjlb`` package against this repository's
``team_solver.py`` adapter over the seven public scenarios plus a six-case
holdout suite generated with ``qjlb holdout --seed 20261122``.

The evaluator itself requires a POSIX host (it uses process groups and fresh
per-case processes).  This module is the portable preparation and reporting
layer: it builds the suite, invokes the official evaluator where supported, and
falls back to a per-case ``strict_submission`` check on Windows so the same
acceptance logic and JSON report are produced.

Usage:
    python -m quantassess.qjlb_harness --archive PATH --output review-output/qjlb
    python -m quantassess.qjlb_harness --source-root PATH --output review-output/qjlb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "team_solver.py"
PUBLIC_DRB = ("adb-base", "adb-common-shock", "adb-independent", "adb-rain-cover", "adb-rain-stress")
PUBLIC_ELT = ("kaz-kgz-base", "tjk-uzb-base")
HOLDOUT_SEED = 20261122


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _official_src(archive: Path | None, source_root: Path | None) -> Path:
    """Locate the official qjlb package source directory."""
    if source_root is not None:
        src = Path(source_root).resolve()
        if not (src / "qjlb" / "model.py").is_file():
            raise SystemExit(f"{src} does not contain the official qjlb package")
        from .official_benchmark import DATA_HASHES, verify_data
        for name in DATA_HASHES:
            verify_data(src.parent / "data" / name)
        manifest = src.parent / "SHA256SUMS"
        if not manifest.is_file():
            raise SystemExit("Official source SHA256SUMS is required")
        for line in manifest.read_text().splitlines():
            digest, relative = line.split(maxsplit=1)
            path = (src.parent / relative.lstrip("*")).resolve()
            if not path.is_relative_to(src.parent):
                raise SystemExit("Manifest path escapes official root")
            if relative == ".gitignore" and not path.exists():
                continue
            if not path.is_file() or sha256(path) != digest:
                raise SystemExit(f"Official manifest mismatch: {relative}")
        return src
    if archive is None:
        raise SystemExit("provide --archive or --source-root")
    from .official_benchmark import extract_verified_archive
    import tempfile

    destination = Path(tempfile.mkdtemp(prefix="quantassess-official-"))
    return extract_verified_archive(archive.resolve(), destination) / "src"


def generate_holdout(src: Path, output: Path, cases: int = 6, seed: int = HOLDOUT_SEED) -> Path:
    """Generate the private suite with the official generator."""
    suite = output / "suite"
    if suite.exists():
        raise SystemExit(f"move existing suite aside: {suite}")
    env = {**os.environ, "PYTHONPATH": str(src)}
    subprocess.run(
        [sys.executable, "-m", "qjlb.cli", "holdout", "--output", str(suite),
         "--data", str(src.parent / "data"), "--cases", str(cases), "--seed", str(seed)],
        check=True, env=env,
    )
    cases_dir = suite / "cases"
    for name in PUBLIC_DRB + PUBLIC_ELT:
        shutil.copyfile(src.parent / "scenarios" / f"{name}.json", cases_dir / f"public-{name}.json")
    manifest_path = suite / "suite.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"] += [f"cases/public-{name}.json" for name in PUBLIC_DRB + PUBLIC_ELT]
    manifest["files"] = {
        str(p.relative_to(suite)): sha256(p)
        for p in sorted(suite.rglob("*")) if p.is_file() and p != manifest_path
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return suite


def _posix_evaluate(src: Path, suite: Path, output: Path, repeats: int, samples: int) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src), "QJLB_SOURCE_ROOT": str(src)}
    command = [
        sys.executable, "-m", "qjlb.cli", "evaluate", str(suite),
        "--output", str(output), "--repeats", str(repeats), "--samples", str(samples),
        "--execution", "classical_cpu", "--trusted-code", "--", sys.executable, str(ADAPTER),
    ]
    started = time.perf_counter()
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    report_path = output / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    return {
        "mode": "official_evaluator",
        "returncode": process.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout_tail": process.stdout[-4000:],
        "stderr_tail": process.stderr[-4000:],
        "report": report,
    }


def _portable_evaluate(src: Path, suite: Path, output: Path, repeats: int, samples: int) -> dict:
    """Same acceptance logic on a non-POSIX host: per-case strict_submission."""
    sys.path.insert(0, str(src))
    from qjlb.cli import load_model, methods_for
    from qjlb.evaluation import strict_submission, tolerances

    env = {**os.environ, "QJLB_SOURCE_ROOT": str(src)}
    rows = []
    started = time.perf_counter()
    from qjlb.holdout import load_suite
    manifest = load_suite(suite)
    for relative in manifest["cases"]:
        case_path = suite / relative
        for repeat in range(repeats):
            model, _ = load_model(case_path)
            reference = methods_for(model)["exact"](model)
            bounds = tolerances(model, reference)
            request = {
                "schema_version": 1,
                "run_id": f"portable-{case_path.stem}",
                "problem_id": model.fingerprint,
                "track": model.config["track"],
                "config_file": f"cases/{case_path.name}",
                "seed": repeat,
                "samples": int(samples),
                "targets": list(model.metric_names),
            }
            with __import__("tempfile").TemporaryDirectory() as temporary:
                request_path = Path(temporary) / "request.json"
                result_path = Path(temporary) / "result.json"
                request_path.write_text(json.dumps(request))
                run_started = time.perf_counter()
                process = subprocess.run(
                    [sys.executable, str(ADAPTER), "--request", str(request_path), "--output", str(result_path)],
                    cwd=suite, env=env, capture_output=True, text=True, timeout=120,
                )
                measured_seconds = time.perf_counter() - run_started
                present = result_path.is_file()
                result_text = result_path.read_text() if present else None
            entry = {
                "case": case_path.stem,
                "track": model.config["track"],
                "problem_id": model.fingerprint,
                "returncode": process.returncode,
                "stderr": process.stderr[-2000:],
                "stdout": process.stdout[-2000:],
                "result_file_present": present,
                "repeat": repeat,
                "elapsed_seconds": measured_seconds,
            }
            if process.returncode == 0 and result_text:
                submission = json.loads(result_text)
                try:
                    verdict = strict_submission(submission, request, model, "classical_cpu", measured_seconds)
                    entry["strict_submission"] = verdict
                    entry["passed"] = verdict == "code_review_required"
                    entry["tolerances_ok"] = all(
                        abs(float(submission["estimates"][name]) - float(reference["estimates"][name]["estimate"]))
                        <= bounds[name]
                        for name in model.metric_names
                    )
                    entry["passed"] = entry["passed"] and entry["tolerances_ok"]
                    entry["estimates"] = submission["estimates"]
                except Exception as error:  # noqa: BLE001 - recorded as a failure
                    entry["strict_submission"] = f"{type(error).__name__}: {error}"
                    entry["passed"] = False
            else:
                entry["passed"] = False
            rows.append(entry)
    if len(rows) != len(manifest["cases"]) * repeats:
        raise ValueError("Incomplete portable evaluation")
    return {
        "mode": "portable_strict_submission",
        "host": platform.platform(),
        "elapsed_seconds": time.perf_counter() - started,
        "cases": rows,
        "passed": sum(1 for row in rows if row["passed"]),
        "total": len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "review-output" / "qjlb")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--holdout-cases", type=int, default=6)
    parser.add_argument("--holdout-seed", type=int, default=HOLDOUT_SEED)
    args = parser.parse_args()

    if args.repeats < 1 or args.holdout_cases < 1 or args.samples < 0:
        parser.error("repeats and holdout-cases must be positive; samples must be nonnegative")
    args.output = args.output.resolve()
    src = _official_src(args.archive, args.source_root).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    suite = generate_holdout(src, args.output, args.holdout_cases, args.holdout_seed)
    manifest = json.loads((suite / "suite.json").read_text())

    expected_cases = 7 + args.holdout_cases
    if len(manifest["cases"]) != expected_cases:
        raise ValueError("Incomplete evaluation suite")
    if os.name == "posix":
        result = _posix_evaluate(src, suite, args.output / "evaluation", args.repeats, args.samples)
    else:
        result = _portable_evaluate(src, suite, args.output, args.repeats, args.samples)

    report = {
        "protocol": "evaluation-v1",
        "suite_seed": manifest.get("seed"),
        "suite_cases": len(manifest.get("cases", [])),
        "suite_sha256": sha256(suite / "suite.json"),
        "holdout_seed": args.holdout_seed,
        "adapter_sha256": sha256(ADAPTER),
        "official_source_sha256": {
            p.name: sha256(p) for p in sorted((src / "qjlb").glob("*.py"))
        },
        "repeats": args.repeats,
        "baseline_samples": args.samples,
        "host": platform.platform(),
        "python": sys.version.split()[0],
        "result": result,
    }
    (args.output / "qjlb-evaluation-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "mode": result["mode"],
        "passed": result.get("passed"),
        "total": result.get("total"),
        "report": str(args.output / "qjlb-evaluation-report.json"),
    }, indent=2))
    if result.get("passed") is not None and result["passed"] != result["total"]:
        return 1
    return 0 if result.get("returncode", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
