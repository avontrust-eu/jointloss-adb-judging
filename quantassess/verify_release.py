"""One-command reproducibility and decision-gate runner; no external writes.
Default verifies the classical references and live ideal quantum circuit against
saved measurements, builds native code and runs tests. --rerun-quantum executes
fresh seeded simulator/synthesis runs into --out, preserving frozen evidence.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse, json, time, sys, hashlib, subprocess, platform, importlib.metadata
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def evaluate_gates(metrics, thresholds, tests_ok, dependencies_ok):
    gates = {
        k: {
            "value": float(metrics[k]),
            "limit": float(v),
            "pass": bool(np.isfinite(metrics[k]) and metrics[k] <= v),
        }
        for k, v in thresholds.items()
    }
    ready = bool(
        tests_ok and dependencies_ok and all(g["pass"] for g in gates.values())
    )
    return {
        "numerical_gates": gates,
        "tests_pass": tests_ok,
        "dependencies_match": dependencies_ok,
        "component_decision": (
            "CONTINUE_BOUNDED_RESEARCH" if ready else "STOP_OR_REPAIR"
        ),
        "specialist_review": "PENDING",
        "full_model_quantum_claim": "BLOCKED_NO_COHERENT_ANNUAL_TERM_ORACLE",
        "quantum_advantage_claim": "STOP_NO_MATCHED_END_TO_END_EVIDENCE",
    }


def verify(
    out,
    rerun_quantum=False,
    check_manifest=False,
    portable=False,
    rerun_eqrain=False,
    rerun_v11=False,
    rerun_calibration=False,
    strict_lock=False,
):
    if portable:
        os.environ["QUANTASSESS_FORCE_NUMPY"] = "1"
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    if rerun_eqrain:
        from .eqrain_rebuild import run as run_eqrain

        rebuilt = run_eqrain(out / "eqrain-rebuild")
        if rebuilt["gate"] != "PASS_COMPONENT_ONLY":
            raise RuntimeError("EQ/rain rebuild failed")
    if rerun_v11:
        for stage in ["term", "synthesis", "noise"]:
            try:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m", "quantassess.eqrain_v11",
                        "--stage",
                        stage,
                        "--out",
                        str(out / "v11"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
            except subprocess.TimeoutExpired as exc:
                (out / f"v11-{stage}-timeout.json").write_text(
                    json.dumps(
                        {
                            "stage": stage,
                            "seed": 20261108,
                            "status": "TIMEOUT",
                            "limit_seconds": 1800,
                        }
                    )
                )
                (out / f"v11-{stage}.log").write_text(
                    str(exc.stdout or "") + str(exc.stderr or "")
                )
                raise
            (out / f"v11-{stage}.log").write_text(process.stdout + process.stderr)
            if process.returncode:
                raise RuntimeError(f"v11 {stage} execution failed; inspect log")
    if rerun_v11:
        subprocess.run(
            [
                sys.executable,
                "-m", "quantassess.write_revision11_report",
                "--out",
                str(out / "v11"),
            ],
            check=True,
        )
    if rerun_calibration:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "calibration/train_calibrator.py"),
                "--synthetic",
                "--years",
                "3",
                "--N",
                "1000",
                "--seed",
                "0",
                "--backend",
                "scipy",
                "--out",
                str(out / "calibration-synthetic.json"),
            ],
            check=True,
        )
    expected = {}
    dependency_files = (
        ["requirements/lock.txt"]
        if strict_lock
        else ["requirements.txt", "requirements/quantum.txt", "requirements/review.txt"]
    )
    for file in dependency_files:
        for line in (ROOT / file).read_text().splitlines():
            if "==" in line:
                name, version = line.strip().split("==")
                expected[name] = version
    actual = {name: importlib.metadata.version(name) for name in expected}
    from packaging.version import Version

    deps = all(
        (
            Version(actual[k]) == Version(v)
            if strict_lock
            else not Version(actual[k]).is_prerelease
            and Version(v) <= Version(actual[k]) < Version(str(Version(v).major + 1))
        )
        for k, v in expected.items()
    )
    from .benchmark import model, SCENARIOS
    from .exact_network import classical_dp, solve_network

    classical = []
    for scenario in SCENARIOS:
        _, p, F = model(scenario)
        ref = p @ F
        dp, _ = classical_dp(2, scenario)
        network, _ = solve_network(2, scenario)
        relative = max(
            float(np.max(abs(v - ref) / np.maximum(abs(ref), 1e-300)))
            for v in [dp, network]
        )
        probability = max(
            float(np.max(abs(v[[1, 2, 4]] - ref[[1, 2, 4]]))) for v in [dp, network]
        )
        classical.append(
            {
                "scenario": scenario,
                "exact_reference": ref.tolist(),
                "classical_dp": dp.tolist(),
                "exact_network": network.tolist(),
                "max_relative_error": relative,
                "max_probability_absolute_error": probability,
            }
        )
    from .quantum_candidate import (
        rain_law,
        preparation,
        flag_probability,
        circuit,
        POWERS,
        run,
    )

    fresh = None
    if rerun_quantum:
        fresh = out / "quantum-rerun"
        run(fresh)
    evidence = json.loads(
        ((fresh if fresh else ROOT / "dist") / "quantum-candidate-v8.json").read_text()
    )
    A = preparation(rain_law())
    exact = rain_law()[3]
    prepared = flag_probability(A)
    curve = []
    for k in POWERS:
        observed = flag_probability(circuit(A, k))
        target = float(np.sin((2 * k + 1) * np.arcsin(np.sqrt(exact))) ** 2)
        curve.append(
            {
                "power": k,
                "observed": observed,
                "target": target,
                "absolute_error": abs(observed - target),
            }
        )
    build = (
        subprocess.CompletedProcess(
            [],
            0,
            json.dumps(
                {
                    "status": "skipped_portable",
                    "backend": "numpy",
                    "reason": "Portable verification requested",
                }
            ),
            "",
        )
        if portable
        else subprocess.run(
            [sys.executable, "-m", "quantassess.native_queries", "--build"],
            capture_output=True,
            text=True,
        )
    )
    tests = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(ROOT / "tests"),
            "-p",
            "test_*.py",
        ],
        capture_output=True,
        text=True,
    )
    (out / "tests.log").write_text(tests.stdout + tests.stderr)
    (out / "native-build.log").write_text(build.stdout + build.stderr)
    eqrain_path = (
        (out / "eqrain-rebuild" / "eqrain-rebuild.json")
        if rerun_eqrain
        else ROOT / "dist" / "eqrain-rebuild.json"
    )
    eqrain_summary = None
    if eqrain_path.exists():
        eqrain = json.loads(eqrain_path.read_text())
        eqrain_summary = {
            "gate": eqrain.get("gate"),
            "cases": len(eqrain["cases"]),
            "max_probability_error": eqrain.get("max_probability_error"),
            "scope": eqrain["scope"],
        }
        if eqrain_summary["gate"] != "PASS_COMPONENT_ONLY":
            raise RuntimeError("Saved EQ/rain evidence is incomplete or failed")
    best = evidence["synthesis"][-1]
    metrics = {
        "component_qubits": evidence["compiled_A_resources"]["qubits"],
        "component_max_grover_power": max(evidence["powers"]),
        "component_preparation_t_count": best["A_resources"]["t_count"],
        "classical_all_targets_relative_error": max(
            r["max_relative_error"] for r in classical
        ),
        "classical_probability_absolute_error": max(
            r["max_probability_absolute_error"] for r in classical
        ),
        "prepared_probability_absolute_error": abs(prepared - exact),
        "amplification_absolute_error": max(r["absolute_error"] for r in curve),
        "synthesis_relative_bias": best["relative_model_probability_bias"],
        "component_max_observed_relative_point_error": evidence["summary"][
            "quantum_mle_max_relative_error"
        ],
    }
    protocol = json.loads((ROOT / "config/review_gates.json").read_text())
    decision = evaluate_gates(
        metrics,
        protocol["thresholds"],
        tests.returncode == 0 and build.returncode == 0,
        deps,
    )
    build_info = (
        json.loads(build.stdout)
        if build.returncode == 0
        else {"status": "build_failed", "stderr": build.stderr}
    )
    decision["execution_backend"] = build_info.get("backend", "unknown")
    decision["native_performance_claim"] = (
        "NOT_VALIDATED_BY_THIS_RUN"
        if build_info.get("backend") != "native"
        else "HISTORICAL_TIMINGS_NOT_RERUN"
    )
    from .native_queries import NativeQueries

    probe = NativeQueries(__import__("quantassess.compressed_queries", fromlist=["*"]).classical_cache(2))
    decision["actual_query_backend"] = probe.backend
    decision["execution_backend"] = probe.backend
    decision["native_build"] = build_info
    decision["native_performance_claim"] = (
        "NOT_VALIDATED_BY_THIS_RUN"
        if probe.backend != "native"
        else "HISTORICAL_TIMINGS_NOT_RERUN"
    )
    manifest = None
    if check_manifest:
        entries = json.loads((ROOT / "SHA256SUMS.json").read_text())
        from .release_integrity import verify_manifest

        manifest = verify_manifest(ROOT, entries)
        bad = manifest["mismatches"]
        if bad:
            decision["component_decision"] = "STOP_OR_REPAIR"
    v11_dir = out / "v11" if rerun_v11 else ROOT / "dist"
    v11 = {}
    for name in ["eqrain-term-v11.json", "synthesis-v11.json", "noise-v11.json"]:
        fp = v11_dir / name
        if fp.exists():
            data = json.loads(fp.read_text())
            v11[name] = {"gate": data.get("gate", "INCOMPLETE"), "seed": data["seed"]}
    from .frozen_phase1_audit import audit

    frozen = audit()
    (out / "phase1-freeze-audit.json").write_text(json.dumps(frozen, indent=2) + "\n")
    decision["frozen_evidence_integrity"] = frozen["arithmetic_and_integrity_gate"]
    decision["external_optimized_source"] = frozen["external_source_gate"]
    decision["phase1_status"] = frozen["phase1_status"]
    if frozen["failures"]:
        decision["component_decision"] = "STOP_OR_REPAIR"
    report = {
        "frozen_phase1_audit": frozen,
        "revision11_experiments": v11,
        "eqrain_rebuild": eqrain_summary,
        "revision": 12,
        "scope": "Current regression suite, classical references, historical component evidence and release integrity",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependency_policy": "exact lock" if strict_lock else "compatible ranges",
            "expected_dependencies": expected,
            "actual_dependencies": actual,
        },
        "fresh_quantum_run": bool(rerun_quantum),
        "classical_cases": classical,
        "live_quantum_curve": curve,
        "saved_or_fresh_quantum_summary": evidence["summary"],
        "decision": decision,
        "manifest": manifest,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                ROOT / "quantassess" / "verify_release.py",
                ROOT / "config/review_gates.json",
                ROOT / "quantassess" / "quantum_candidate.py",
            ]
        },
        "seconds": time.perf_counter() - t,
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "decision": decision,
                "report": str(out / "verification.json"),
                "seconds": report["seconds"],
            },
            indent=2,
        )
    )
    return decision["component_decision"] == "CONTINUE_BOUNDED_RESEARCH"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "review-output"))
    p.add_argument("--rerun-quantum", action="store_true")
    p.add_argument("--check-manifest", action="store_true")
    p.add_argument("--portable", action="store_true")
    p.add_argument("--rerun-eqrain", action="store_true")
    p.add_argument("--rerun-v11", action="store_true")
    p.add_argument("--rerun-calibration", action="store_true")
    p.add_argument("--strict-lock", action="store_true")
    a = p.parse_args()
    try:
        ok = verify(
            a.out,
            a.rerun_quantum,
            a.check_manifest,
            a.portable,
            a.rerun_eqrain,
            a.rerun_v11,
            a.rerun_calibration,
            a.strict_lock,
        )
    except Exception as e:
        print("Verification failed:", repr(e), file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(0 if ok else 1)
