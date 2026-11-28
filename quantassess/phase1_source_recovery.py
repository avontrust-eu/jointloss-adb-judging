"""Validate recovered source in isolation; never rerun tuning or draw new samples."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = ROOT / "dist/phase1-source-recovery.zip"
REQUESTED = ("best_combined", "eqrain_term_32rep", "joint_tuning", "state_compression")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_inventory(path=RECOVERY):
    """Verify every delivered hash, the original manifest, and the import graph."""
    failures = []
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            failures.append("ZIP CRC failure")
        files = {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}
    for name in files:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe archive path")
    exported = json.loads(files["EXPORT_SHA256SUMS.json"])
    original = json.loads(files["original-source/SHA256SUMS.json"])
    for name, expected in exported.items():
        if name not in files or sha(files[name]) != expected:
            failures.append("Export hash: " + name)
    for name, expected in original.items():
        key = "original-source/" + name
        if key not in files or sha(files[key]) != expected:
            failures.append("Original hash: " + name)
    modules = {Path(n).stem for n in files if n.startswith("original-source/") and n.endswith(".py")}
    missing = sorted(set(REQUESTED) - modules)
    # Traverse actual imports rather than trusting the recovery provenance declaration.
    graph = {}
    third_party = {"numpy", "scipy", "qiskit", "qiskit_aer", "psutil", "reportlab"}
    pending = list(REQUESTED) + ["exp2_prep_sweep", "exp4_fusion", "exp5_6_endtoend"]
    while pending:
        module = pending.pop()
        if module in graph:
            continue
        key = f"original-source/{module}.py"
        if key not in files:
            missing.append(module)
            continue
        imports = set()
        for node in ast.walk(ast.parse(files[key].decode("utf-8-sig"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                name = name.split(".")[0]
                if name in modules:
                    imports.add(name)
                elif name and name not in sys.stdlib_module_names | third_party:
                    missing.append(name)
        graph[module] = sorted(imports)
        pending.extend(imports - graph.keys())
    frozen_matches, differences = 0, []
    with zipfile.ZipFile(ROOT / "dist/phase1-frozen-input.zip") as frozen:
        for name in frozen.namelist():
            if "/source-code/" in name and name.endswith(".py"):
                key = "original-source/" + Path(name).name
                if key in files:
                    if files[key] == frozen.read(name):
                        frozen_matches += 1
                    else:
                        differences.append(name)
    failures.extend("Frozen source differs: " + n for n in differences)
    failures.extend("Missing module: " + n for n in sorted(set(missing)))
    return {
        "archive_sha256": sha(Path(path).read_bytes()),
        "export_hashes_checked": len(exported),
        "original_hashes_checked": len(original),
        "matching_prior_frozen_python_files": frozen_matches,
        "requested_module_hashes": {m: sha(files[f"original-source/{m}.py"]) for m in REQUESTED},
        "local_import_graph": graph,
        "missing_local_modules": sorted(set(missing)),
        "source_gate": "COMPLETE_RECOVERED" if not failures else "FAIL",
        "failures": failures,
        "limits": ["Hash identity is not proof of historical execution.",
                   "Exact historical launch strings and full per-run environments remain unavailable.",
                   "Historical accounting and rejected configurations are preserved unchanged."],
    }


def worker(source, out):
    """Isolated process: import exact recovered bytes and check saved evidence."""
    sys.path.insert(0, str(source))
    import importlib
    import importlib.metadata
    import platform
    import numpy as np
    from qiskit.quantum_info import Statevector

    imported = {}
    for name in (*REQUESTED, "exp2_prep_sweep", "exp4_fusion", "exp5_6_endtoend"):
        imported[name] = importlib.import_module(name)
        assert Path(imported[name].__file__).parent == source
    print("Recovered module imports passed", flush=True)
    from . import benchmark
    import eqrain_term_comparator_v2 as cv2
    exp = imported["exp5_6_endtoend"]
    sc = imported["state_compression"]
    jt = imported["joint_tuning"]
    saved = json.loads((source / "dist/exp5-6-endtoend.json").read_text())
    _, law, payoffs = benchmark.model("adb-base")
    law = np.asarray(law)
    prep = sc.gr_product_prep(law, None)
    probs = Statevector.from_instruction(prep).probabilities()
    prep_error = float(np.max(np.abs(probs[:100] - law)))
    assert prep_error < 1e-10
    flag_j, actions_j = cv2.build_flag_circuit_v2()
    flag_e, actions_e = exp.build_flag_exhaustion_9q()
    mism_j, table_j = cv2.classical_oracle_checks_v2(actions_j)
    mism_e, table_e = exp.check_exhaustion_actions(actions_e)
    assert not mism_j and not mism_e
    cases = {}
    for name, label, circuit, flag, reflection, column in [
        ("joint_attachment", "joint", imported["best_combined"].combined_A(law), flag_j, cv2.grover_reflection_v2(), 1),
        ("both_exhausted", "exhaustion", exp.combined_A_exhaustion(law), flag_e, exp.grover_reflection_9q(), 4),
    ]:
        resources = {}
        for part, c in (("A", circuit), ("flag", flag), ("reflection", reflection)):
            ct = cv2.transpile_ct(c)
            ucx = cv2.transpile_ucx(c)
            ct_res = cv2.resources(ct)
            actual = {"qubits": c.num_qubits, "T": ct_res["t_count"],
                      "CX": cv2.resources(ucx)["two_qubit_gates"]}
            expected = saved["resources"][label]
            assert actual["T"] == expected[{"A":"A_T","flag":"flag_T","reflection":"reflection_T"}[part]], (name, part, actual)
            assert actual["CX"] == expected[{"A":"A_CX","flag":"flag_CX","reflection":"reflection_CX"}[part]], (name, part, actual)
            if part == "A":
                assert actual["qubits"] == expected["qubits"]
                exact = float(law @ np.asarray(payoffs)[:, column])
                checked = exp.aer_flag_prob(ct, exact, circuit.num_qubits)
                assert checked["status"] == "ok" and checked["flag_abs_bias_vs_exact"] < 1e-10, checked
                actual["full_A_statevector_check"] = checked
            resources[part] = actual
        fit_errors, interval_errors = [], []
        c = saved["fresh_32rep"][name]
        for run in c["runs"]:
            fit = jt.likelihood_fit(run["success_counts"], c["shots_per_power"], c["powers"])
            cons = jt.conservative_intervals(run["success_counts"], c["shots_per_power"], c["powers"])
            fit_errors.append(abs(fit["estimate"] - run["estimate"]))
            for actual, expected in [(fit["nominal_lr95_intervals"], run["nominal_lr95_intervals"]), (cons, run["conservative_95_intervals"])]:
                assert np.shape(actual) == np.shape(expected)
                interval_errors.append(float(np.max(np.abs(np.asarray(actual) - expected))) if actual else 0.)
        assert max(fit_errors) < 1e-10 and max(interval_errors) < 1e-10
        cases[name] = {"resources": resources, "saved_replicates_refit": len(c["runs"]),
                       "max_estimate_error": max(fit_errors), "max_interval_endpoint_error": max(interval_errors)}
        print(name + " resource, statevector and saved-count refit checks passed", flush=True)
    report = {"gate": "PASS_BOUNDED_REPRODUCTION", "new_random_samples": 0,
              "new_tuning_runs": 0, "hardware_runs": 0, "imports_checked": list(imported),
              "preparation_max_absolute_error": prep_error,
              "flag_truth_table_cases": {"joint":len(table_j), "exhaustion":table_e}, "cases": cases,
              "environment": {"python":platform.python_version(), "platform":platform.platform(),
                  "dependencies": {n:importlib.metadata.version(n) for n in ["numpy","scipy","qiskit","qiskit-aer"]}},
              "limits": ["Deterministic reproduction using recovered source; not external specialist certification.",
                         "No historical timing reproduction or hardware/QEC assessment.",
                         "No new precision/schedule/noise/IS experiments; full historical suite not rerun.",
                         "Saved 32-repeat coverage does not certify nominal coverage."]}
    out.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-circuits", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/phase1-source-recovery-check.json")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.worker:
        worker(args.worker.resolve(), args.out)
        return
    report = source_inventory()
    if report["failures"]:
        raise RuntimeError(report["failures"])
    if args.check_circuits:
        with tempfile.TemporaryDirectory(prefix="quantassess-recovery-") as tmp:
            with zipfile.ZipFile(RECOVERY) as archive:
                archive.extractall(tmp)  # paths validated by source_inventory above
            output = Path(tmp) / "bounded-check.json"
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(Path(tmp)/"original-source"), "--out", str(output)], check=True, env=env, timeout=900)
            report["bounded_reproduction"] = json.loads(output.read_text())
    report["advantage_decision"] = "STOP_NO_END_TO_END_ADVANTAGE"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("local_import_graph", "bounded_reproduction")}, indent=2))


if __name__ == "__main__":
    main()
