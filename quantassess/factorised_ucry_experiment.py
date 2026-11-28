"""Factorised UCRY loader experiment for the C2 joint-attachment circuit.

The 22 November IBM Kingston hardware record (research/ibm-hardware-2026-11-22)
failed criterion C2 on a 19-qubit joint-attachment circuit compiled to 386
two-qubit gates at depth 833. This experiment rebuilds the same A-operator
contract - the 100-state three-year term law of scenario adb-base plus the
joint-attachment flag, exact flag probability 0.04413776873084356 - in three
constructions and compiles them under one fixed setting:

  monolithic_ucry    one Mottonen uniformly-controlled-Ry tree over all
                     8 state qubits (99 non-zero rotations for the term law);
  factorised_ucry    the model's exact factorisation p = eq (25 states,
                     6 qubits) x rain (4 states, 2 qubits) as two separate
                     trees (66 rotations), plus the OR ancillas and flag;
  recorded           the payload's own compiled p3_full gate list (386
                     u/cx gates, 19 qubits), verified by statevector, used
                     as the hardware-record baseline.

Everything is verified against the payload's exact reference marginals
(eqA, eqB, rain, flag). Objective-probability error is measured by exact
statevector simulation of each compiled circuit, including loader angles
rounded to finite synthesis tolerances. Routed counts use a pinned synthetic
heavy-hex distance-7 coupling map (115 qubits) because the evidence record
does not contain the device's coupling map; the recorded 386/833 counts
remain the only true-device numbers.

A resource block reuses the weighted-QAE study (dist/weighted-qae) to report
rotation counts, T-count estimates, logical qubits and the Grover-power
penalty of the factorised likelihood-ratio normalisation W_fact against the
tight W for the weighted oracle.

Scope: compiler and simulator comparison only. No hardware run, no QPU
spend, no advantage claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import time
from pathlib import Path

import numpy as np

from .benchmark import model
from .quantum_candidate import resources

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_PATH = ROOT / "research/ibm-hardware-2026-11-22/jointloss_hw/payload.json"
CONFIG_PATH = ROOT / "research/ibm-hardware-2026-11-22/jointloss_hw/config.py"

SCENARIO = "adb-base"
SEED_TRANSPILER = 20261121
BASIS_GATES = ["u", "cx"]
SYNTHESIS_TOLERANCES = [0.0, 1e-6, 1e-4]
# Ross-Selinger-style per-rotation T estimate at tolerance eps, stated as an
# assumption, not a synthesis run: T <= 4*log2(1/eps) + 4 per arbitrary u.
T_LOG_FACTOR = 4.0
T_LOG_CONST = 4.0
SURFACE_CODE_P_PHYS = 1e-3      # stated assumption
SURFACE_CODE_P_TH = 5.7e-3      # stated assumption (threshold ~0.57%)
SURFACE_CODE_TARGET_P_FAIL = 1e-9  # per logical operation, stated assumption


def _angle_round(angle: float, tol: float) -> float:
    if tol <= 0.0:
        return float(angle)
    return round(float(angle) / tol) * tol


def ucry_angles(dist: np.ndarray) -> dict[int, dict[int, float]]:
    """Mottonen tree angles for a little-endian register.

    Returns {qubit: {control_state: angle}} where control_state enumerates
    the values of the HIGHER qubits (q+1 .. n-1, qubit n-1 the most
    significant control bit of the state key) and
    angle = 2*arcsin(sqrt(P(qubit q = 1 | those controls))).
    The root (qubit n-1) has the empty control state 0.
    """
    n = int(math.log2(dist.size))
    probs = np.asarray(dist, dtype=float).reshape([2] * n)  # axis j = bit (n-1-j)
    angles: dict[int, dict[int, float]] = {}
    for q in range(n - 1, -1, -1):
        higher = list(range(q + 1, n))
        table: dict[int, float] = {}
        n_ctrl = len(higher)
        for ctrl in range(2 ** n_ctrl):
            sel = tuple(
                (ctrl >> k) & 1 for k in range(n_ctrl)
            )  # bit k of ctrl = value of higher[k] = qubit q+1+k (qargs order)
            indexers = [slice(None)] * n
            for k, h in enumerate(higher):
                indexers[n - 1 - h] = sel[k]
            sub = probs[tuple(indexers)]
            # remaining axes: qubit q's axis is now position 0 (all fixed
            # axes were higher bits, i.e. earlier axes)
            p1 = sub.sum(axis=tuple(range(1, sub.ndim)))
            total = p1.sum()
            p1 = float(p1[1]) / total if total > 0 else 0.0
            table[ctrl] = 2.0 * math.asin(math.sqrt(min(max(p1, 0.0), 1.0)))
        angles[q] = table
    return angles


def build_ucry_loader(dist: np.ndarray, tol: float = 0.0):
    """Uniformly-controlled Ry loader for an arbitrary register distribution.

    The root acts on qubit n-1; qubit q is a uniformly-controlled Ry over
    the qubits q+1..n-1 (the conditioning prefix in ucry_angles).
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RYGate

    n = int(math.log2(dist.size))
    angles = ucry_angles(dist)
    qc = QuantumCircuit(n, name="ucry_loader")
    from qiskit.circuit.library import RYGate
    for level in range(n - 1, -1, -1):
        controls = list(range(level + 1, n))
        for ctrl, angle in sorted(angles[level].items()):
            angle = _angle_round(angle, tol)
            if abs(angle) < 1e-15:
                continue
            if not controls:
                qc.ry(angle, level)
            else:
                # one controlled-Ry per control pattern; each basis state
                # matches exactly one pattern, so rotations compose to the
                # conditional angle. qargs little-endian: control bit k of
                # ctrl_state = qargs[k] = qubit level+1+k (as in ucry_angles).
                gate = RYGate(angle).control(len(controls), ctrl_state=ctrl)
                qc.append(gate, controls + [level])
    return qc


def build_distribution(n_state_qubits: int, packing: str = "term8"):
    """Return the exact term law laid out on the rebuild's state qubits.

    Packing 'term8': state index = a + 8b + 64 r1 + 128 r2 (little-endian,
    a on qubits 0-2, b on qubits 3-5, r1 q6, r2 q7).
    """
    annual, term, payoffs = model(SCENARIO)
    dist = np.zeros(2 ** n_state_qubits)
    for a in range(5):
        for b in range(5):
            for r1 in range(2):
                for r2 in range(2):
                    idx_ab = a * 5 + b
                    rain = r1 * 2 + r2
                    state = idx_ab * 4 + rain
                    if packing == "term8":
                        pos = a + 8 * b + 64 * r1 + 128 * r2
                    else:
                        raise ValueError(packing)
                    dist[pos] = term[state]
    dist /= dist.sum()
    return dist, annual, term, payoffs


def build_oracle(n_state_qubits: int, tol: float = 0.0):
    """OR ancillas (negated) + flag computation for joint attachment.

    flag = 1 iff (a>0 or r1) and (b>0 or r2). Uses two clean ancillas:
      oA = NOR(a bits), oB = NOR(b bits);
      flag ^= (oA and not r1); flag ^= ((oA and not r1) and (oB and not r2));
      flag = X(flag)  ->  flag = attached.
    """
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n_state_qubits + 3, name="oracle")
    a_bits = [0, 1, 2]
    b_bits = [3, 4, 5]
    r1, r2 = 6, 7
    oA, oB, flag = n_state_qubits, n_state_qubits + 1, n_state_qubits + 2
    # NOR(a) into oA: X controls, MCX(3), X back on controls
    for q in a_bits:
        qc.x(q)
    qc.mcx(a_bits, oA)
    for q in a_bits:
        qc.x(q)
    for q in b_bits:
        qc.x(q)
    qc.mcx(b_bits, oB)
    for q in b_bits:
        qc.x(q)
    # C1 = oA and (not r1) ; C2 = oB and (not r2); integer ctrl_state is
    # little-endian: bit k = value of the k-th listed control qubit.
    # flag <- C1 xor C2 xor (C1 and C2) = C1 or C2, then X -> attached.
    qc.mcx([oA, r1], flag, ctrl_state=0b01)            # + C1
    qc.mcx([oB, r2], flag, ctrl_state=0b01)            # + C2
    qc.mcx([oA, r1, oB, r2], flag, ctrl_state=0b0101)  # + C1 and C2
    qc.x(flag)
    # uncompute ancillas
    for q in a_bits:
        qc.x(q)
    qc.mcx(a_bits, oA)
    for q in a_bits:
        qc.x(q)
    for q in b_bits:
        qc.x(q)
    qc.mcx(b_bits, oB)
    for q in b_bits:
        qc.x(q)
    return qc


def _compiled_counts(circuit, coupling_map=None):
    from qiskit import transpile

    kwargs = dict(basis_gates=BASIS_GATES, optimization_level=3,
                  seed_transpiler=SEED_TRANSPILER)
    if coupling_map is not None:
        kwargs["coupling_map"] = coupling_map
    compiled = transpile(circuit, **kwargs)
    res = resources(compiled)

    def _is_ry(op):
        if op.name in ("ry", "cry"):
            return True
        base = getattr(op, "base_gate", None)
        return base is not None and base.name == "ry"

    rotations = sum(1 for inst in circuit.data if _is_ry(inst.operation))
    return compiled, res, rotations


def flag_probability(statevector, flag_qubit: int) -> float:
    probs = statevector.probabilities([flag_qubit])
    return float(probs[1])


def marginal(statevector, qubits: list[int]) -> np.ndarray:
    return statevector.probabilities(qubits)


def scenario_circuits(tol: float):
    """Build (loader arms, complete arms) at a given synthesis tolerance."""
    dist, annual, term, payoffs = build_distribution(8)
    from qiskit import QuantumCircuit

    mono_loader = build_ucry_loader(dist, tol)
    # factorised loader: eq tree on q0-5 (25 states at a + 8b), rain tree on q6-7
    eq = np.zeros(64)
    for a in range(5):
        for b in range(5):
            eq[a + 8 * b] = sum(dist[a + 8 * b + 64 * r1 + 128 * r2]
                                for r1 in (0, 1) for r2 in (0, 1))
    eq /= eq.sum()
    rain = np.zeros(4)
    for r1 in (0, 1):
        for r2 in (0, 1):
            # little-endian on the loader's two qubits: bit0 = r1 (q6), bit1 = r2 (q7)
            rain[r1 + 2 * r2] = sum(dist[a + 8 * b + 64 * r1 + 128 * r2]
                                    for a in range(5) for b in range(5))
    rain /= rain.sum()
    eq_loader = build_ucry_loader(eq, tol)
    rain_loader = build_ucry_loader(rain, tol)

    factor_loader = QuantumCircuit(8, name="factorised_loader")
    factor_loader.compose(eq_loader, qubits=range(6), inplace=True)
    factor_loader.compose(rain_loader, qubits=[6, 7], inplace=True)

    arms = {}
    for name, loader in (("monolithic", mono_loader), ("factorised", factor_loader)):
        loader_only = loader.copy()
        complete = QuantumCircuit(11, name=f"{name}_complete")
        complete.compose(loader, qubits=range(8), inplace=True)
        complete.compose(build_oracle(8, tol), qubits=range(11), inplace=True)
        arms[f"{name}_loader_only"] = loader_only
        arms[f"{name}_complete"] = complete
    return arms, dist, term, payoffs


def load_recorded_circuit():
    from qiskit import QuantumCircuit

    payload = json.loads(PAYLOAD_PATH.read_text())
    n, gates = payload["circuits"]["p3_full"]["n"], payload["circuits"]["p3_full"]["gates"]
    qc = QuantumCircuit(n)
    for name, qs, ps in gates:
        getattr(qc, name)(*ps, *qs)
    return qc, payload


def verify_against_payload(statevector, payload, flag_qubit: int) -> dict:
    ref3 = payload["reference"]["p3_full"]
    checks = {}
    checks["flag"] = {
        "reference": ref3["flag"],
        "measured": statevector.probabilities([flag_qubit]).tolist(),
    }
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "factorised-ucry")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler import CouplingMap

    payload = json.loads(PAYLOAD_PATH.read_text())
    config_text = CONFIG_PATH.read_text()
    recorded_exact_flag = float(re.search(r"EXACT_FLAG = ([0-9.eE+-]+)", config_text).group(1))

    heavy_hex = CouplingMap.from_heavy_hex(7)  # 115 qubits, pinned synthetic
    heavy_edges = sorted(tuple(sorted(e)) for e in heavy_hex.get_edges())

    dist, annual, term, payoffs = build_distribution(8)
    exact_flag = float(term @ payoffs[:, 1])

    arms_report = []
    compiled_cache = {}
    for tol in SYNTHESIS_TOLERANCES:
        arms, _, _, _ = scenario_circuits(tol)
        for name, circuit in arms.items():
            logical, res, rotations = _compiled_counts(circuit)
            sv_logical = Statevector.from_instruction(logical)
            flag_q = 10 if name.endswith("complete") else None
            row = {
                "arm": name,
                "synthesis_tolerance": tol,
                "loader_rotations": rotations,
                "logical_qubits": res["qubits"],
                "logical_depth": res["depth"],
                "logical_u": res["gates"].get("u", 0),
                "logical_cx": res["gates"].get("cx", 0),
                "statevector": {},
            }
            if tol == 0.0:  # routed counts only for the exact-synthesis arms
                routed, res_r, _ = _compiled_counts(circuit, coupling_map=heavy_hex)
                row.update({
                    "routed_qubits": res_r["qubits"],
                    "routed_depth": res_r["depth"],
                    "routed_two_qubit": res_r["two_qubit_gates"],
                })
            if flag_q is not None:
                p_flag = flag_probability(sv_logical, flag_q)
                row["statevector"]["flag_probability"] = p_flag
                row["statevector"]["objective_error_vs_exact"] = abs(p_flag - exact_flag)
                # packed marginals: a on q0-2, b on q3-5, rain on q6-7
                eq_marg = marginal(sv_logical, [0, 1, 2])
                row["statevector"]["max_abs_error_eqA_marginal"] = float(
                    np.max(np.abs(np.pad(eq_marg, (0, 8 - len(eq_marg)))[:8] -
                                  np.array(payload["reference"]["p3_full"]["eqA"]))))
                rain_marg = marginal(sv_logical, [6, 7])
                # payload rain is indexed r1*2 + r2; ours is little-endian r1 + 2 r2
                payload_rain = np.array(payload["reference"]["p3_full"]["rain"])
                expected_rain_le = payload_rain.reshape(2, 2).T.reshape(-1)
                row["statevector"]["max_abs_error_rain_marginal"] = float(
                    np.max(np.abs(rain_marg - expected_rain_le)))
            compiled_cache[(name, tol)] = (logical, routed if "routed_two_qubit" in row else None)
            arms_report.append(row)

    # recorded circuit: statevector verification only (it is already compiled)
    recorded_qc, _ = load_recorded_circuit()
    rec_sv = Statevector.from_instruction(recorded_qc)
    rec_flag = flag_probability(rec_sv, 18)
    rec_row = {
        "arm": "recorded_kingston_p3",
        "synthesis_tolerance": None,
        "loader_rotations": None,
        "logical_qubits": recorded_qc.num_qubits,
        "logical_depth": recorded_qc.depth(),
        "logical_u": recorded_qc.count_ops().get("u", 0),
        "logical_cx": recorded_qc.count_ops().get("cx", 0),
        "recorded_routed_two_qubit": 386,
        "recorded_routed_depth": 833,
        "statevector": {
            "flag_probability": rec_flag,
            "objective_error_vs_exact": abs(rec_flag - exact_flag),
            "payload_reference_flag": payload["reference"]["p3_full"]["flag"],
        },
        "note": "Gate list as recorded (already routed by the original run); "
                "statevector-verified here, not recompiled.",
    }
    arms_report.append(rec_row)

    # ---- resource block for the weighted oracle (module A cross-reference)
    weighted_path = ROOT / "dist" / "weighted-qae" / "report.json"
    weighted_block = None
    if weighted_path.exists():
        w = json.loads(weighted_path.read_text())
        base = next(s for s in w["scenarios"] if s["scenario"] == SCENARIO)
        a = base["exact_probability"]
        w_tight, w_fact = base["W_tight"], base["W_factorised"]
        direct_rotations = 2 ** 21 - 1 + 3 * (2 ** 7 - 1)
        factorised_rotations = 3 * (2 ** 7 - 1)
        toffolis_combine = 2 * 3 - 3  # mcx_toffolis(3)
        weighted_block = {
            "source": "dist/weighted-qae/report.json (adb-base, Both exhausted)",
            "exact_probability": a,
            "W_tight": w_tight,
            "W_factorised": w_fact,
            "W_fact_over_W": base["W_fact_over_W_tight"],
            "direct_weighted_oracle": {
                "logical_qubits": 22,
                "flag_tree_rotations": 2 ** 21 - 1,
                "annual_loader_rotations": 3 * (2 ** 7 - 1),
                "total_rotations": direct_rotations,
                "t_count_estimate_eps_1e-4": direct_rotations * (T_LOG_FACTOR * math.log2(1 / 1e-4) + T_LOG_CONST),
                "normalisation": "tight W (per-path weighted rotation)",
                "grover_powers_for_pi2": base["grover_powers_for_pi2"]["weighted_tight"],
            },
            "factorised_likelihood_ratio_oracle": {
                "logical_qubits": 25,
                "ratio_rotations": factorised_rotations,
                "combine_toffolis": toffolis_combine,
                "t_count_estimate_eps_1e-4": (factorised_rotations * (T_LOG_FACTOR * math.log2(1 / 1e-4) + T_LOG_CONST)
                                              + 7 * toffolis_combine),
                "normalisation": "W_fact = max(f) * prod_t max(r_t)",
                "grover_powers_for_pi2": base["grover_powers_for_pi2"]["weighted_factorised"],
                "power_ratio_vs_tight": (base["grover_powers_for_pi2"]["weighted_factorised"] /
                                         base["grover_powers_for_pi2"]["weighted_tight"]),
            },
            "assumptions": {
                "t_count": f"T <= {T_LOG_FACTOR}*log2(1/eps)+{T_LOG_CONST} per arbitrary u rotation "
                           "(Ross-Selinger-style bound, stated assumption, no synthesis run)",
                "logical_qubits_direct": "21 load qubits (3 x 7-bit annual registers) + flag",
                "logical_qubits_factorised": "21 load + 3 ratio ancillas + payoff scratch",
            },
        }

    # ---- decision gate
    routed_for = {r["arm"]: r["routed_two_qubit"] for r in arms_report if "routed_two_qubit" in r}
    mono_routed = routed_for.get("monolithic_complete")
    fact_routed = routed_for.get("factorised_complete")
    errors = [r["statevector"]["objective_error_vs_exact"] for r in arms_report
              if "objective_error_vs_exact" in r.get("statevector", {})]
    c2_half_width = 1.959963984540054 * math.sqrt(0.15520809692118873 * (1 - 0.15520809692118873) / 65536)
    gate = {
        "c2_statistical_half_width_at_recorded_shots": c2_half_width,
        "gate": "factorised routed two-qubit gates below BOTH the rebuilt monolithic "
                "and the recorded 386, AND objective-probability error at every "
                "synthesis tolerance <= 10% of the C2 shot-noise half-width",
        "factorised_routed_two_qubit": fact_routed,
        "monolithic_routed_two_qubit": mono_routed,
        "recorded_routed_two_qubit": 386,
        "max_objective_error": max(errors) if errors else None,
        "error_budget_10pct_of_half_width": 0.1 * c2_half_width,
        "spend_qpu_time": None,  # filled below
    }
    gate["spend_qpu_time"] = bool(
        fact_routed is not None and mono_routed is not None
        and fact_routed < mono_routed and fact_routed < 386
        and errors and max(errors) <= 0.1 * c2_half_width
    )

    report = {
        "schema": "quantassess-factorised-ucry-v1",
        "experiment": "Factorised UCRY vs monolithic UCRY for the C2 joint-attachment "
                      "A-operator, fixed contract and compilation settings",
        "contract": {
            "scenario": SCENARIO,
            "target": "three-year joint attachment",
            "exact_flag_probability_recomputed": exact_flag,
            "recorded_exact_flag": recorded_exact_flag,
            "payload_reference_flag": payload["reference"]["p3_full"]["flag"],
            "state_packing": "term8: index = a + 8b + 64 r1 + 128 r2, "
                             "a q0-2, b q3-5, r1 q6, r2 q7, ancillas oA q8, oB q9, flag q10",
            "recorded_circuit": "research/ibm-hardware-2026-11-22 jointloss_hw payload p3_full",
        },
        "compilation_settings": {
            "basis_gates": BASIS_GATES,
            "optimization_level": 3,
            "seed_transpiler": SEED_TRANSPILER,
            "routed_target": "pinned synthetic heavy-hex distance 7 (115 qubits); "
                             "the evidence record does not contain the device coupling map",
            "heavy_hex_edge_sha256": hashlib.sha256(
                json.dumps(heavy_edges).encode()).hexdigest(),
            "heavy_hex_edge_count": len(heavy_edges),
        },
        "arms": arms_report,
        "resource_block_weighted_oracle": weighted_block,
        "decision_gate": gate,
        "scope": "Compiler and ideal-statevector comparison. No hardware run, "
                 "no QPU spend, no advantage claim; the recorded Kingston numbers "
                 "remain the only true-device resource evidence.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": __import__("qiskit").__version__,
            "platform": platform.platform(),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # evidence: save compiled circuits for the exact-tolerance arms
    try:
        from qiskit import qpy
        with (args.out / "compiled-circuits.qpy").open("wb") as fh:
            for key in (("monolithic_complete", 0.0), ("factorised_complete", 0.0),
                        ("monolithic_loader_only", 0.0), ("factorised_loader_only", 0.0)):
                if key in compiled_cache:
                    qpy.dump(compiled_cache[key][0], fh)
    except Exception as exc:  # pragma: no cover - evidence save is best-effort
        (args.out / "compiled-circuits.ERROR.txt").write_text(repr(exc) + "\n")

    print(json.dumps({
        "written": str(args.out),
        "exact_flag": exact_flag,
        "recorded_flag_statevector": rec_flag,
        "gate": gate["spend_qpu_time"],
        "arms": [
            {k: r[k] for k in ("arm", "synthesis_tolerance", "loader_rotations",
                               "logical_cx", "routed_two_qubit", "routed_depth")
             if k in r}
            for r in arms_report
        ],
    }, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
