# QuantAssess Python package

This package contains the maintained model and verification code. It includes exact classical inference, tensor-network operations, quantum-circuit construction, simulation utilities, amplitude-estimation components, resource accounting, and release checks.

Run package commands from the repository root with Python 3.12. For example:

```bash
python -m quantassess.quantassess
python -m quantassess.verify_release --portable --check-manifest --out review-output
```

The command-line entry points are modules so they use the same package imports as tests and other project tools. The project-level `README` describes the supported environment and summarizes the saved evidence. Mathematical and release checks are maintained in `tests/`.

## Module guide

- `tensor_engine.py`, `exact_network.py`, `cross_peril.py`, and `data_limited.py` implement the probability models and classical reference calculations.
- `quantum_candidate.py`, `quantum_hybrid_network.py`, `quantum_resources.py`, and `quantum_mps.py` build or analyze the bounded quantum circuits and simulators.
- `compressed_queries.py`, `importance_v7.py`, `intervals.py`, and `query_cache.py` provide sampling, rare-event, uncertainty, and query utilities.
- `benchmark*.py`, `study_v2.py`, `research_v4.py`, and `frontier_v7.py` run or summarize named benchmark studies.
- `verify_release.py`, `frozen_phase1_audit.py`, `phase1_source_recovery.py`, and `platform_resources.py` check release evidence, recovered files, and platform measurements.
- `package_release.py`, `make_response.py`, `render_proposals.py`, and the `write_*` modules build reports and release outputs from saved evidence.

Files in this package are current source unless their name or documentation identifies them as a historical study generator or compatibility module. Frozen Phase 1 source is stored separately under `external/phase1-source/`.
