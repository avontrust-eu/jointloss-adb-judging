# QuantAssess

QuantAssess evaluates joint catastrophe losses from earthquake and precipitation shocks for a synthetic two-country portfolio. The repository keeps exact classical inference as the reference and includes quantum circuits, amplitude-estimation studies, tensor-network simulations, and finite-shot noise experiments for bounded comparisons.

## Benchmark headline

These results describe distinct evaluations and should be read within their stated scope. The benchmark evidence supports numerical parity and targeted classical solver performance; it does not establish quantum advantage.

| Claim | Evidence and scope | Source |
|---|---|---|
| Tuned importance sampling has the lowest exact-variance RMSE in all 30 both-exhaustion and stop-loss cells, and wins 40/75 cells overall. Scrambled Sobol wins 31/75. | Four classical methods; 5 scenarios × 5 targets × 3 path budgets. “Wins” means lowest RMSE among the methods in a cell. | [Comparison CSV](dist/tuned-baselines/comparison.csv), protocol and caveats |
| Prior provisional evaluation-v1 result: 13/13 cases, 130 team runs, 65 metric cells; worst normalized RMSE 6.42e-13. | RunPod Linux, 10 repeats, 8,192 baseline samples. Geometric team/exact time ratios: 1.004× ADB DRB and 1.009× World Bank ELT. Evaluator status is provisional, pending execution review and code review. | Private project records; frozen 13-case replay bundle and saved evaluator report are not included in this repository |
| Same-host v5: 10.4% and 12.7% lower direct wall time than the reference solver on World Bank ELT across two seeds. ADB DRB was tied by the report: each side won one seed. | Geometric mean of three paired case medians per seed, using separate sequential same-host runs. These results are not cross-host speedup claims. | Head-to-head v5 report, raw reports and source identity |
| The counted adversarial suite passed 26,220 assertions; four independent derivations differed by at most 4.09e-13 relative. | 220 valid configurations and 50/50 invalid inputs rejected; verification scope and methods are documented. | Verification-depth report |
| The hybrid router records hybrid_advantage: false; scrambled Sobol wins all 15 expected-loss cells in the four-method comparison. | 15 expected-loss scenario/budget cells; this caveat is retained alongside the positive exhaustion/stop-loss results. | Comparison chart and data, verification-depth report |


## Verify the evidence

This public snapshot includes selected source and benchmark evidence. Full evaluator inputs, detailed hardware records and archived studies remain private. Historical results below retain their original scope.

**Prior provisional 13-case evaluator result.** Private project records report 13/13 cases, 130 team runs and 65 metric cells, with worst normalized RMSE 6.42e-13. This result remains provisional pending execution review and code review. This repository includes neither the frozen 13-case replay bundle nor its saved evaluator report. The [official checker instructions](docs/reviewer-benchmark.md#official-qjlb-checker) describe a separate seven-case check; they do not reproduce this prior 13-case result. Private inputs remain excluded.

**Same-host solver comparison.** The corrected solver and reference exact solver were run sequentially on the same RunPod CPU host for two seeds. World Bank ELT favors the team solver on both seeds; ADB DRB splits the seeds. The protocol and per-seed results are retained in the private project records. Earlier v4 timings used a different host and are not comparable.

**Reproduce the five synthetic DRB scenarios.** From the repository root on Python 3.12, install CPU dependencies and run:

```bash
python -m pip install -r requirements.txt
python -m quantassess.reviewer_benchmark
```

The [reviewer report](docs/reviewer-benchmark.md) cross-checks all 25 Table 5 metric cells using capped annual convolution, exact dynamic programming and exact tensor contraction. Its negative control preserves each country's payout distribution and expected portfolio loss while removing country dependence. All four joint-tail checks detect the error. The command prints Markdown, saves Markdown and JSON reports under `review-output/joint-loss-benchmark/`, and exits nonzero if a check fails.

## IBM Kingston: Hardware Summary — C2/C3 Failures

This summary describes the 22 November hardware run; raw records and notebooks are retained privately and are not included in this snapshot. The project records report 20 jobs and 192 QPU seconds on IBM Kingston. Both IBM Kingston configurations (plain and dynamical decoupling plus twirling) passed C1 (register signal retention) and C4 (rain amplification, about 27.5× and 21.5×, respectively). Both failed C2 because the joint-attachment probability intervals excluded the exact reference, and failed C3 because the rain probability intervals excluded the reference despite both point estimates meeting the 15% error threshold. The run passed C5: total recorded QPU time was 192 seconds across both configurations, below the 450-second limit. The run demonstrates physical execution, not validated probability estimation or quantum advantage.

The 19-qubit joint-attachment experiment retained register signal and the separate three-qubit rain circuit showed amplification. Event probability and rain-interval criteria failed in both configurations. Raw hardware records and notebooks are retained privately.

## Repository contents

| Path | Contents |
|---|---|
| `quantassess/` | Model, solver and benchmark modules |
| `config/` | Table 5 reference and review thresholds |
| `dist/` | Selected benchmark and method comparison evidence |
| `requirements/` | Dependency sets |

## Environment 

The Table 5 CPU reproduction used an AMD EPYC 9V74, Python 3.12.14, and one BLAS/OpenMP/MKL thread. The separate RunPod evaluator runs used Python 3.12.11. The 19 November experiments were CPU simulations using Qiskit 2.6.2 and Qiskit Aer 0.17.2; the 22 November IBM Kingston run used physical hardware.

## Limitations 

Loss inputs are synthetic. Finite-shot noise validation covers only the 8-qubit adb-base / both_exhausted case. The separate IBM hardware experiment used physical devices but failed its event-probability and rain-interval criteria. Other scenarios and objectives have not passed noise validation. The 140-cell expansion stopped before completing a cell because density-matrix workers exceeded 1.3 GiB each; the schedule through Grover power 255 failed its statistical criteria at both tested rates. MPS results are classical simulations, and the 48-qubit GHZ case is a low-entanglement control. Quantum advantage remains unestablished. Ideal resampling and simulator results are not hardware validation; the 41-qubit oracle was compiled on CPU and has not been validated end to end.

The model covers two countries, five scenarios, and five targets. State preparation loads a classically computed term law. The 41-qubit coherent annual-to-three-year capped-adder oracle passed CPU compilation and component truth-table and classical-enumeration checks; full-circuit statevector and hardware validation remain open. Contract-specific precipitation calibration, independent specialist certification, revised CUDA parity, and full-oracle hardware validation also remain open. Exact classical inference remains the preferred operational method for the model studied. See the Phase 1 decision.

## AI usage
We used AI tools during this project. AI assisted with code drafting, test writing, documentation, literature organisation, review of materials. AI did not produce any reported numerical result. Every number in our reports comes from code that we ran, from the official evaluator output, or from IBM hardware job records, and supporting evidence is retained in the project records. Team members reviewed and take responsibility for all submitted content.

