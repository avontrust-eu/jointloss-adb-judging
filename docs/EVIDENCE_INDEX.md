# Public evidence index

Commands below run from the repository root with Python 3.12 after `python -m pip install -r requirements.txt`. Saved records and rerunnable checks have different scopes.

| Claim | Published evidence | Command or verification scope |
|---|---|---|
| 25/25 Table 5 cells; 75/75 comparisons against each reference | [Result JSON](../dist/reviewer-benchmark.json), [protocol and negative control](reviewer-benchmark.md) | `python -m quantassess.reviewer_benchmark` reruns the five synthetic scenarios, exact comparisons and dependence-removal control. |
| Public Table 5 rounding regression | [Test source](../tests/test_table5_reference.py) | `python -m unittest discover -s tests -p 'test_table5_reference.py'` checks all 25 scenario/target values against published rounding intervals. This is one test method covering 25 cells. |
| Prior provisional 13/13 evaluation-v1 result | [Report extract](../dist/official-parity-linux/report-public.json), [per-case CSV](../dist/official-parity-linux/summary.csv), [scope and hashes](../dist/official-parity-linux/README.md) | Inspectable historical record, including pending execution and code review; frozen inputs and the original full report are not published. No public command reproduces this 13-case run. |
| Recorded replay: 13 fingerprints and 65 metric comparisons | [Replay result](../dist/official-parity-linux/validation-results.json) | Separate historical one-run-per-case replay; not a repeat of the timing study or a public replay bundle. |
| Terminal sampler: 0.022%–0.075% relative RMSE | [Saved benchmark](../dist/terminal-sampler/benchmark.md), [protocol](terminal-sampler.md) | `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m quantassess.terminal_benchmark --budget 4096 --repeats 256 --seed-start 2026114000 --bridge-repeats 32` reruns the stated sampler experiment. |
| Tuned importance sampling wins 30/30 joint-exhaustion and stop-loss cells | [Comparison CSV](../dist/tuned-baselines/comparison.csv) | Inspect the selected saved comparison; setup costs and scope are described in the [README](../README.md#base-case-numbers). |
| 10.4% and 12.7% lower direct wall time on World Bank ELT | [README timing row](../README.md#the-headline-table) | Prior same-host result across two seeds; detailed paired timing reports remain private. No cross-host or quantum speedup claim. |
| Kingston hardware and later shallow C3 passes | [Hardware evidence index](../research/hardware/README.md), [C3 summaries](../research/hardware/c3-replication-summary.csv) | Team-prepared extracts. No matched IBM-issued receipt is included; these summaries alone do not independently substantiate physical execution. Original C2/C3 failures and unresolved full C2 remain visible. |
| Integrity of the published files | [SHA256SUMS.json](../SHA256SUMS.json) | `python verify_manifest.py` checks every listed file. The manifest excludes itself and does not authenticate the underlying experiments. |

The [external seven-case checker](reviewer-benchmark.md#official-qjlb-checker) requires the pinned organizer archive. It is distinct from both the self-contained Table 5 checks and the historical 13-case evaluator study. No full-release verification command is supported by this reduced snapshot.

Private inputs, private repository links, original source history and raw provider records are excluded from this publication. A provider receipt should be added only after its job identity has been matched privately to a public run alias and account, instance, credential and unrelated workload details have been removed.

## Publication verification, 29 November 2026

The copied Table 5 regression test passed from a fresh public checkout with the selected publication additions: one test method covering all 25 values. Environment: Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0; `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. All 78 historical CSV rows were checked against the retained report for identical verdicts, median times and worst normalized errors. No evaluator timing study, terminal benchmark or full-project suite was rerun for this publication.
