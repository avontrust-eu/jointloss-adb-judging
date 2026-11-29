# QuantAssess reviewer benchmark

Reproduce all five three-year bond scenarios and all 25 metric cells from Table 5 of the [ADB Quantum Innovation Challenge brief](https://challenges.adb.org/en/challenges/quantum-joint-loss-challenge). The benchmark runs on a CPU from a repository checkout using the transcribed Table 5 fixture and the QuantAssess solvers.

## Run it

From the repository root using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m quantassess.reviewer_benchmark
```

Open `review-output/joint-loss-benchmark/benchmark.md` for the per-scenario table and negative control. The accompanying `benchmark.json` records values, absolute errors, tolerances, individual verdicts, environment versions and SHA-256 hashes of the fixture and solver source files. Use `--out PATH` to write the reports elsewhere. The command also prints the Markdown report. It exits with status 1 if a comparison, law diagnostic or control fails.

## Acceptance criteria

The dense continuous-time term law supplies a full-precision reference. Capped annual convolution, shared-count dynamic programming and exact tensor-network contraction each calculate the same metrics. The two structured solvers share their hazard inputs. Each path is checked against the continuous-time reference within US$0.000001 for currency metrics and `1e-12` for probabilities. All values must also land within the corresponding half-unit of the published Table 5 rounding. The annual-convolution law is checked against the full term distribution. The DP and tensor histograms are checked for unit mass and nonnegative probabilities within numerical tolerance.

## Recorded CPU run

Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. All **25/25 Table 5 metric cells** passed, with **75/75 solver comparisons** against the full-precision reference and **75/75** against the rounded table. These are three comparisons per metric cell for each reference. The largest difference from the full-precision reference was US$1.12 × 10⁻⁸ for a currency metric and 1.95 × 10⁻¹⁶ for a probability.

| Scenario | Expected loss (US$) | Joint attachment | Loss above US$80m | Stop-loss (US$) | Both exhausted |
| --- | ---: | ---: | ---: | ---: | ---: |
| adb-base | 10,063,513.35 | 4.41378% | 1.20467% | 282,354.70 | 0.00316330% |
| adb-independent | 10,063,513.35 | 2.71564% | 0.71859% | 171,266.45 | 0.00039239% |
| adb-common-shock | 10,063,513.35 | 5.05257% | 1.60664% | 385,043.37 | 0.00440015% |
| adb-rain-stress | 11,170,505.73 | 7.04639% | 1.32150% | 306,285.80 | 0.00692457% |
| adb-rain-cover | 9,970,051.44 | 4.41378% | 0.69971% | 170,927.46 | 0.00316330% |

## Negative control

Replace the base case's annual joint distribution with the product of the two country marginals and run the same three-year capped accumulation. The control preserves both countries' annual and term payout marginals within `1e-12` and reproduces the independently configured `adb-independent` term law.

The benchmark must accept the control's US$10,063,513.35 expected loss and reject all four joint-tail metrics against both sets of base-case references. Joint attachment falls from 4.41378% to 2.71564%. Joint exhaustion falls from 0.00316330% to 0.00039239%, an **8.06× understatement**. Both control expectations passed in the recorded run. This shows how a model can reproduce expected portfolio loss while missing the effect of dependence on joint payouts.

These checks establish classical numerical parity for the five synthetic bond scenarios in the published brief. The organizer's two annual World Bank event-loss-table cases require separate validation. Archived quantum evidence is retained privately.


## Official qjlb checker

The external runner covers the five three-year bond cases and the annual World Bank event-loss-table cases `kaz-kgz-base` and `tjk-uzb-base`. It invokes QuantAssess through `team_solver.py` and checks each response with the organizer’s `qjlb` validators and metric tolerances. The bond path uses QuantAssess’s exact dynamic program. The ELT path sums annual event rates weighted by per-event losses and layer payouts. Both paths run on a classical CPU.

Obtain the organizer’s `adb-challenge-quantum-joint-loss-scenario-public-main.zip` from the challenge materials. Use the original archive with SHA-256 `89d4139f809c316294b6115f115724b2af2304cba1992774e2d5086e49f7c79b`. Install this repository’s `requirements.txt` and any dependencies specified by the official package.

```bash
python -m quantassess.official_benchmark --archive /path/to/official.zip
```

The command writes `review-output/official-benchmark.json` with the archive digest, per-case checker status, candidate estimates, reference values and tolerances. It exits nonzero if validation fails or a metric falls outside tolerance. The archive and dataset remain external to this repository.

The adapter also supports the official invocation from a checker case directory. Set `QJLB_SOURCE_ROOT` to the verified package’s `src` directory, or install the verified package, and run:

```bash
python /path/to/jointloss-adb/team_solver.py --request request.json --output result.json
```

The official seven-case run is pending access to the pinned archive. The self-contained Table 5 benchmark above can run independently.

## Scope of the official checker

The instructions above describe a separate seven-case check. They do not reproduce the prior provisional 13-case evaluation-v1 result cited in the project README. This snapshot includes a [team-prepared sanitized report extract, per-case CSV and recorded replay result](../dist/official-parity-linux/README.md). The frozen 13-case replay bundle and original full report remain private. These records preserve the provisional status and do not turn the separate seven-case command into a reproduction of the historical 13-case run.
