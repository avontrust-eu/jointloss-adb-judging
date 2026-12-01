<div align="center">

# QuantAssess

**Exact joint-loss inference for catastrophe risk, with quantum experiments held up against a known answer.**

Our entry for the ADB Quantum Joint Loss Challenge

![Prior full-project tests: 159 passed](https://img.shields.io/badge/prior%20full%20project%20tests-159%20passed-brightgreen)

The test badge records the prior full-project run; it is not a test run of this reduced snapshot.
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![Quantum advantage](https://img.shields.io/badge/quantum%20advantage-not%20claimed-lightgrey)
![License](https://img.shields.io/badge/license-all%20rights%20reserved-lightgrey)

</div>

> **Read this before anything else.** We do not claim a quantum advantage, and nothing in this repository establishes one. The losses are synthetic. For the model we studied, exact classical inference is still the method we would use in practice. Every result below comes with the scope it was measured in, including the ones that went against us.

## Evidence at a glance

| Result | Evidence | What a judge can check |
|---|---|---|
| Table 5: 25/25 cells | [Result JSON](dist/reviewer-benchmark.json) · [reproduce](docs/reviewer-benchmark.md) | Public benchmark, 75/75 comparisons against each reference and the dependence-removal negative control. |
| Prior provisional evaluator: 13/13 | [Report extract](dist/official-parity-linux/report-public.json) · [CSV](dist/official-parity-linux/summary.csv) | Historical verdicts, normalized errors and timings; execution and code review remain pending. |
| Recorded replay: 13 fingerprints, 65 metrics | [Replay result](dist/official-parity-linux/validation-results.json) | A later recorded private replay, not a public runnable 13-case bundle. |
| Terminal sampler and tuned baselines | [Sampler summary](dist/terminal-sampler/benchmark.md) · [comparison CSV](dist/tuned-baselines/comparison.csv) | Statistical results and their stated budgets. |
| IBM Kingston | [Hardware evidence](research/hardware/README.md) | Team-prepared summaries with original C2/C3 failures and follow-up C3 results; no matched provider receipt. |

See the [claim-to-result index](docs/EVIDENCE_INDEX.md) for commands and scope, and [SHA256SUMS.json](SHA256SUMS.json) for published-file integrity. Run `python verify_manifest.py` to check the hashes.

## Contents

- [The short version](#the-short-version)
- [What we were asked to do](#what-we-were-asked-to-do)
- [How the project fits together](#how-the-project-fits-together)
- [Results](#results)
- [Try it yourself](#try-it-yourself)
- [Kingston v5 judge package](#kingston-v5-judge-package)
- [IBM Kingston hardware summary](#ibm-kingston-hardware-summary)
- [Why the solver is built the way it is](#why-the-solver-is-built-the-way-it-is)
- [Repository layout](#repository-layout)
- [What is still open](#what-is-still-open)
- [Phase 2 features](#phase-2-features)
- [Data sources, AI usage and license](#data-sources-ai-usage-and-license)

## The short version

This is a selected public judging snapshot. Private inputs, frozen robustness cases, the runnable 13-case replay bundle and original full evaluator report, raw hardware records, notebooks, commercial plans and source-repository history are excluded. A sanitized historical evaluator extract, per-case summary and recorded replay result are included; they do not make the private 13-case run independently reproducible.

We model joint losses from earthquake and precipitation shocks for a synthetic portfolio of two countries. The first thing we built was an exact classical answer, and we kept it as the yardstick for everything else. Importance sampling, scrambled Sobol sequences, tensor networks, amplitude-estimation simulations and a run on a real IBM machine all get measured against that answer.

Here is what came out of it:

- **The classical methods did the heavy lifting.** Tuned importance sampling had the lowest error in all 30 both-exhaustion and stop-loss cells.
- **Prior provisional evaluator result.** 13 of 13 cases agreed, with a worst normalized RMSE of 6.42e-13. The [historical report extract and replay record](dist/official-parity-linux/README.md) preserve the pending execution and code review status; frozen inputs remain private.
- **The quantum side stayed small and honest.** Ideal amplitude estimation reached 1.45% error at 1,062,912 state-preparation calls. The original 22 November Kingston run failed C2/C3; a later shallower C3 circuit passed three jobs on 28 November UTC. C2 remains unresolved.
- **We kept the unflattering results in.** The hybrid router recorded `hybrid_advantage: false`; the original hardware run failed its probability-interval checks, and subsequent work has not established a C2 pass.

## What we were asked to do

The Asian Development Bank's Quantum Joint Loss Challenge asks how well quantum methods can handle losses that hit more than one country at once. We worked from the public challenge brief, including its Table 5, and built our own model from it. We never had the confidential ADB payout tables, and we did not use them.

Our model covers two countries, five scenarios and five targets. Targets include both-exhaustion, stop-loss and expected loss. Because the inputs are synthetic, nothing here is a statement about real bonds or real prices.

## How the project fits together

The design is simple on purpose. The exact answer sits in the middle, and everything else is checked against it.

```mermaid
flowchart TD
    A["Synthetic two-country model"] --> B["Exact reference: convolution, dynamic programming, tensor contraction"]
    B --> C["Classical samplers: MC, strata, tuned importance sampling, scrambled Sobol"]
    B --> D["Ideal quantum studies: amplitude estimation, 41-qubit oracle compiled on CPU"]
    B --> E["Noise study: 8-qubit finite-shot simulation"]
    B --> F["IBM Kingston: 19-qubit joint attachment, 3-qubit rain"]
    B --> G["Official evaluator and same-host timing"]
```

If a method disagrees with the exact reference, the method is wrong, not the reference. That rule made the rest of the work a lot easier to trust.

## Results

### The headline table

| What we tested | What happened | Scope and caveats |
|---|---|---|
| Four classical methods on 5 scenarios × 5 targets × 3 path budgets | Tuned importance sampling has the lowest exact-variance RMSE in all 30 both-exhaustion and stop-loss cells and wins 40 of 75 cells overall. Scrambled Sobol wins 31 of 75. | A win means the lowest RMSE among the four methods in that cell. See the [comparison CSV](dist/tuned-baselines/comparison.csv) and the protocol. |
| Prior provisional evaluation-v1 result (historical extract) | 13/13 cases passed (7 public + 6 generated holdouts), 130 team runs, 65 metric cells, `protocol_eligible: true`. Worst normalized RMSE: 6.42e-13. Geometric team/exact time ratios: 1.0039× ADB DRB and 1.0087× World Bank ELT. | Provisional pending execution review and code review. The [sanitized report, CSV and replay record](dist/official-parity-linux/README.md) are available; the frozen inputs and original full report remain private. The [official checker instructions](docs/reviewer-benchmark.md#official-qjlb-checker) describe a separate seven-case check. |
| Terminal sampler | **0.022%–0.075% relative RMSE** across 25 cells at 4,096 draws over 256 seeds. | [Terminal sampler benchmark](dist/terminal-sampler/benchmark.md). |
| Timing against the reference solver, same host | Measured wall time was 10.4% and 12.7% lower on World Bank ELT across two seeds, using the geometric mean of three paired case medians per seed. ADB DRB was a tie, with each side winning one seed. | Sequential runs on one host; prior timing result, with detailed reports retained privately. No cross-host speedup claim. |
| Adversarial test suite | 26,220 assertions passed. Four independent derivations agree to within 4.09e-13 relative. | 220 valid configurations, and 50 of 50 invalid inputs rejected. Detailed verification records are retained privately. |
| Hybrid router | `hybrid_advantage: false`. Scrambled Sobol wins all 15 expected-loss cells in the four-method comparison. | 15 expected-loss scenario and budget cells. We kept this next to the positive results on purpose. Selected classical comparison data are included; detailed verification records are retained privately. |
| IBM Kingston hardware | 20 jobs, 192 QPU seconds. Checks C1, C4 and C5 passed. C2 and C3 failed. | Historical hardware summary only; raw records are excluded. Follow-up C3 passes are described below; C2 remains unresolved. |

### Base-case numbers

All of these are for the base case, with both countries exhausted, in the synthetic three-year model.

| Result | Value | Scope |
|---|---:|---|
| Exact both-exhausted probability | 0.00316330% | Synthetic three-year model |
| Tuned importance sampling, relative RMSE | 3.36% | Exact variance prediction at 139,264 paths |
| Saved short-schedule ideal QAE, relative RMSE | 10.95% | Revision 12, 64-repeat record |
| Deep ideal QAE, relative RMSE | 1.45% | Separate 1,062,912-call schedule |
| Ratio-1.5 ideal QAE, mean relative RMSE | 1.25% | Separate 15-cell study |
| IBM hardware attachment accuracy criterion | Failed | Separate 19-qubit experiment |

Importance sampling needs a tuning pass first, which enumerates one million annual triples per scenario. Our comparison leaves that setup cost out, and it also leaves out hardware runtime. So the table says something about statistical error, not about end-to-end speed. Further validation remains open.

### Counting queries fairly

Comparing quantum and classical methods only makes sense if you count the same thing. We count queries, and the unit differs between experiments, so the columns below should not be added together.

| Experiment | Query primitive | Schedule | Calls per estimate |
|---|---|---|---:|
| Revision 12 short ideal QAE | A or inverse A | 2,048 shots, powers 0, 1, 2, 4, 8, 16 | 139,264 |
| Revision 12 deep exhaustion | A or inverse A | 2,048 shots, short powers plus 32, 64, 128 | 1,062,912 |
| Registered 8-qubit noise study | Objective oracle | 376 shots, powers 0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60 | 202,664 |
| Tuned classical comparison | Three-year term path | 1,024, 16,384 or 139,264 paths | Set per row |

A shot at power k costs 2k+1 applications of A or its inverse in Revision 12. In the noise study the same shot costs 3k+1 objective-oracle calls. That gives 376 × (3 × 176 + 11) = 202,664 for the noise study. An earlier archive says 202,752, and that figure is a mistake we found and documented, not a second result. The tested calculation lives in [query_accounting.py](quantassess/query_accounting.py).

### What did not go well

We think a README should say this part out loud.

- **The hybrid router found no advantage.** It records `hybrid_advantage: false`, and plain scrambled Sobol sampling won every expected-loss cell.
- **The original 22 November hardware run failed two checks.** The probability intervals on IBM Kingston did not contain the exact values.
- **The big noise expansion stopped early.** The 140-cell run ended before finishing a single cell, because the density-matrix workers each used more than 1.3 GiB. The schedule through Grover power 255 also failed its statistical criteria at both rates we tried.
- **One archived number was wrong.** The 202,752 query count mentioned above.
- **Old timings cannot be compared.** Our earlier v4 timings came from a different host, so we do not use them.

## Try it yourself

You need Python 3.12. The commands below run on CPU.

### 1. Install

```bash
python -m pip install -r requirements.txt
```

The base install is small: `numpy==2.3.5`, `scipy==1.17.0` and `psutil==7.2.2`. A few extras add more:

| Extra | What it adds | Install |
|---|---|---|
| `review` | Qiskit 2.6.2 and Qiskit Aer 0.17.2 for the circuit work | `pip install -e ".[review]"` |
| `test` | pytest | `pip install -e ".[test]"` |

### 2. Reproduce the benchmark

```bash
python -m quantassess.reviewer_benchmark
```

This reruns the five synthetic DRB scenarios and prints a Markdown report. It also saves Markdown and JSON reports under `review-output/joint-loss-benchmark/`. If any check fails, it exits with an error, so you can use it in a script.

The [reviewer report](docs/reviewer-benchmark.md) cross-checks all 25 Table 5 metric cells three ways: capped annual convolution, exact dynamic programming and exact tensor contraction. As a negative control, we keep each country's payout distribution and the expected portfolio loss, and remove only the dependence between countries. All four joint-tail checks catch the damage, which tells us the checks can actually fail.

### 3. Reproduce the terminal sampler

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m quantassess.terminal_benchmark --budget 4096 --repeats 256 --seed-start 2026114000 --bridge-repeats 32
python -m unittest discover -s tests -p 'test_terminal_sampling.py'
```

See the [terminal sampler protocol](docs/terminal-sampler.md) and [saved summary](dist/terminal-sampler/benchmark.md). Exact target means are part of proposal setup; direct exact inference remains faster. The complete release check and archived pipelines require files excluded from this snapshot.

## Kingston v5 judge package

The [lightweight judge ZIP](submission/QuantAssess-Judge-Package.zip) includes the v5 results, supplied preregistration notes and plan, and a NumPy-only check of the ideal probabilities for the 19-qubit joint-attachment circuit and the three-qubit rain circuit.

The v5 report records 578 QPU seconds. C1 passed with dynamical decoupling and twirling, and C4 demonstrated rain amplification. C2 missed the joint-attachment reference (best corrected estimate 18.4% ± 1.8 percentage points against 4.41%). C3 missed its interval criterion (best estimate 1.850%, with an interval of 1.764%–1.937% against 1.698%). See the [later follow-up](#follow-up-hardware-summary-2829-november-2026) for three C3 passes with a shallower circuit. Full C2 remains unresolved.

The v5 report uses a 600-second allowance and records C5 as passed. The supplied plan text lists 450 seconds and has a different SHA-256 from the digest in the source notes. The supplied plan therefore does not independently verify the reported v5 budget criterion.

### Stage-wise state preparation

![Raw register marginals and retained signal across the three circuit stages.](submission/kingston-v5-figures/fig1_state_preparation.png)

### Rain amplitude amplification

![Three-qubit Grover amplification compared with a same-depth control without the oracle.](submission/kingston-v5-figures/fig2_amplification.png)

## IBM Kingston hardware summary

On 22 November we ran two circuits on IBM Kingston: a 19-qubit joint-attachment circuit and a separate 3-qubit rain circuit that uses Grover powers to amplify a small probability. We ran each in two configurations, plain, and dynamical decoupling with twirling. In total that was 20 jobs and 192 QPU seconds.

Success was defined before the run, as five checks:

| Check | What it asks | Outcome (both configurations) |
|---|---|---|
| C1 | Does the 19-qubit register keep its signal? | Passed |
| C2 | Does the joint-attachment probability interval contain the exact value? | Failed |
| C3 | Does the rain probability interval contain the exact value? | Failed, although both point estimates met the 15% error threshold |
| C4 | Does the rain circuit amplify? | Passed, at about 27.5× (plain) and 21.5× (dynamical decoupling plus twirling) |
| C5 | Did total QPU time stay under 450 seconds? | Passed, at 192 seconds across both configurations |

The reference values for those two events, computed exactly, are 0.04413776873 for the joint attachment and 0.01698289480 for rain. The rain circuit used Grover powers 0, 1, 2, 3, 4 and 6.

So what does this show? The circuits ran on a physical device and kept the signal we hoped to see. It does not show validated probability estimation, because the intervals missed the exact values, and it does not show a quantum advantage. Raw hardware counts, job identifiers, circuit payloads, notebooks and workflow links are excluded from this public snapshot. This is a hardware summary, not an independently replayable evidence bundle.

### Hardware evidence

[Evidence index](research/hardware/README.md) · [C3 result extracts and summary](research/hardware/c3-replication-summary.csv)

The linked files are team-prepared redacted record and workflow excerpts, not IBM-issued receipts or independent attestations. Raw records remain private. The evidence index states the redactions and provenance limits.

### Follow-up hardware summary, 28–29 November 2026

These later experiments are separate from the original 22 November study. Its 20 jobs, 192 QPU seconds and C1–C5 outcomes remain the historical record.

**C3 passed in three separate Kingston jobs on 28 November UTC. The third started about 11 hours after the second.** A shallower, equivalent three-qubit deferred-flag circuit was used. The exact rain probability is 1.69828948%; each job used 37 QPU seconds.

| Run | Estimate | 95% profile interval |
|---|---:|---:|
| 28 November, first pass | 1.69353586% | 1.67055795%–1.71632165% |
| 28 November, same-day repeat | 1.69936986% | 1.67680380%–1.72173756% |
| 28 November, third run (UTC) | 1.70334685% | 1.68032195%–1.72617959% |

The first two passes were about 18 minutes apart. The third started at 20:40 UTC (29 November, 4:40 a.m. Singapore time). C3 replication across two UTC dates remains unestablished. The original paired circuit missed C3 in the first two jobs; its third interval covered the reference but its fit diagnostic was poor.

**C2 remains unresolved.** Original and compact full-C2 circuits missed interval coverage against the 4.413776873% reference. Ten further full-C2 attempts also missed. A reduced earthquake control passed against its separate reduced reference; a frozen four-qubit terminal C2 measurement missed its acceptance range. An isolated-rain diagnostic failed its clean-control gate. These controls do not establish a full C2 pass.

Noiseless replay of the archived original and compact instruction streams agreed with the exact references. This does not resolve the hardware bias, whose cause remains unisolated between preparation, attachment logic and readout. These follow-ups do not establish full-oracle validation or quantum advantage.

## Why the solver is built the way it is

The submission solver, `team_solver.py`, reads a JSON request and writes a JSON response. It is deliberately boring, and most of the effort went into what it does not import.

On the ADB DRB path it uses only the standard library. It imports neither NumPy nor the official `qjlb` package when it runs. We measured why: loading `scipy.stats` and `scipy.linalg` through those packages cost more than the whole calculation. On our reference pod NumPy alone took about 0.15 s, and the scipy imports pushed it to about 0.50 s, against roughly 4 ms of actual arithmetic. For the same reason it parses its arguments by hand, since `argparse` alone costs about 9 ms in every fresh process the harness starts.

NumPy is imported lazily, and only on the World Bank ELT path, which reads catalogues of around 420,000 rows. The official package is still used by the test suite and by the parity and head-to-head runs.

None of this is about quantum methods. It is ordinary startup-cost engineering, and we mention it because the timing comparison above measures whole processes.

## Repository layout

| Path | Public contents |
|---|---|
| `quantassess/` | Model, solver, sampling and benchmark modules |
| `tests/` | Terminal sampler and Table 5 rounding tests |
| `config/` | Table 5 reference and review thresholds |
| `requirements/` | Dependency sets |
| `docs/` | Claim-to-result evidence index, reviewer benchmark and terminal sampler instructions |
| `dist/` | Selected saved benchmark and comparison summaries |
| `team_solver.py` | Solver for the public qjlb JSON contract |

### Environment

The Table 5 CPU reproduction used an AMD EPYC 9V74, Python 3.12.14 and one BLAS, OpenMP or MKL thread. The separate RunPod evaluator runs used Python 3.12.11. The 19 November experiments were CPU simulations with Qiskit 2.6.2 and Qiskit Aer 0.17.2. The 22 November IBM Kingston run used physical hardware.

## What is still open

We would rather list the gaps than have you find them.

- **The inputs are synthetic.** The model covers two countries, five scenarios and five targets.
- **Noise validation is narrow.** It covers only the 8-qubit adb-base, both_exhausted case. Other scenarios and objectives have not passed it.
- **The 41-qubit oracle is not validated end to end.** The coherent annual-to-three-year capped-adder oracle passed CPU compilation and component truth-table and classical-enumeration checks. Full-circuit statevector validation and hardware validation are still open.
- **State preparation is classical.** It loads a term law that was computed classically.
- **MPS results are classical simulations.** The 48-qubit GHZ case is a low-entanglement control, not evidence of anything quantum.
- **Simulators are not hardware.** Ideal resampling and simulator results are not hardware validation.
- **Four items remain for later work.** Contract-specific precipitation calibration, independent specialist certification, revised CUDA parity and full-oracle hardware validation.

Quantum advantage remains unestablished, and exact classical inference remains the preferred operational method for the model studied. 

## Phase 2 features

These post-submission updates are separate from the Phase 1 results above.

- **Cross-border sensitivity.** A two-country synthetic study reproduces all five frozen ADB base targets and tests how shared earthquake frequency, severity dependence, common rainfall and cross-peril timing affect stop-loss. It checks whether each country's payout distribution stays fixed to distinguish dependence-only changes from broader sensitivity. This update also fixes the full release check in the development repository.
- **Faster exact DRB inference.** In the warm RunPod ADB Base benchmark, median wall time was 0.150 ms for the integrated `pure_drb`, 0.243 ms for QuantAssess `exact_dp` and 0.338 ms for the comparison solver. All five outputs agreed across all five published three-year scenarios. Full source-tree provenance remains unverified, and first-quote latency was unmeasured.

## Data sources, AI usage and license

### Data sources

This repository includes or refers to third-party data for research and survey purposes. Inclusion does not imply endorsement by the providers, and each source stays under its own terms.

1. Asian Development Bank, [Quantum Joint Loss Challenge brief](https://challenges.adb.org/en/challenges/quantum-joint-loss-challenge), including Table 5.
2. Asian Development Bank, Kyrgyz Republic (KGZ) and Tajikistan (TAJ) catastrophe bond prospectuses and related public offering materials.
3. Asian Development Bank, official `adb_terms.json` from the `joint-loss-baseline` v0.5.0 release.
4. World Bank, Evaluating the Impact of Disasters (ELT) data, including `seismic.npz` and `flood.npz`. Frozen-set rows marked `NOT_COMPUTED_ELT_NEEDS_OFFICIAL_MODEL` were not computed with an official ELT model.
5. U.S. Geological Survey, ComCat earthquake catalog.
6. International Seismological Centre, ISC-GEM Global Instrumental Earthquake Catalogue.
7. U.S. NOAA, Global Historical Climatology Network (GHCN).
8. ERA5 reanalysis data, accessed through Open-Meteo.
9. NASA Global Precipitation Measurement mission, IMERG.

Other datasets listed in `resources.csv` were candidate sources only. Listing one does not mean we obtained or used it, and confidential ADB payout tables were never obtained or used.

### AI usage

We used AI tools during this project, for code drafting, test writing, documentation, literature organisation and review of materials. AI did not produce any reported numerical result. Every number in our reports comes from code we ran, from the official evaluator output, or from IBM hardware job records, and raw records are retained privately rather than included in this public snapshot. Team members reviewed all submitted content and take responsibility for it.

### License

All rights reserved. Use, reproduction, modification and distribution need prior written permission, except where applicable law allows. Third-party materials stay under their providers' terms. See [LICENSE](LICENSE).
