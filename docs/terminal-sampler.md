# Shared terminal importance sampling

The sampler uses QuantAssess's exact 100-state terminal distribution to prepare a defensive mixture of the original law and five normalized target contribution laws. One scrambled one-dimensional Sobol net estimates all five metrics. States are grouped by payoff positivity, then ordered by the first target's weighted contribution. This reduces jumps at event boundaries. Proposal weights are fixed at 10% original law and 18% for each target with a nonzero mean.

`TerminalSampler` accepts a normalized finite probability vector and a nonnegative state-by-target payoff matrix. `sample` returns terminal state IDs and ordinary importance weights. `estimate` returns all target estimates. Optional target weights support explicit target-specific experiments. Zero targets are excluded from the contribution mixture. The original-law component preserves support.

`AnnualBridge` reconstructs annual increments conditional on a selected terminal state under the original model. It builds capped-state transition matrices and backward probabilities for horizons from one to ten years. Because the bridge uses the original conditional path law, terminal importance weights also weight the reconstructed paths. The benchmark checks reconstructed payoffs against terminal payoffs.

## Reproduce

Run from the repository root with the base NumPy and SciPy dependencies installed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m quantassess.terminal_benchmark --budget 4096 --repeats 256 --seed-start 2026114000 --bridge-repeats 32 --out review-output/terminal-sampler
python -m unittest discover -s tests -p 'test_terminal_sampling.py'
```

The [saved report](../dist/terminal-sampler/benchmark.md) contains all 25 cells and timing summaries. Individual estimates, runtime samples, source digests and environment are retained in the private project records. The full JSON is excluded from this snapshot; the command above can generate a new local report. Exploratory seed sets preceded the fixed 256-seed validation set.

The shared sampler reached 0.022%–0.075% relative RMSE across all 25 cells at 4,096 draws. Base-case exhaustion reached 0.0594% across 256 validation seeds, and 0.0533% across the first 32. The same run measured lower empirical RMSE than existing annual Sobol and tuned annual IS in all 25 cells. Tuned annual IS receives a separate 4,096-path budget per target. Terminal methods evaluate five targets from one shared 4,096-state draw set. The benchmark checked 655,360 reconstructed annual paths across five scenarios and 32 seeds each.

## Interpretation and next comparisons

The proposal uses exact target means as normalizers. Exact target reduction from the already available terminal law therefore remains the operational reference, and measured exact inference is faster. Proposal construction is valuable for testing sampling methods under matching model information. Runtime tables include model setup, proposal construction, sampling, and conditional path reconstruction separately. Imports are excluded. Model setup is shared across methods and computes both annual and terminal laws, including for the annual comparators. Timing is warm-process wall time on the recorded host.

The implementation uses QuantAssess source. Different proposal details, seeds and execution environments limit comparisons with other implementations. General multi-country dependence models and comparisons on the same host remain future work.
