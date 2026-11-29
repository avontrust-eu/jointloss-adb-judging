# QuantAssess Python package

This public snapshot includes the classical joint-loss model, solver, benchmark modules and bounded quantum simulation utilities.

Run from the repository root with Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m quantassess.reviewer_benchmark
```

## Terminal sampler

`terminal_sampling.py` adds a defensive multi-target terminal sampler and a conditional annual bridge. `terminal_benchmark.py` compares sampling methods while reporting setup costs separately.

```bash
python -m quantassess.terminal_benchmark --budget 4096 --repeats 256 --seed-start 2026114000 --bridge-repeats 32
python -m unittest discover -s tests -p 'test_terminal_sampling.py'
```

See the [protocol](../docs/terminal-sampler.md) and [saved summary](../dist/terminal-sampler/benchmark.md). The proposal uses an exact terminal law and exact target means; direct exact inference remains faster and is the operational reference.

The full release check is unsupported in this public snapshot because its archived inputs, full-release manifest and complete regression suite are excluded. The separate public-file integrity manifest can be checked with `python verify_manifest.py` from the repository root. The [project README](../README.md) identifies which results are historical summaries and which benchmarks can be reproduced here.
