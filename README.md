# QuantAssess judging snapshot

Run the Table 5 reviewer benchmark:

```sh
pip install -r requirements.txt
python -m quantassess.reviewer_benchmark
```

See [benchmark documentation](docs/reviewer-benchmark.md) and [committed benchmark evidence](dist/reviewer-benchmark.json).

## IBM Kingston hardware result

The IBM Kingston experiment failed the C2 event-probability and C3 rain-interval criteria. A second run produced the same failures. Quantum advantage is unestablished.

## Scope

This public snapshot includes the solver, reviewer benchmark, selected method comparisons and hardware figures. Private robustness cases, raw hardware records, notebooks, proposals, commercial and resource plans, archives and source repository history are excluded. The 13-case replay bundle requires inputs retained privately and is not included here.
