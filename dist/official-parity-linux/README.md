# Historical evaluation-v1 evidence

These are **team-prepared extracts of a prior provisional run**, not organizer acceptance or independent execution attestations. The frozen 13-case inputs, original full report and runnable replay bundle remain private. Publishing these records does not make the 13-case study independently reproducible from this repository.

| File | What it records |
|---|---|
| [report-public.json](report-public.json) | Selected fields from the saved evaluator report: protocol and review status, environment versions, track verdicts and ratios, and per-case method verdicts, normalized errors and median times. |
| [summary.csv](summary.csv) | All 78 case/method rows from the saved summary: 13 cases × six methods. No input values or reference payouts. |
| [validation-results.json](validation-results.json) | The separate recorded 26 November replay result: 13 fingerprints, 13 solver cases and 65 metric comparisons passed. |
| [provenance.json](provenance.json) | SHA-256 hashes computed from the actual original compressed and decompressed report bytes and the published extracts. |

## Historical evaluation

The run covered seven public cases and six team-generated holdouts, with ten repeats and 8,192 baseline samples. All 13 team cases passed across 130 team runs and 65 metric cells. The worst team normalized RMSE was 6.418833166899991e-13. The recorded geometric team/exact time ratios were 1.00389541412417 for ADB DRB and 1.0087175692180368 for World Bank ELT; ratios above one are slightly slower.

The report retains `protocol_eligible: true`, `ranking_status: provisional_pending_execution_review` and `verification: code_review_required`. Protocol eligibility is not execution approval. These results concern classical CPU execution and establish no quantum advantage.

The public JSON is a field-selected extract. Commands, local paths, case input structure, tolerances, exact references, estimates, raw errors, per-run payloads and seeds are excluded. Normalized errors and timings are copied without recomputation or alteration. The CSV includes all six methods, including failed accuracy verdicts.

The source archive hash is computed from the bytes used for this extraction, rather than copied from an older narrative. A hash identifies bytes; without the original, it does not independently authenticate execution. The original remains intact privately.

## Separate recorded replay

`validation-results.json` records one fresh-process frozen-solver replay per case, 13 matching fingerprints and 65 metric comparisons, plus the scope of the recorded focused tests. It is historical evidence, not a new run performed for this publication. It does not repeat the 130-run timing study or the full release suite.

The [seven-case checker instructions](../../docs/reviewer-benchmark.md#official-qjlb-checker) describe a separate check requiring the external official archive. They do not reproduce this 13-case record. The public Table 5 benchmark can be rerun using the [evidence index](../../docs/EVIDENCE_INDEX.md).
