# IBM Kingston evidence extracts

**Team-prepared redacted extracts. These are not IBM-issued receipts, IBM platform screenshots or independent attestations.** The source material is project runner JSON and contemporaneous workflow output. Estimates and confidence intervals are team analysis.

| Run | Result extract (both variants) | Redacted submission/time log |
|---|---|---|
| First pass, 28 November UTC | [C3-01](c3-01.json) | [Log excerpt](c3-01-log.txt) |
| Same-day repeat, 28 November UTC | [C3-02](c3-02.json) | [Log excerpt](c3-02-log.txt) |
| Third run, 28 November UTC | [C3-03](c3-03.json) | [Log excerpt](c3-03-log.txt) |

[Machine-readable C3 summary](c3-replication-summary.csv). Probability values in JSON and CSV are fractions, not percentages.

## What these files support

The archived runner output reports three submissions to IBM Kingston and 37 QPU seconds per paired job. Each paired job includes original and deferred-flag circuits and calibration; 37 seconds is not a per-circuit runtime.

The deferred-flag C3 estimates and 95% profile intervals agree with the README. All three cover the project exact reference 0.016982894800245174. Both circuit variants are retained in the result extracts: the original variant failed C3 in the first two jobs. Its third interval covered the reference but the fit diagnostic was poor (p approximately 9.19e-6). The original 22 November C1–C5 results remain a separate historical summary in the [project README](../../README.md#ibm-kingston-hardware-summary).

The first two record extracts were checked against both archived JSON and workflow output. The third was extracted from its workflow output. Log timestamps are runner timestamps, not certified QPU start/stop timestamps. No fit was rerun.

## Redactions and limits

Job identifiers, private repository/workflow/artifact links, quota/account details, credential environment declarations, physical mapping, circuit plans, calibration and raw histograms are omitted. Retained submission and QPU-time lines preserve their original timestamps and numeric runtime; job IDs/tags are replaced with explicit redaction labels. All other workflow lines are omitted.

These files improve traceability but do not independently establish execution on the provider. A genuine redacted IBM platform export or screenshot, privately matched to each original job identifier, is still needed for stronger provider-origin evidence. None is supplied or reconstructed here. Original records remain private for authorized review.

All three C3 jobs occurred on 28 November UTC. C3 replication across two UTC dates remains unestablished. C2 remains unresolved. No full-oracle validation or quantum advantage is established.
