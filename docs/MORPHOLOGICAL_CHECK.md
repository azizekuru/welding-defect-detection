# Paired bounded morphological detail check

Development only: 12 existing queries from the earlier refinement check,
current full correction + CLAHE 2.0 versus bounded 5x5 detail enhancement.
Each condition/image is requested twice: 48 fresh tasks, including fresh controls.
Historical predictions are never substituted for these requests. Resume reuses
successful tasks from this exact new run only. A failed 503 may add attempts.

Fixed model: Gemini 3.5 Flash-Lite. Four fixed whole-image references, their
labels, prompt and generation settings are unchanged. Only the final native
query PNG changes. No direct-addition variants, 9x9 variants, residual maps,
review images, query annotations, crops or query labels are sent.

The processor recomputes all 130 photographs and 104 residual maps and verifies
their exact hashes before the request protocol is prepared. Control wire bytes
must match the prior full-processing request. Within a repeated pair, both wire
payloads are identical: repeat labels exist only in local metadata. Distinct
logical task keys force two actual calls despite identical body hashes.
The schedule uses two rounds with fixed-seed shuffled image and condition order.

Images: dev_001, dev_004, dev_006, dev_008, dev_009, dev_012, dev_013, dev_020,
dev_026, dev_027, dev_029, dev_030. Four pore-positive, six deposit-positive,
ten discontinuity-positive, six stain-positive and two annotation-negative
images. This repeatedly examined, selected subset is not a new test set.

Report all four condition/repeat rows, per-class TP/FP/FN, precision, recall,
F1, exact label sets and binary metrics. The paired report includes images
whose class decisions were fixed/broken by bounded processing in each repeat,
and disagreement between repeated identical requests. Focus on pore/deposit
false alarms and misses without hiding other classes. Do not choose the best
repeat or combine per-class winners after inspecting labels. Averaging two
scores does not create 24 independent images; two repeats do not reliably
estimate population variance. Provider model versions are retained in records.

```powershell
python scripts/run_morphological_check.py --prepare-only
python scripts/run_morphological_check.py --dry-run
python scripts/run_morphological_check.py
```

Preparation and dry run read no key and send no API requests. The real run uses
the established hidden-key entry and retry/resume engine. Keep API keys out of
chat and version control. Run the same command after interruption to resume.
All 48 successful logical tasks are required before evaluation.

Outputs: `outputs/morphological-check-inputs-v1` and
`outputs/gemini-3.5-morphological-check-v1/{evaluation,paired_report}`.
