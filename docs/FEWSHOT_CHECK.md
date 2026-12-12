# Four-reference development diagnostic

The classical v2 pilot did not adequately improve the classification. This
diagnostic adds labelled visual reference context to the original prompt and
compares against exactly matching saved zero-shot queries. No training occurs.

| Reference | Dataset image-level labels |
| --- | --- |
| dev_011 | All four false: no annotated defect |
| dev_019 | Deposit, discontinuity |
| dev_022 | Discontinuity |
| dev_023 | Pore, discontinuity, stain |

References were selected from the existing development set to cover all four
classes and an annotation-negative case. Their original images and annotation
boxes were visually reviewed. These are dataset annotations, not independently
verified industrial acceptance labels. Boxes can contain surrounding normal
material; especially discontinuity need not mean a completely severed bead.

The six queries remain dev_001, dev_003, dev_004, dev_006, dev_008, dev_013.
Reference IDs and capture groups are separate. Decoded pixels from all paired
crops of the selected ten groups are checked for cross-group duplicates. All
ten selected images already belong to development, not a held-out evaluation.
Query labels are read only by offline evaluation. The request contains four
native original reference photographs and their four-boolean labels, followed
by a single unlabelled query. It contains no source names, annotation boxes,
review sheet, query ground truth or previous model predictions.

Query conditions are original and CLAHE, giving 12 new tasks. Reference images
are the same original photographs in both conditions, so only the query's
processing changes between those conditions. The original class definitions,
requested model gemini-3.5-flash-lite and generation settings are retained;
reference-context instructions and four labelled references are added together.
The comparison measures that added context package, not filtering alone.

The protocol explicitly records `ground_truth_supplied: true` with scope
`reference_examples_only` and `query_labels_supplied: false`. This differs from
the earlier zero-shot protocol. Each query task records a context hash covering
reference labels, image hashes, annotation hashes and instructions. Changes to
references, queries, settings or baseline records prevent incompatible resume.
Successful previous zero-shot queries are comparison data, not cached few-shot
answers: all twelve few-shot answers must be newly requested.

```powershell
python scripts/run_fewshot_check.py --dry-run
python scripts/run_fewshot_check.py
```

Dry run reads no API key and makes no network requests or output writes. The
actual run uses the existing engine's hidden key prompt, separate output folder,
limited recorded transient retries, stop on HTTP 429 and resume behavior.
Twelve successful responses require at least twelve requests; retry attempts
can add requests. Each request now contains five images, so token usage is
higher than the single-image runs. Quota availability is not assumed. No model
or billing-tier switch is performed.

After completion, ordinary offline metrics appear in
`outputs/gemini-3.5-fewshot-v1/evaluation/` and matched zero-shot versus
four-reference results in `matched_comparison/comparison.md`. Inspect deposit
and discontinuity recall, false positives on the two negative queries, macro
F1 and complete label sets. Six selected queries cannot establish general
accuracy, model superiority or a statistically reliable improvement. Provider
model aliases may also change despite retaining a requested identifier.

Any subsequent independent test must exclude all development/reference/query
groups and duplicates, the previously evaluated holdout and other explored
images. Preserve all previous results, including unsuccessful methods.
