# Bilateral + CLAHE: fixed 26-query development expansion

The eight-query pilot produced 8/8 correct binary decisions with bilateral +
CLAHE and 4/8 complete label matches. Macro F1 was 0.758 versus original 0.760
and CLAHE 0.706 on those same eight queries. It is therefore worth expanding,
but the binary result does not establish perfect defect classification.

## Conditions and reuse

| Query condition | Total answers | Reused answers | New tasks |
| --- | ---: | ---: | ---: |
| Original | 26 | 26 | 0 |
| CLAHE | 26 | 26 | 0 |
| Bilateral -> CLAHE | 26 | 8 | 18 |
| Total | 78 | 60 | 18 |

No new sharpening condition is requested in this expansion. Its pilot results
remain preserved as another candidate, especially for pore detection. The other
prepared enhancement and edge/morphology methods remain development candidates.

Filters, four reference images, reference labels/order, prompt, native dimensions,
requested model and generation settings remain exactly as in the chain pilot.
The bilateral filter is diameter 3, sigmaColor 10, sigmaSpace 1, followed by
CLAHE clip 2.0 and a 4-column by 2-row grid. No parameter tuning occurs here.
Reference images are original in every request. Query labels, source names,
annotation boxes, previous predictions and review sheets are never sent.

The original/CLAHE 26-query baseline and all 32 chain-pilot responses must be
complete and validated before any new request. Matching query/context hashes,
model/prompt/settings, source-config hashes and immutable seed record hashes
guard reuse and resume. A different reference or modified input refuses resume.
Previous runs are never overwritten; the expansion has a separate output folder.

## Run

```powershell
python scripts/run_bilateral_development.py --dry-run
python scripts/run_bilateral_development.py
```

The dry run validates files and cache without reading a key, sending requests or
writing outputs. The actual run needs 18 new successful answers; retry attempts
can increase request count. Each new request contains five images: four labelled
references and one unlabelled query. Free quota availability is not assumed.
HTTP 429 stops. Limited transient retries are recorded. Repeating the actual
command resumes and skips successes. No model or billing change is performed.

Output: `outputs/gemini-3.5-bilateral-development-v1`.
`evaluation/` contains the complete matched 26-query, three-condition metrics.
`subset_evaluation/` contains per-class and aggregate results for:

- `chain_pilot_8`: the eight queries already evaluated under the chain;
- `additional_18`: the remaining eighteen queried under the chain for the first time;
- `all_26`: the combined paired original/CLAHE/bilateral+CLAHE comparison.

The eight-query pilot includes all four pore-positive non-reference development
images. Therefore **additional_18 has no pore-positive examples** and cannot
measure pore recall. Recall is displayed as n/a in the per-class Markdown table
when support is zero. Macro F1 still averages all four classes with the existing
zero-division F1=0 convention; compare methods within the same subset, not macro
scores across subsets with different supports. The full 26-query comparison is
the primary development result. Always inspect FP/FN, class supports and complete
label matches alongside binary/balanced accuracy and macro F1.

These remain selected development images, not independent test data. All explored
groups, their paired crops and duplicates, reference images and the earlier
evaluated holdout remain excluded from the future independent test.
