# Background correction + CLAHE: 26-query development expansion

The selected twelve-query diagnostic gave macro F1 0.735 for background+CLAHE,
versus original 0.684, CLAHE 0.705 and bilateral+CLAHE 0.677 on the same queries.
Deposit recall improved to 5/6 but one of two annotation-negative queries was
called positive. These tradeoffs motivate expansion, not a final selection.

## Fixed matched conditions

| Condition | Total answers | Reused | New tasks |
| --- | ---: | ---: | ---: |
| Original | 26 | 26 | 0 |
| CLAHE | 26 | 26 | 0 |
| Bilateral -> CLAHE | 26 | 26 | 0 |
| Background correction -> CLAHE | 26 | 12 | 14 |
| Total | 104 | 90 | 14 |

Background estimation remains Gaussian sigma `max(2,height/4)`, followed by
`clip_round(original - background + 128)` and CLAHE clip 2.0, grid 4 columns x
2 rows. This branch does not include bilateral. Existing native PNG pixels are
recomputed against that recipe. Settings are not changed after the pilot.

The four original references, their labels/order, prompt, requested model
gemini-3.5-flash-lite and generation settings remain fixed. No reference is
evaluated as a query. No query labels, source filenames, annotation boxes,
review composites or earlier model predictions are supplied to the model.
Each new request has four labelled original reference photographs and one
unlabelled processed query photograph, as in preceding runs.

All 78 responses in the three-condition bilateral development run and all 48
responses in the twelve-query background pilot must validate before requesting
anything. Reused responses must match query bytes, full reference context and
model/settings. Their raw bytes and source config hashes are recorded. New
responses and attempt history go into a separate folder. An altered context,
recipe/input or conflicting cached source answer refuses incompatible resume.

## Run and outputs

```powershell
python scripts/run_illumination_development.py --dry-run
python scripts/run_illumination_development.py
```

Dry run reads no key, writes no files and makes no requests. The actual run
requires fourteen new successful responses; recorded transient retries can
increase request count. HTTP 429 stops; repeating the same command resumes and
skips successes. No model/billing switch is performed. Quota is not assumed.

Output: `outputs/gemini-3.5-illumination-development-v1`.
`evaluation/` contains the complete 26-query four-condition evaluation.
`subset_evaluation/` reports `illumination_pilot_12`, `additional_14`, `all_26`
separately, with class supports and precision/recall/F1, exact label matches,
macro F1 and binary/balanced accuracy. Compare methods within the same subset;
do not compare the earlier selected twelve-query score with a 26-query score.

All four pore-positive and six deposit-positive eligible development images
were included in the selected twelve-query pilot. Therefore **additional_14
has no pore-positive or deposit-positive images**. It can test false alarms for
these classes, but cannot measure their recall. Per-class Markdown recall is
shown as n/a at zero support. Macro F1 still averages all four classes using
the existing zero-division F1=0 convention; supports must be inspected before
interpreting aggregate differences across subsets. The full-26 comparison is
the primary development result.

Only four annotation-negative queries exist in the full comparison, so a single
false alarm has a large effect on specificity and balanced accuracy. Reference
and query selection are development decisions. These scores do not establish
independent generalization, industrial acceptance or statistical superiority.
Provider aliases can change underlying model behavior despite retaining the
requested identifier; returned versions remain in saved responses.

Previous filters and reports remain preserved; this completes the current
four-method comparison rather than automatically finishing development.
Any later independent test must exclude all explored images, reference groups,
paired crops/duplicates and the earlier evaluated holdout.
