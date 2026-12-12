# Offline development audit

`scripts/audit_development.py` reads the completed 104-response run, verifies raw
responses and input hashes, recomputes metrics and generates a human-only HTML
report for all 26 queries and four references. It makes no API requests and changes
neither source data nor saved responses. Outputs default to
`outputs/development-error-audit-v1`.

The HTML shows per-class precision, recall and F1, persistent errors across four
processing methods, native image dimensions, manual dataset rectangles, and
original/processed manual pore/deposit crops. These annotations and crops are
strictly for offline human inspection; they are not allowed as query inputs.
Reference panels repeat the original photo, with an explicit explanation.

The four methods share query identities, references, prompt and generation settings.
This supports paired development comparisons, not independent accuracy claims.
Other diagnostics used different prompts or reference presentation and should not
be ranked as if they were one controlled experiment.

## Findings in the saved run

- Pore false positives persist on nine images across all four methods.
- `dev_008` contains two pore boxes (6x8 and 10x6 native pixels), missed in all four.
- `dev_006` contains a 5x6 native-pixel deposit box, missed in all four.
- Only `dev_023` is a pore-positive reference; only `dev_019` is deposit-positive.
- Background correction + CLAHE improves discontinuity F1 to 0.955, while pore and
  deposit F1 remain 0.375 and 0.455. Its overall Macro-F1 is 0.650.

These are observations, not proof that model errors have one cause. The whole-image
predictions do not reveal which region the model interpreted. Stain/pore appearance
can look similar in these small grayscale photographs; do not relabel data based on
visual disagreement or infer physical quality from annotation absence.

## Decision for the next improvement

Do not add more global contrast/filter variants on the same images. Keep the
current results as baselines. The remaining issue is specifically distinguishing
pore/deposit appearances and absences, rather than making the entire weld sharper.

A focused reference improvement is the next hypothesis: a small atlas built ONLY
from the fixed reference images, showing annotated positive patches and regions
labelled as other classes (not certified normal regions). Whole-reference labels
alone can be ambiguous about which texture corresponds to each class. This differs
from the previous boxed-reference experiment, whose full-scene rectangles did not
improve pore/deposit results.

Such an atlas is not validated by this audit. If attempted, it requires a fresh
matched control, identical query processing and prompt, no human query boxes or
labels, and explicit reporting of the small development subset. Do not reuse its
control answers from a different prompt, do not promise improvement, and do not
continue adding experiments solely to raise a development score. Freeze the final
method after this decision and use an untouched group-separated test set, excluding
all previously explored groups and the previously consumed holdout.

## Run locally

```powershell
python scripts/audit_development.py
```

Repeat runs regenerate the derived report. Saved source responses are read-only.
