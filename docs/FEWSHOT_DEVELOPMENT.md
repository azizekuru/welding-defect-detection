# Fixed-reference expansion: 26 development queries

The six-query pilot improved after four labelled reference images were added.
This expansion checks the same method on the remaining eligible development
images. References remain dev_011, dev_019, dev_022, dev_023. Their original
pixels, labels, order, instructions, model and generation settings stay fixed.

The 30 original development images are divided into four reference images and
26 queries. Twelve completed responses from the original six-query few-shot
pilot are verified and reused without modification. Twenty additional queries
under original and CLAHE conditions require **40 new successful responses**.
The combined run has 52 tasks. No reference is scored as a query. Source and
prepared pixels, capture groups and decoded duplicates among all paired crops
of the 30 groups are validated. This remains selected development data.

```powershell
python scripts/run_fewshot_development.py --dry-run
python scripts/run_fewshot_development.py
```

Default output: `outputs/gemini-3.5-fewshot-development-v1`.
The source pilot and all earlier results are preserved. Repeating the actual
command resumes and skips successful tasks. Request count can exceed 40 with
transient retries; HTTP 429 stops rather than changing tier or model. Five
images are sent per new request: the same four labelled original references
and one unlabelled query (original or CLAHE). Query labels, source names,
annotation boxes and other model predictions stay out of the payload.

The run identity records hashes of seed configuration, seed responses, reference
images/labels/context, query pixels and the private evaluation manifest. Changing
the context or conflicting with a seed response refuses reuse. Dry run reads no
key, sends no request and writes no output. A seed successful answer is reused
only when its query image and full reference context match exactly.

After completion, `evaluation/` contains all-26 metrics. `subset_evaluation/`
contains JSON and Markdown summaries for:

- `initial_6`: the previously examined six queries;
- `additional_20`: the twenty queries newly run under this fixed few-shot method;
- `all_26`: the combined paired original/CLAHE comparison.

Each subset reports per-class support, precision/recall/F1, macro F1, label
accuracy, complete label matches, binary accuracy/balanced accuracy and an
always-defect baseline. Reporting the additional subset separately makes it
possible to see whether the six-query improvement persists beyond that pilot.
The additional images were already development images, not an untouched test.
The first pilot's zero-shot CLAHE results cover only six queries: do not claim
a 26-query matched zero-shot/CLAHE comparison from this run. The primary full
comparison is original versus CLAHE with identical four-reference context.

Do not select a method by binary accuracy alone. There are few annotation-negative
images, some class supports are small, and labels overlap. Improvements must be
checked for class-specific tradeoffs and false alarms. All four references and
26 queries, their groups/duplicates, the previously evaluated holdout and other
explored images remain excluded from any future independent test.
