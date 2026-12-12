# Class-specific reference classification: new development method

The previous method has been evaluated; development continues because its exact
label-set accuracy and deposit precision are inadequate. Historical results and
frozen inputs are preserved. The consumed 100-image test is not reused to tune
this method or presented as an untouched test of it.

## Changes

| Previous package | New package |
| --- | --- |
| Four whole-reference examples shared by all classes | Six examples dedicated to each class |
| One positive specimen each for pore/deposit | Three positive specimens per class, from different target-size bands |
| One simultaneous four-class response | Four separate one-versus-rest binary decisions |
| Processed query only | Original and background-corrected + CLAHE views of the same query |

For each target, three positives and three negatives are supplied. One negative
has no annotation of any of the four classes; two have other defects without the
target, where available. This explicitly teaches the distinction between a defect
being present and THIS target class being present. Negative labels refer to
dataset annotation absence, not industrial acceptance or proof of physical normality.

The bank uses 24 different capture/decoded-duplicate components, all excluded from
reserved development groups and BOTH consumed holdouts. The full low-resolution
source is checked for decoded duplicates, invalid rectangle groups and source
identity. Selection is deterministic (seed 46420261212), based on reference labels
and size bands, not model predictions. Source filenames, class sets, source hashes
and annotation hashes remain in the local manifest, not query payloads.

Each positive reference frame contains a processed whole-image overview with
target-only annotation rectangles, plus up to three largest target patches with
two native pixels of context. All display scaling is integer nearest-neighbor.
Negative reference frames have no target rectangles. All reference processing uses
the existing background correction + CLAHE parameters. Reference annotations are
allowed supervised examples; query annotations are never supplied.

## Bounded pilot

Eight previously examined development queries are used: dev_001, dev_004, dev_006,
dev_008, dev_012, dev_013, dev_026, dev_029. They cover all four pore-positive
development images, missed deposit examples and two annotation-negative queries.
This error-focused sample is not representative and cannot establish final accuracy.

Each request asks only one target question and requires exactly one boolean
`present`. Four independent answers are combined locally into the four-class label
set. The stored combined prediction records identify the source response hashes;
they are derived records, not fabricated API responses. Total: 8 x 4 = 32 new tasks,
each containing six reference frames and two views of one unmarked query.

The model and per-class definitions remain the same. This is a package comparison:
references, binary decision structure and query view count change together, so any
gain cannot be attributed to one change alone. Saved previous-method predictions
on these same eight queries provide the matched-sample baseline. No new test API
requests are made in this pilot.

## Verification and use

Preparation/dry run request no key and send no API calls. Reference hashes and
sealed request-body hashes are checked on every run. Resume rejects changed
identities. Successes are retained; HTTP 429 stops, and transient errors have bounded
retries. Repeat the exact command to resume without resending successes.

```powershell
python scripts/run_classwise_pilot.py --prepare-only
python scripts/run_classwise_pilot.py --dry-run
python scripts/run_classwise_pilot.py
```

Reference review: `outputs/class-specific-references-v1/review/index.html`.
Results: `outputs/gemini-3.5-classwise-pilot-v1/evaluation/comparison.md`.
Review per-class TP/FP/FN, precision, recall and F1 along with exact label sets and
binary results. An all-false predictor or reduced false positives alone is not
sufficient improvement. Do not expand the method before checking that its target
precision/recall tradeoff improves. A later final evaluation requires new untouched
groups, excluding the new reference bank as well as every earlier exposure.

No existing frozen-test scripts, protocols, responses or dataset annotations are
modified by this update. The binary parser and scorer replace request-engine
hooks only inside this new runner process. Installation does not commit or push.
