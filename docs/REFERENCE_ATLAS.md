# Fixed-reference patch atlas: final focused development diagnostic

This diagnostic tests whether explicit local examples from the existing references
help distinguish pore/deposit appearances. It adds no new reference specimens,
does not change class definitions, and trains no model.

| Condition | Inputs |
| --- | --- |
| whole_references | Four original references with whole-image labels + processed whole query |
| patch_atlas | Identical references, labels and query + one labelled reference atlas |

Both conditions use the same common instructions, model identifier
`gemini-3.5-flash-lite`, generation settings and twelve development queries.
Queries retain native pixels from background correction + CLAHE. There are no
query rectangles, masks, automatic crops, query labels or private filenames in
the request. The atlas is placed before the last query photograph.

The control is fresh because atlas-specific common guidance changes the protocol.
There are 24 new tasks, not twelve new tasks plus reused controls. Repeating the
command resumes successful responses without resending them. Preparation and
dry run read no API key and send no requests.

## Atlas generation

Only the same four fixed reference specimens are used:
`dev_011`, `dev_019`, `dev_022`, `dev_023`. The pure atlas renderer receives
reference bytes, labels and annotations only; it receives no query images, query
labels, query annotations or model predictions.

Every reference annotation rectangle is used: one pore, three deposit, seven
discontinuity and four stain patches. The annotation-negative whole reference is
the sixteenth tile. Selection follows fixed class order, reference order and
annotation order, without selecting visually successful patches. Each rectangular
crop has two native pixels of context, clipped to the decoded image bounds.
Original grayscale pixels are enlarged by an integer nearest-neighbor factor
of at most eight. No sharpening, smoothing, synthetic details or additional
processing is applied to patches. The original whole references remain present
in both conditions.

Tile captions state the dataset target class and source reference number. They do
not assert that every surrounding pixel is defective or that other classes are
absent. Stain/discontinuity examples are not certified normal regions or universal
negative examples of pore. No-annotation is not certification of weld quality.

The 1600x1080 atlas uses four rows and four columns. Exact annotation/crop boxes,
native crop hashes, display scales, reference annotation hashes, atlas hash,
serialized request hashes, query-photo hashes and generation settings are stored.
Existing input differences or changed resume identities are rejected.

## Interpretation and stopping decision

The same previously examined, error-focused twelve queries include four pore-
positive, six deposit-positive and two annotation-negative images. This sample is
not representative and is not an independent test. Evaluate all four per-class
precision/recall/F1 results, exact label sets and binary balanced accuracy.

The contrast is the entire additional labelled atlas, including layout, local
labels, cropping and enlargement; it does not isolate any one of these factors.
It cannot fix the limited diversity of only one pore-positive reference specimen
and one deposit-positive reference specimen. Small F1 changes do not prove a
general improvement. Compare only the matched controls within this protocol;
previous differently prompted experiments are not interchangeable controls.

This is the final focused reference diagnostic before method selection and an
untouched group-separated test. Do not automatically expand it or continue
changing filters because of the development score. If it fails to improve the
target classes without unacceptable losses, preserve the stronger existing
baseline and report the limitation. Exclude all explored groups, their paired
images, duplicate decoded images and the previously consumed holdout from any new
untouched test set.

## Commands

```powershell
python scripts/run_reference_atlas.py --prepare-only
python scripts/run_reference_atlas.py --dry-run
python scripts/run_reference_atlas.py
```

Review `outputs/reference-atlas-inputs-v1/review/index.html`. Predictions and local
scoring go to `outputs/gemini-3.5-reference-atlas-v1/evaluation`. The API key is
entered in the hidden terminal prompt only. HTTP 429 stops the run; bounded retries
handle transient errors. Repeat the same command to resume. Installation does
not call APIs, commit or push.
