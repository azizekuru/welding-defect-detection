# Matched reference-region guide diagnostic

The previous auxiliary-map experiment did not show a clear overall gain on
twelve selected queries. Its Otsu/boundary condition reduced false alarms but
also missed more real deposits and other defects. That result is preserved;
it is not expanded automatically.

## Hypothesis

The four reference photographs currently supply only whole-image labels.
For example, dev_023 contains both pore and stain annotations, so their global
boolean labels alone do not identify which small mark belongs to each class.
This diagnostic tests whether locating **reference** regions explicitly helps
class interpretation. This is in-context supervision, not weight training.

The existing four references remain dev_011, dev_019, dev_022, dev_023. Their
original dataset rectangles and labels are used only on those references.
All references, related capture groups and duplicate pixels are disjoint from
queries according to the existing development validator. Query rectangles are
never loaded for constructing inputs, and query labels are never transmitted.
Reference annotations are dataset labels, not independently verified industrial
acceptance or precise pixel masks. Rectangles can contain normal material and
may overlap.

## Matched conditions

| Condition | Four reference images | Query image |
| --- | --- | --- |
| unmarked_references | Equal-size canvases, enlarged photo, common color legend; no rectangles | Same unlabelled background+CLAHE photograph |
| boxed_references | Identical canvases/photos/legend, with labelled reference rectangles drawn by class color | Same unlabelled background+CLAHE photograph |

Both conditions have the same new instruction, whole-reference JSON labels,
reference order, five-image count, requested gemini-3.5-flash-lite identifier
and generation settings. The legend names all four classes in both conditions
and is explicitly a color key, not a list of classes present. The negative
reference has no rectangles, so its two versions are pixel-identical.

Only rectangle-border pixels inside the three positive reference photographs
differ. No class text covers the photograph; class names and explanations stay
in the common legend/caption area. All four reference canvases are 960x380,
with the original photo enlarged exactly 4x using nearest neighbours. The
enlargement creates no new photographic detail and is matched in the control.
Two-pixel outlines are drawn within the photo area. Coordinates are checked
against decoded pixels rather than the known swapped JSON width/height fields;
invalid boxes are rejected without automatic correction.

The query photographs remain native-size grayscale PNGs with **no boxes,
legend, labels, overlay, enlargement or auxiliary maps**. Their classical
background+CLAHE processing is unchanged. This experiment isolates reference
region guidance rather than introducing another query filter. It does not test
whether drawing boxes around query defects helps; that would expose ground truth.

The twelve query IDs are the same selected error-diagnostic group:
dev_001, dev_004, dev_006, dev_008, dev_009, dev_012, dev_013, dev_020,
dev_026, dev_027, dev_029, dev_030. They cover all four eligible pore-positive
and six deposit-positive development images, with two annotation-negative
examples. This selection is enriched and is not representative or independent.

## New controls and execution

Both reference presentation and the common instruction differ from previous
experiments. Therefore **all 24 responses are new**, including twelve matched
unmarked controls. No earlier answer is reused as a control for this experiment.
Compare the two new conditions with each other, not their absolute scores
against earlier native-reference or auxiliary-map prompt scores.

```powershell
python scripts/run_reference_guides.py --prepare-only
python scripts/run_reference_guides.py --dry-run
Start-Process .\outputs\reference-guide-inputs-v1\review\index.html
python scripts/run_reference_guides.py
```

Preparation validates the complete original 104-response four-method baseline,
source/query pixels, capture-group/paired-duplicate separation, reference source
annotation hashes and whole-image label consistency. Reference canvases and all
24 request payloads are sealed by hashes. Task context hashes identify each
reference-image condition; the full request hash also covers the shared prompt,
generation settings, reference labels and query pixels. Prepared request JSON
contains no key or query labels. No previous predictions are transmitted.

Inputs: `outputs/reference-guide-inputs-v1`.
Predictions: `outputs/gemini-3.5-reference-guides-v1`.
The human review puts unmarked references on the left and marked references on
the right. All previous outputs remain preserved. Repeating preparation verifies
identical exports. Dry run writes nothing, reads no key and sends no request.
Actual execution requires 24 successful responses plus any recorded transient
retry attempts. HTTP 429 stops. Repeating the same command resumes without
resending successes. No model or billing-tier switch occurs. Larger reference
canvases may use more tokens than earlier native references; remaining quota
and service availability are not assumed.

## Evaluation

Completion writes `evaluation/metrics.json`, `image_errors.csv`, `evaluation.md`.
Compare pore/deposit precision, recall/F1 and FP/FN as well as discontinuity,
stain, macro F1, exact label matches and binary/balanced accuracy. Reduced false
alarms without retaining true positives do not establish a useful improvement.
There are only four positive pore examples, six deposit examples and two
annotation-negative queries; individual responses can strongly affect scores.
Temperature zero does not guarantee identical behavior across calls/provider
versions. This is a selected development diagnostic, not a final accuracy result.
All explored/reference/query groups, paired crops and duplicates and the earlier
evaluated holdout remain excluded from any later independent test.
