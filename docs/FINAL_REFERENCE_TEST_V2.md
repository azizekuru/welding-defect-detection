# Frozen reference holdout v2

The current whole-reference development method is fixed before selecting a fresh
holdout. This test replaces no historical result: the earlier 150-image holdout
has already been consumed and cannot be reused as an untouched test of the
subsequently developed method.

## Fixed method and paired control

The exact completed 26-query development protocol is validated. Its prompt,
generation configuration, requested model (`gemini-3.5-flash-lite`), reference
images and whole-reference labels are preserved. No atlas, query rectangles,
query crops or query labels enter the request. The query remains at native size.

The primary method is Gaussian background correction followed by CLAHE, with the
same parameters as development. Processing is checked against every one of the
30 prepared development exports before freezing:

- Gaussian background sigma: max(2, image height / 4), reflected border.
- Float subtraction: original minus background plus 128, clipped and rounded.
- CLAHE: clip limit 2, tile grid (4, 2).

Every selected image also has an original-photograph control under the identical
prompt/references. This is a prespecified paired comparison, not permission to
choose a new final method based on test performance. The primary condition and
primary metric (Macro-F1) are recorded before selection.

`--freeze-only` writes immutable protocol and request-template files under
`configs/final_reference_*_v2.json` before new holdout annotations are read for
sampling. The template includes the four reference images/labels and an empty
query slot. It contains no development/test answer or query ground truth. Source
development configuration, exclusion manifests and implementation hashes are
recorded. Changed files cause refusal rather than silent retuning.

## Sample and exclusions

100 low-resolution images, one per capture/exact-decoded-duplicate component:
80 annotation-positive and 20 annotation-negative images. Sampling uses fixed
seed 20261212. After selecting negative components, the fixed class order enforces
at least 15 positive examples per class, then fills the positive sample and
shuffles the 100 identities. All selection uses annotations only, never predictions
or visual scoring of test images. This is a deliberately class-enriched sample,
not a natural-prevalence estimate.

The entire 2000-image source is inspected. Capture groups join `_0`/`_1` pairs;
groups sharing an exact decoded grayscale image are merged transitively. Every
component touching the reserved development captures, development references and
queries, previous 150-image holdout or an invalid-rectangle group is excluded.
Source and exclusion manifest hashes are checked. Dataset metadata width/height
is not trusted over decoded pixels. Known reversed/out-of-bounds rectangles are
not corrected: their whole component is excluded. Visually similar near-duplicates
are not exhaustively identified, which remains a limitation.

The prepared sample has 33 pore-positive, 38 deposit-positive, 79 discontinuity-
positive and 51 stain-positive images. Classes overlap. It has zero known exposed
component overlap and zero exact decoded-duplicate overlap. These support counts
describe this fixed enriched sample, not the dataset's natural prevalence.

## Files and execution

| Item | Path |
| --- | --- |
| Frozen protocol | configs/final_reference_protocol_v2.json |
| Frozen reference/request template | configs/final_reference_request_template_v2.json |
| Anonymous query PNGs and sealed request JSON | outputs/final-reference-test-v2/variants and requests |
| Private scoring/identity manifest | outputs/final-reference-test-v2/private_manifest.csv |
| Preparation and exclusion summary | outputs/final-reference-test-v2/preparation_summary.json |
| Response records | outputs/gemini-3.5-final-reference-test-v2 |
| Generic metrics, per-class results and errors | response folder / evaluation |
| Paired changes and final report | response folder / final_report |

Preparation generates no annotated test review sheets. Keep the private manifest
out of model payloads. The two query conditions produce 200 independent requests;
no old response is reused. Successes are immutable and resumable. HTTP 429 stops
the run; transient errors have bounded retries. Never discard failed/undesirable
answers, redraw the set or change filters/prompt after seeing test results.

```powershell
python scripts/run_frozen_reference_test.py --freeze-only
python scripts/run_frozen_reference_test.py --prepare-only
python scripts/run_frozen_reference_test.py --dry-run
python scripts/run_frozen_reference_test.py
```

The first three commands request no API key and make no API calls. The last command
asks for the key in the hidden terminal prompt; do not put it in source files.
Repeat the exact last command to resume without resending successes. Requests and
retries count toward the provider's current limits; no quota availability is
assumed. Installation does not commit or push.

All 200 responses are required before final scoring. Report Macro-F1, every class's
precision/recall/F1 and support, exact label-set accuracy, binary accuracy and
balanced binary accuracy separately. Paired correct/wrong changes quantify where
processing helped or hurt without treating the four labels as independent images.
Approximate 95% Wilson intervals are saved for per-image binary/exact accuracy and
per-class precision/recall; they do not cover model/annotation variability or
natural production prevalence. A high binary score does not mean all defect types
were correctly identified. Annotation absence does not certify weld acceptance.
