# Offline small-region proposals: two development versions

This step creates unlabelled candidate close-ups from the photographs themselves.
It makes **no API requests** and performs **no defect classification**.

## Strict separation of generation and evaluation

`propose_regions.py --generate-only` reads only the fixed settings and anonymous
original/processed PNGs for the existing 26 development queries. It does not
open private label CSV, source annotation JSON or any model responses. Four
reference IDs are excluded explicitly. The proposal coordinates, features, maps
and crops are written and hashed before evaluation begins.

`--evaluate` first recomputes and verifies those exact generation outputs, then
reads private labels/source JSON for offline coverage and overlap auditing. The
source JPEG hash and decoded pixels must match the anonymous PNG. JSON dimensions
are not trusted; bounds are checked against decoded pixels. Invalid boxes are
rejected without correction. Evaluation does not change the proposal manifest.

Generation and its crop arrays are independent of annotations even though v2
was designed after inspecting the v1 development audit. This is development
iteration, not evidence on an untouched test set.

## Classical image operations

1. Mild bilateral smoothing of the original grayscale photograph: diameter 3,
   sigmaColor 10, sigmaSpace 1, reflected borders.
2. Elliptical 5x5 and 9x9 grayscale **black-hat** (closing minus image) and
   **top-hat** (image minus opening). Max responses across these fixed scales
   propose local dark and bright details respectively.
3. Separate Otsu thresholds on the two responses, with a minimum intensity
   response of 12. Thresholded pixels form binary candidate masks.
4. Eight-connected components, with area, bounding-box size/aspect/fill and
   response-strength filters. No erosion/opening is applied to those binary
   masks because it could remove tiny real details.
5. Rank components, suppress overlapping context crops and enforce crop budgets.
   The proposal kind is `dark_detail` or `bright_detail`, never a defect class.

Top/black-hat are grayscale extensions built from opening/closing, which in turn
use erosion/dilation. They were not separately named in the scanned lecture
notes; the morphology and thresholding principles connect this experiment to
the course/book. This is not a learned object detector or YOLO.

At most three proposals per polarity and six total are selected. Crops include
four pixels of context, are at most 15% of image area individually, and cover
at most 35% of the image in union. These limits prevent covering almost the
whole weld and presenting that as meaningful proposal coverage. Native pixel
dimensions are retained in both original and existing background+CLAHE crops.
Nearest-neighbour enlargement is used only in human review sheets.

V1 scores `peak + mean + 5*log1p(area)` with a reduced border score. V2 additionally
rejects border-touching components, prefers smaller/compact dark components,
weights scores by fill ratio and enforces minimum centre spacing. Its intent
was to reduce strong-rim/reflection proposals. Settings and results of both
versions are preserved; v2 does not replace v1.

## Observed local audit

| Measure | V1 | V2 |
| --- | ---: | ---: |
| Development queries | 26 | 26 |
| Selected proposals | 155 | 152 |
| Mean union crop area | 25.3% | 15.1% |
| Pore boxes at least 50% covered by a crop | 22/31 | 8/31 |
| Pore-positive images with any such covered box | 4/4 | 3/4 |
| Deposit boxes at least 50% covered by a crop | 7/11 | 7/11 |
| Deposit-positive images with any such covered box | 4/6 | 3/6 |
| Proposals on the four annotation-negative images | 24 | 20 |

V2 trades away too much true-region coverage for its tighter crops and is not
selected as an improvement. V1 remains the higher-coverage comparison prototype,
not a reliable defect detector. Every negative example also has candidate regions;
the algorithm cannot itself decide good/bad. Many candidates show normal-looking
edges, reflections and texture, but an unmatched annotation overlap alone does
not prove a region is physically normal or that annotations are exhaustive.

Only 30/155 V1 component boxes overlap any of the four annotated classes at
IoU >=0.25. Strict one-to-one matching gives V1 pore 4/31 and deposit 3/11 at
IoU >=0.25; at >=0.50 these are 1/31 and 0/11. Thus **crop coverage is not object
localization accuracy**. A small component may sit inside a much larger manual
rectangle while having low IoU. The audit shows both core-component matching
and context-crop coverage so the difference is visible.

The 31 pore boxes are concentrated in four images (25 boxes in dev_001).
Aggregate box coverage is heavily influenced by that one image. Do not call
22/31 a classification recall, compare it with LLM accuracy or claim independent
generalization. The dataset has boxes, not precise pixel masks. Bounding-box
coverage means rectangle area overlap, not the fraction of actual defect pixels.

No LLM crop experiment is started by this update. If a later matched crop-view
pilot is justified, the full photograph must remain available: selected crops
miss some deposit regions and do not cover every defect. Automatic candidate
boxes must not be presented as ground-truth defects. Manual query boxes in human
audit sheets must never become model inputs.

## Reproduce and review

```powershell
python scripts/propose_regions.py --generate-only
python scripts/propose_regions.py --evaluate
python scripts/propose_regions.py --config configs/region_proposals_v2.json --output outputs/region-proposals-v2 --generate-only
python scripts/propose_regions.py --config configs/region_proposals_v2.json --output outputs/region-proposals-v2 --evaluate
```

Each output folder has:

- `proposal_manifest.json`: annotation-blind settings, coordinates, features,
  source hashes and crop/map hashes; no query defect labels.
- `maps/`: response and threshold mask PNGs.
- `crops/original/`, `crops/processed/`: native unlabelled image slices.
- `evaluation/metrics.json`, `per_image.csv`, `audit.md`: offline box audit.
- `review/index.html`: **human-only** views of original, orange automatic crops,
  manual labelled rectangles and enlarged original/processed crop pairs.

In the manual-box panel, red=pore, yellow=deposit, blue=discontinuity,
purple=stain. Each crop pair shows original on the left, processed on the right.
The human sheets, manual boxes and evaluation labels stay separate from all
potential future model inputs. Generation refuses to overwrite incompatible
outputs; changing settings requires a new versioned output directory. Evaluation
can regenerate its reports without changing sealed proposals.

References:
- OpenCV morphology: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- OpenCV connected components: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html

All original development/reference groups, paired/duplicate crops and the earlier
evaluated holdout remain excluded from any eventual independent test.
