# Selective local contrast support: offline development audit

No new API calls or test images. This is a hypothesis for restricting the
existing bounded_5 contrast change, not a pore classifier.

Generation reads the same 26 anonymous development images and recipes only.
It recomputes/verifies the full previous morphology export before use. Four
reference images are excluded. Manual annotations and saved LLM predictions
are read only by the separate review, after the generated files are sealed.

Two response polarities are processed independently: 5x5 black-hat and white
top-hat on the current full correction + CLAHE baseline. Fixed threshold 20;
8-connected components. Retain component area 2–40 pixels, bounding-box side
at most 12 pixels, aspect ratio at most 2.5, box fill at least 0.35, and margin
at least 2 pixels from the image boundary. These are development hypotheses,
not learned physical pore dimensions. No Otsu, crop or annotation-defined ROI.

Union the retained components, dilate with a 3x3 ellipse, then smooth with
3x3 Gaussian sigma 0.6. Reset weight to zero outside the dilated support.
The new photograph is `round(current + weight * (bounded_5-current))`.
Thus only spatial support changes: prior bright/dark detail formula and
baseline stay fixed. Outside support pixels are byte-identical to current.
Normal texture may pass these rules and real defects may fail them.

The initial dark-only audit reached any pixels in 6 of 31 pore rectangles.
Adding the bright polarity with unchanged size/shape rules reached 13 of 31;
only 2 of 31 rectangles have at least half their pixel area touched. This
limited coverage is a reason to inspect missing regions before spending API
requests, not evidence of an improved classifier. No further threshold search
was performed to fit these annotations. Both stages remain development.

For the dual-polarity version, mean support area is about 19.7% per photograph,
mean absolute change about 0.72 gray levels from current, and no new extreme
pixels or arithmetic clipping were observed. Area/contrast statistics are not
quality or accuracy measures. Rectangle coverage is not pixel-level defect
recall; annotations are boxes, not masks. Unannotated pixels are not proven
physically defect-free. The review does not claim detection precision.

Outputs: 78 native photographs (current, full bounded_5 and selective_5),
130 response/support maps, per-component accepted/rejected feature logs,
processing statistics and source/output hashes. The human review displays
manual boxes only on a separate original panel. The historical error table
shows pore TP/FP/FN/TN in both repeats; historical_class_decisions.csv includes
all four classes and all 48 validated records. Their model input hashes must
match the reviewed prior photographs. These predictions are never reused as
new selective-photograph results.

```powershell
python scripts/prepare_selective_morphology.py --generate-only
python scripts/prepare_selective_morphology.py --review
python scripts/prepare_selective_morphology.py --verify
```

Review: `outputs/selective-morphology-v2/review/index.html`.
Inspect genuine pores excluded by size/shape/response and texture admitted
in annotation-negative images. Do not send review panels or masks as labelled
query photographs. A later LLM comparison, if justified, needs fresh matched
controls and repeated requests; no such runner is installed here.
