# Automatic weld ROI: offline feasibility and crop-safety audit

Development only, 26 existing query images. No test images, references or API
requests. Generation uses original native grayscale pixels and fixed settings;
manual annotations are read only in the separate review after files are sealed.

Recipe: 3x3 Gaussian sigma 0.8, inverse global Otsu threshold, 5x5 elliptical
closing, largest 8-connected dark component. Require intensity span at least
20, component area at least 10% of the image, width at least 55%, height at
least 30%, and centroid offsets at most 25% of image dimensions. Expand its
bounding rectangle by 3 pixels. If those checks fail or the proposed crop
retains less than half the image area, preserve the entire image. The intent
is a conservative weld-region hypothesis, not a defect mask or calibrated ROI.

Export the existing current processed photograph, its native crop, and a
full-size view with pixels outside the rectangle replaced by constant gray
128. No inpainting, generated detail, resize, interpolation or recomputed
CLAHE is used. Retained crop pixels exactly match the current photograph.
Changing framing can nevertheless change a vision model's internal scaling.

The review validates raw source pixels, annotation hashes, shape bounds and
CSV label agreement. It then measures the fraction of each manual rectangle
retained by the crop. A cut rectangle is reported and never repaired by
reading its label. This is crop safety, not weld segmentation IoU, defect
pixel recall or classification accuracy.

Observed feasibility result on these development images:

- Only 2/26 images have any nontrivial crop; the other 24 remain identical.
- Mean removed image area is 0.368%; median removed area is zero.
- All 31 pore, 11 deposit and 63 stain rectangles are fully retained.
- 51/52 discontinuity rectangles are fully retained. One in dev_007 retains
  only 83.3% of its rectangle area.

These already tightly framed photographs provide little scope for background
cropping with this conservative method. More aggressive cropping risks seam
ends and discontinuity labels. The current ROI proposal is not recommended
for API evaluation: near-identical inputs dominate and a label box is cut.
This does not prove that every possible ROI algorithm would fail.

78 photograph views, 104 masks, per-image region records and output/source
hashes are generated. Review shows original manual boxes, automatic ROI,
current photograph, threshold/component masks, crop and neutral-background
view. Browser panel scaling is for human inspection only.

```powershell
python scripts/prepare_weld_roi.py --generate-only
python scripts/prepare_weld_roi.py --review
python scripts/prepare_weld_roi.py --verify
```

Review: `outputs/weld-roi-v1/review/index.html`.
No model prediction is produced for any ROI variant. Existing experiments,
source annotations and frozen results are untouched.
