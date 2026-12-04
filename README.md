# Welding Defect Detection Using Classical Image Processing

Digital Image Processing course project at Gebze Technical University.
Developed by Sultan Azize Kuru and Dilara.

## Objective

Detect and classify visible weld defects with Python and OpenCV using classical
image processing. Identify annotated defects at image level and locate individual
pores, deposits, discontinuities and stains. One image can contain several types.
YOLO and other deep learning detectors are not part of our implementation.

## Dataset: LoHi-WELD

We now use [LoHi-WELD](https://github.com/SylvioBlock/LoHi-Weld), replacing the
previous Welding Defect Dataset v2 for the active experiment.
Reference: Block et al., *LoHi-WELD: A Novel Industrial Dataset for Weld Defect
Detection and Classification, a Deep Learning Study, and Future Perspectives*,
IEEE Access, 2024. DOI: https://doi.org/10.1109/ACCESS.2024.3407019.
Use the dataset download instructions from the authors' repository; retain their
terms and attribution. Dataset redistribution rights must be checked separately
from the article's license. Raw data is kept locally, outside Git history.

| Subset | Images | No annotated defects | Defect boxes |
| --- | ---: | ---: | ---: |
| low_resolution_welds | 2,000 | 77 | 12,937 |
| high_resolution_welds | 1,022 | 0 | 9,475 |

These counts come from the supplied local JSON annotations. The downloaded JPEGs
are already cropped weld regions; camera acquisition resolutions reported in the
paper are not the dimensions of these cropped files. Use the actual image sizes.
JSON files contain LabelMe rectangles in image pixel coordinates. `.yolo` files
are annotation files and do not require running YOLO.

Data audit finding: 1,000 low-resolution JSON files have swapped imageWidth and
imageHeight metadata. The audit uses decoded JPEG dimensions and validates every
rectangle against them. Exact swaps are recorded as warnings; other mismatches
fail validation. Original images and annotations are never rewritten.
One additional rectangle in `200908_220141_0000000001_CAM1_OK_1.jpg` spans
`[[67,-1],[75,0]]`, outside the image. It is flagged for manual review. Inventory
counts retain all original annotations, including this box; do not use invalid
boxes as evaluation truth until they are reviewed and an exclusion/correction is
documented. No automatic correction is applied.

**Label definition:** `has_annotated_defect` means at least one of the four defect
types is annotated. No annotation does not certify industrial weld acceptance.
Before calling these labels "good" and "bad", inspect the 77 negative examples
and document the project's operational definition. The high-resolution subset
alone cannot evaluate both sides of a binary defect/no-defect classifier.

## Quick start (PowerShell, from this repository)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/import_dataset.py --source "C:\Users\RDS\Downloads\weld-dataset\weld-dataset"
.\.venv\Scripts\python.exe scripts/inspect_dataset.py
```

For another computer, change `--source` to the extracted download folder containing
`low_resolution_welds` and `high_resolution_welds`. Import copies images and JSON/
YOLO annotations with SHA-256 verification; it excludes `kfold_low` and `kfold_high`
to avoid duplicate images. Existing different files are never silently overwritten.

Outputs in `reports/`:
- `inventory.csv`: dimensions, annotation-derived binary label and class counts.
- `dataset_summary.json`: class and image counts after validation.
- `annotation_warnings.json`: swapped dimensions and boxes requiring review.
- `annotated_examples.jpg`: ground-truth boxes, for visual inspection only.

The audit checks all images, matching annotations, dimensions, classes and boxes.
It fails on unreadable data, unknown classes and unexplained size mismatches;
known dimension swaps and invalid box extents are explicitly reported as warnings.
This is dataset inspection, not prediction or evaluation.

## Implementation plan

1. Inspect annotated examples and negative images; establish label definitions.
2. Keep a fixed held-out test set. Inspect naming/acquisition groups and duplicates
   before splitting; related captures and defect crops from one image must stay
   together. Tune thresholds and any classifier only on development data.
3. Compare a thresholding baseline against contrast enhancement, filtering and
   morphological processing. Consider Otsu and local thresholding experimentally.
4. Extract candidate regions and shape/intensity features. Start with a pore
   detector, then extend to discontinuities, deposits and stains. This is a planned
   approach; class separability and performance are not yet established.
5. Evaluate image-level defect/no-defect precision, recall, F1 and confusion matrix;
   report imbalance and a majority baseline. Separately evaluate region detection
   and class assignment with one-to-one box matching at IoU >= 0.5.

Ground-truth defect boxes must never be used to crop input for an end-to-end test.
They can support a separately described classification-only experiment.
Box annotations do not provide pixel-level segmentation truth.
Compare to the paper's detector scores only under matching splits, task definitions
and metrics. No detection or classification results are claimed yet.
