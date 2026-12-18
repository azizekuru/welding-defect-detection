# High Resolution Welds evaluation

Model: `gemini-3.5-flash-lite`. 1022 images per condition.
Complete high-resolution subset evaluated retrospectively. All images have annotations, so binary balanced accuracy is undefined.
API request success is not classification accuracy.

| Condition | Correct class decisions | Exact label sets | Macro-F1 | Binary accuracy | Balanced binary accuracy |
| --- | --- | --- | --- | --- | --- |
| illumination_clahe | 2490/4088 (60.9%) | 134/1022 | 0.701 | 99.3% | n/a |

Each image has four independent class decisions. Label accuracy includes correct absences.
Exact match requires every class decision for an image to be correct.
Binary accuracy merges all defects into a single defect-present decision.
See image_errors.csv for false positives and missed labels.
The dataset annotation presence defines binary ground truth; it does not certify industrial weld quality.

## Per-class results

| Condition | Class | Positive support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| illumination_clahe | pore | 229 | 0.233 | 0.961 | 0.375 |
| illumination_clahe | deposit | 781 | 0.794 | 0.558 | 0.656 |
| illumination_clahe | discontinuity | 1022 | 1.000 | 0.709 | 0.830 |
| illumination_clahe | stain | 981 | 0.964 | 0.923 | 0.943 |


## Protocol and merge

All 1,022 high-resolution queries were processed with Gaussian background correction
and CLAHE, then classified with Gemini 3.5 Flash-Lite. Four fixed labelled reference
photos came from the low-resolution subset. No original high-resolution query or
query annotations were sent. The high-resolution results contain no raw-image
control for this run.

Use [predictions.csv](predictions.csv) to join the two subsets by `subset,image`.
Each class has one reference annotation column and one model prediction column.
Recompute the combined metrics after excluding the low-resolution reference capture
groups as documented in the [shared workflow](../../docs/PROCESSED_DATASET_RUN.md).
The [metrics file](metrics.json) records this run's protocol hashes and summary.
