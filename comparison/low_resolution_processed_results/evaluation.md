# Development evaluation

Model: `gemini-3.5-flash-lite`. 1992 images per condition.
Selected development images; no population estimate, significance claim or model ranking.
API request success is not classification accuracy.

| Condition | Correct class decisions | Exact label sets | Macro-F1 | Binary accuracy | Balanced binary accuracy |
| --- | --- | --- | --- | --- | --- |
| illumination_clahe | 5442/7968 (68.3%) | 331/1992 | 0.674 | 90.3% | 77.2% |

Each image has four independent class decisions. Label accuracy includes correct absences.
Exact match requires every class decision for an image to be correct.
Binary accuracy merges all defects into a single defect-present decision.
See image_errors.csv for false positives and missed labels.
The dataset annotation presence defines binary ground truth; it does not certify industrial weld quality.

## Per-class results

| Condition | Class | Positive support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| illumination_clahe | pore | 513 | 0.367 | 0.797 | 0.503 |
| illumination_clahe | deposit | 755 | 0.458 | 0.642 | 0.534 |
| illumination_clahe | discontinuity | 1832 | 0.956 | 0.815 | 0.880 |
| illumination_clahe | stain | 1131 | 0.844 | 0.721 | 0.778 |
