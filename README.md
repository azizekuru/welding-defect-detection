# Welding Defect Classification Using Classical Image Processing and a Vision LLM

Digital Image Processing course project at Gebze Technical University.
Developed by Sultan Azize Kuru and Dilara.

## Objective

Apply classical image processing with Python/OpenCV, then classify the resulting
images with an existing vision-capable LLM accessed without payment. Compare the
same model on original and processed images against LoHi-WELD image-level labels.
Predict the presence of pores, deposits, discontinuities and stains independently;
one image can contain several types. We do not train a model or implement YOLO.
Research question: does classical preprocessing improve LLM classification?

## Current checkpoint: development continues

Classical preprocessing, few-shot vision classification, annotation-blind region
proposals and class-specific reference experiments are implemented. We use existing
vision models; we do not train a neural network. The project is still being improved.

A frozen paired experiment has been completed on **100 new low-resolution images**
(80 annotation-positive, 20 annotation-negative), excluding earlier development/test
capture groups and exact decoded duplicates. Its requested model was
`gemini-3.5-flash-lite`, using four fixed whole-reference examples.

| Input condition | Macro-F1 | Class-decision accuracy | Exact label sets | Binary accuracy | Balanced binary accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.696 | 72.0% | 30/100 | 82.0% | 85.0% |
| Background correction + CLAHE | 0.729 | 74.0% | 26/100 | 85.0% | 79.4% |

Preprocessing improved average class F1 in this sample, while deposit false
positives increased and exact label-set accuracy declined. Binary accuracy alone
must not be reported as overall defect-type classification accuracy. These scores
describe an enriched sample, not industrial acceptance or natural prevalence.

Further development has started because the remaining class errors are substantial.
The completed holdout is now a historical evaluation of that frozen version; it
must not be reused as an untouched test for later changes. A small class-specific
reference pilot and a Hydrogen model pilot did not improve their matched development
baselines. A high-resolution comparison has been proposed but has not been run.

See [the results and limitations](docs/RESULTS_CHECKPOINT.md),
[aggregate result data](reports/experiment_checkpoint.json),
[the classical methods](docs/CLASSICAL_V2.md) and
[the frozen holdout protocol](docs/FINAL_REFERENCE_TEST_V2.md).

Raw datasets, API keys, response histories, anonymous query images and generated
request payloads are kept locally. The scripts describe a sequence of experiments;
several later runners require intermediate local manifests and saved responses.
A fresh clone does not contain that runtime state, and regenerating model responses
is not guaranteed to reproduce exact historical answers. Start with dataset import
and inspection below, then follow the relevant experiment document.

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
.\.venv\Scripts\python.exe scripts/import_dataset.py --source "C:\path\to\extracted-lohi-weld"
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

## Experiment workflow

1. Prepare 30 development images spanning the four classes and annotation-negative
   examples. Keep labels private, use anonymous image names, and reserve capture
   groups and duplicates from any future test set.
2. Verify free image-input access and quotas for one model with a small pilot.
3. Develop classical preprocessing only on development images. Inspect the effect
   of contrast enhancement, filtering, thresholding and morphology on small defects.
4. Fix preprocessing parameters and a prompt returning four boolean class values.
   Record the exact model identifier, settings and request dates.
5. Create an independent, fixed test set before final evaluation. Never send labels,
   annotation rectangles, original OK/NG filenames or prior model answers as inputs.
6. Run paired original-only and processed-only requests, independently, with the
   same model and prompt. Save raw responses, parse errors and request failures.
7. Report binary accuracy/balanced accuracy, per-class precision/recall/F1,
   macro-F1 and exact label-set accuracy. Include class supports and a majority
   baseline. Inspect both improvements and degradation, then write the report.

The main experiment uses the low-resolution subset because it has both positive
and annotation-negative images. High-resolution data can support a separately
reported supplementary experiment. The paper's detection mAP is not directly
comparable to our image-level classification metrics.

## Prepare the development set

```powershell
python scripts/prepare_development.py
```

This writes 30 anonymous, unannotated, lossless grayscale PNG images to
`outputs/development/images/`. Only unannotated originals or verified processing exports may be sent to the model.
`private_manifest.csv` contains true labels and source identifiers for offline
evaluation; never send it to the model. `reserved_development_images.csv` records
all related crops and identical JPEGs to exclude when constructing the test set.
The known malformed-box capture group is excluded pending review. The four
low-resolution examples already shown during exploration are development samples.

Selection uses seed 464, one image per capture group and at least five images
containing each defect type and five without annotated defects. Labels overlap;
this is an enriched development sample, not an estimate of natural prevalence.
The script refuses to overwrite nonempty output. Original data is unchanged.
This preparation step creates neither test images nor LLM predictions.

## Classical preprocessing candidates

```powershell
python scripts/preprocess_images.py
```

This exports three versions of each development image: original, percentile
contrast stretching (1-99%), and contrast stretching followed by mild bilateral
filtering. The 90 anonymous images retain native dimensions. Five human-only
review sheets compare variants side by side. Parameters, hashes and image
statistics are saved with the outputs; these are not classification metrics.

See [the preprocessing notes](docs/PREPROCESSING.md) for settings, reproduction
and limitations. These are the initial candidates; subsequent baseline evaluation and ongoing development are described above. Generated outputs are ignored by Git.


## Development checkpoint - 13 December 2026

Recent matched repeated diagnostics did not establish a reliable improvement
over the current background correction + CLAHE baseline. These are small,
repeatedly examined development subsets, not new final-test accuracy.

| Matched development comparison | Current mean Macro-F1 | Candidate mean Macro-F1 |
| --- | ---: | ---: |
| Bounded morphology | 0.735 | 0.740 |
| Watershed-supported morphology | 0.696 | 0.631 |
| Homomorphic correction + CLAHE | 0.705 | 0.688 |

Each row has its own fresh control responses; cross-row ranking is not justified.
See [the current development checkpoint](docs/DEVELOPMENT_CHECKPOINT_2026_12_13.md)
for per-class tradeoffs, repeatability, offline ROI/morphology audits and links to
reproduction scripts. The [historical frozen checkpoint](docs/RESULTS_CHECKPOINT.md)
is preserved separately. Data, generated photographs and raw API runs stay local.
