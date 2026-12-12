# Lecture-based classical image processing: development v2

The percentile stretch and bilateral baseline did not adequately distinguish
the four LoHi-WELD classes. In particular, discontinuity recall was poor.
That result motivates further development; it is not evidence that the project
is finished. This update compares classical processing alternatives on the
original 30 development images, before spending more API requests.

## Methods and the actual lecture notes

Source: the 34-page scanned lecture notes `ilovepdf_merged (2)(1).pdf`,
SHA-256 `f144b8010ec481e7e9525b707934e13b8ab0470d57dfaebcb13ae0289bba8395`.
Page numbers below are PDF page numbers, not chapter numbers. All 34 pages
were visually reviewed. Pages 1-8 cover linear algebra, sampling and geometric
transforms; 9-16 enhancement and spatial filters; 16-21 colour processing and
gradients; 21-30 edge detection, morphology and thresholding; 31-34 discrete
signals, LTI systems and convolution.

| Method | Lecture pages | Purpose in this experiment | Main risk |
| --- | --- | --- | --- |
| Global histogram equalization | 10-12 | Compare redistribution of intensity levels with local enhancement | May overemphasize reflections and texture |
| CLAHE | 12 | Increase local contrast with histogram clipping | Can amplify compression artifacts and surface texture |
| Median filter | 13 | Test whether removing isolated intensity fluctuations helps | Small real pores can also be removed |
| Gaussian smoothing, unsharp masking | 13, 15-16, 26-27 | Add a mild high-frequency residual to the CLAHE image | Sharpening can amplify noise and create halos |
| Sobel gradient magnitude | 20-22, 25 | Inspect first-derivative responses around boundaries | A normal bead also has strong boundaries |
| Laplacian | 14-15, 24-26 | Inspect second-derivative responses | Very sensitive to noise; response is not a defect label |
| Canny | 27-28 | Inspect linked and thinned edges | Reflections and regular ripples also create edges |
| Otsu thresholding | 29-30 | Inspect separation into bright and dark regions | Dark regions are not necessarily defects |
| Erosion and morphological boundary extraction | 22-23 | Extract the inner boundary of a thresholded region | Binary shapes lose grayscale and texture information |

Background subtraction is an experimental adaptation of spatial smoothing and
image subtraction. It is not presented as a separately named method in these
notes. It assumes broad intensity changes can partly be estimated by a Gaussian
background. Broad real defects can also be suppressed, so this branch must be
compared with the original rather than used unconditionally.

## Exported photograph candidates

The six conditions preserve the same native grayscale dimensions:

1. `original`: unchanged decoded development pixels.
2. `histogram_eq`: global histogram equalization.
3. `clahe`: CLAHE with clip limit 2.0 and a grid of **4 columns by 2 rows**.
4. `median_clahe`: 3x3 median, then the identical CLAHE settings.
5. `clahe_unsharp`: CLAHE, then `g = f + 0.75 * (f - Gaussian(f))`,
   using a 3x3 Gaussian kernel with sigma 0.8.
6. `illumination_clahe`: estimate background using Gaussian sigma
   `max(2, height/4)`, compute `f - background + 128`, then apply CLAHE.

`tileGridSize=(4,2)` means the **number of tiles**, not 4x2 pixels per tile.
An 8x8 grid on an image only 33-50 pixels high would use very small tiles.
These settings are starting hypotheses, not optimized values.
All subtraction and sharpening are performed in floating point before clipping
and rounding to uint8. No enlargement, generated texture, super resolution,
annotation-dependent crop or ground-truth overlay is applied to model inputs.

The five diagnostic maps are stored in `diagnostics/`:
Sobel magnitude, absolute Laplacian response, Canny, an inverse Otsu mask and
the mask's inner boundary `A - erode(A)` with a 3x3 cross kernel. Edge maps
use a mild Gaussian-smoothed CLAHE image. Otsu is applied to CLAHE directly.
Derivative magnitudes are scaled by their own 99th percentile for display;
this display scale is not an absolute physical measurement.
The outer image boundary uses a zero binary border during erosion.

The maps are **not pixel-level ground truth, defect segmentation or class
predictions**. The dataset provides boxes, not exact pixel masks. For example,
a sample without annotated defects still has many Canny edges. Feeding only
edges or binary masks to a vision model can discard the appearance needed to
distinguish stain, deposit and pore. The first model comparison therefore uses
photographs, not these diagnostic maps.

## Local preparation and review

From the repository root:

```powershell
python scripts/prepare_classical_v2.py
python scripts/prepare_classical_v2.py --verify
Start-Process .\outputs\classical-v2\review\index.html
```

There are 180 photograph PNGs (30 x 6), 150 diagnostic PNGs (30 x 5), and
60 human-review sheets. Integer nearest-neighbour enlargement is used only
inside review sheets. The native PNGs remain separate. `image_statistics.csv`
records contrast, clipping and pixel changes for inspection; these values are
not classification accuracy and must not be used as a substitute for it.

Preparation reads only the anonymous development PNGs and the settings file.
It does not read source filenames, annotation JSON, private labels or model
predictions, and makes no network requests. Source/output hashes, software
versions, exact settings and script hash are saved. Existing outputs are not
overwritten; `--verify` checks their source/settings/image identities.

## First paired model diagnostic

The first small comparison keeps the original prompt, requested model
`gemini-3.5-flash-lite`, native image size and generation settings fixed.
It changes preprocessing only:

| Condition | What it isolates |
| --- | --- |
| Original | Reused baseline response with identical input bytes |
| CLAHE | Local histogram enhancement compared with original |
| CLAHE + unsharp | Effect of adding sharpening to the CLAHE condition |

Use the fixed development subset `dev_001`, `dev_003`, `dev_004`, `dev_006`,
`dev_008`, `dev_013`: four annotation-positive and two annotation-negative
images, with all four classes represented. The sample was selected for
diagnosis and is too small for a reliable performance claim.

```powershell
python scripts/run_filter_pilot.py --dry-run
python scripts/run_filter_pilot.py
```

There are 18 task records, with six original responses copied and verified
from the existing 30-image development baseline. Only **12 new successful
responses** are required, plus any recorded transient retry attempts. Free-tier
availability and remaining quota are not assumed. HTTP 429 stops the run;
rerunning the command resumes and does not resend successes. No automatic
switch to a different model or paid tier occurs. Returned model versions are
recorded; a provider alias changing version is an additional comparison limit.
All review sheets, labels and original filenames stay out of the API payload.

After completion the existing offline evaluator reports per-class precision,
recall and F1, macro F1, exact multilabel match, binary accuracy and balanced
accuracy. Read discontinuity recall and false positives on negative samples,
not binary accuracy alone. A visually sharper image is not evidence of a better
classifier. If this small check is useful, expand to all 30 development samples
with an explicitly separate output directory:

```powershell
python scripts/run_filter_pilot.py --all-development --output outputs/gemini-3.5-classical-v2-development --dry-run
```

The full run has 90 tasks, 30 reused original responses and 60 new tasks.
Do not automatically run every candidate over the full dataset. Investigate
which errors changed, and make the next comparison explicit.

## Validation boundaries and next development

The earlier 150-image holdout has already been evaluated for the old method.
Keep its results as a baseline evaluation. It cannot be called an untouched
test for a method developed after inspecting those results. These new
parameters use only the original development images. After choosing a method,
use a fresh capture-group- and duplicate-disjoint holdout, excluding development
images, the earlier holdout, their paired crops and all other explored images.

Filters cannot recover missing detail from a tiny crop or guarantee that the
model interprets the dataset's discontinuity definition correctly. If failures
persist, investigate explicit class definitions and development-only visual
examples in a separate experiment; do not change both prompt and filters and
attribute the combined change to filtering. Good/bad here remains a proxy for
the presence of these annotations, not industrial acceptance certification.

## Implementation references

- OpenCV CLAHE API: https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html
- OpenCV thresholding: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
- OpenCV morphology: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- OpenCV Laplacian: https://docs.opencv.org/4.x/d5/db5/tutorial_laplace_operator.html

No accuracy improvement is claimed before saved model responses are evaluated.
