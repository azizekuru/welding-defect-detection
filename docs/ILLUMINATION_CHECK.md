# Pore/deposit error review and background-correction diagnostic

## Observed errors

The completed 26-query bilateral+CLAHE run has pore TP=3, FP=10, FN=1;
deposit TP=3, FP=6, FN=3. All ten pore false positives are long `_0` crops in
this selected development set. Crop type correlates with the observed errors;
it is not established as their cause and must not become a prediction shortcut.

Visual review of dev_006, dev_009, dev_020, dev_030, dev_008 and dev_012 used
original source JSON boxes for human inspection only. Some small dark/textured
regions in the falsely pore-positive images are annotated as stain. Dev_008 has
a small annotated pore that is missed; dev_012 has annotated deposit regions
that remain missed. These observations suggest inspecting tone/texture as well
as geometry. They do not establish whether model interpretation, low visual
detail or annotation ambiguity is the dominant cause. No annotation is changed.

Human-only sheet: `outputs/error-review-v3/pore_deposit_review.jpg`.
Its left column has ground-truth boxes; the middle is bilateral+CLAHE and right
is the existing background+CLAHE candidate. This sheet is never a model input.
Displayed regions are whole crops, and boxes are not pixel-level masks.

## Next candidate

The already prepared `illumination_clahe` condition is now evaluated:

1. Estimate a smooth grayscale background with Gaussian sigma `max(2,height/4)`.
2. Compute `original - background + 128` in float32, clip, round to uint8.
3. Apply CLAHE with clip limit 2.0 and a 4-column x 2-row grid.

This is the existing recipe in `configs/classical_v2.json`; no parameters are
tuned here. It does not include bilateral filtering. The new method is compared
against original and CLAHE, as well as the current bilateral+CLAHE baseline.
Comparison against CLAHE tests the added background-subtraction package.
Against bilateral+CLAHE, two different chains are compared, not one isolated
processing step. Broad real defects may also be suppressed by background
subtraction; no accuracy benefit is assumed from visual appearance alone.

## Selection and protocol

Twelve development queries:
dev_001, dev_004, dev_006, dev_008, dev_009, dev_012, dev_013, dev_020,
dev_026, dev_027, dev_029, dev_030.

This error-enriched subset includes all four eligible pore-positive images,
all six deposit-positive images, four previously false pore-positive images,
two annotation-negative images, ten discontinuity-positive and six stain-positive
images. Labels overlap. It was chosen after inspecting development errors;
it is not representative or an independent test. It must not be used to claim
general accuracy or superiority.

Four original reference images/labels, their order, original prompt, requested
model and generation settings stay unchanged. The model gets one native query
photograph, not a composite or annotation overlay. No query labels, source names,
human review sheets or previous answers are supplied. Reference labels only are
provided, as in all previous four-reference runs.

Four conditions x twelve queries = 48 task records. Thirty-six original/CLAHE/
bilateral+CLAHE answers are reused from the complete 26-query run; **twelve new
background+CLAHE answers** are requested. Baseline configuration, all source
responses, query/context hashes and the prepared background recipe/pixels are
validated. The original/CLAHE/bilateral source run must have all 78 successes.
The new candidate is recomputed to check its pixel identity before any request.

```powershell
python scripts/run_illumination_check.py --dry-run
python scripts/run_illumination_check.py
```

Dry run reads no key, makes no request and writes nothing. Actual output is
`outputs/gemini-3.5-illumination-check-v1`. Resume skips successes and preserves
failures; recorded transient retries can add requests. Quota availability is not
assumed. Each request includes the same four labelled reference images and one
unlabelled query. No model or billing change occurs.

Completion writes ordinary matched four-condition metrics and per-image errors
to `evaluation/`. Compare all conditions on these same twelve queries. Inspect
pore/deposit FP/FN and precision/recall/F1 as well as discontinuity/stain, macro
F1 and exact label matches. Do not compare the new twelve-query score directly
against a 26-query score. A promising candidate needs further development
evaluation and later a fresh independent holdout.

Median+CLAHE remains deferred because local visual inspection showed small
detail loss; global histogram equalization and auxiliary edge/morphology maps
remain separate possible candidates. This diagnostic does not cancel them.
