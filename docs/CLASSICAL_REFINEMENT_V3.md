# Controlled classical processing refinement v3

The active objective is classical image processing. No new model, reference bank,
prompt, resize or classification request is introduced in this step. Existing
test inputs, responses and frozen protocols remain unchanged.

## Question

Can gentler background correction and local contrast make annotated small defects
easier to inspect while amplifying less normal texture, glare and other surface
appearance? This is a development hypothesis, not an accuracy claim.

| Export | Background correction gain | CLAHE clip limit | Bilateral first |
| --- | ---: | ---: | --- |
| original | 0 | none | no |
| current | 1.0 | 2.0 | no |
| half_correction | 0.5 | 2.0 | no |
| half_soft_clahe | 0.5 | 1.0 | no |
| bilateral_half_soft | 0.5 | 1.0 | yes |

Adjacent processed conditions change one setting at a time: correction gain, CLAHE
limit, then presence of mild bilateral filtering. The full parameter file is
`configs/classical_refinement_v3.json`. All 26 existing development query images
are used; the four fixed reference images are excluded.

For each processed condition, let B be the Gaussian estimate of the background.
The float correction is I - alpha * B + alpha * 128, followed by clipping,
rounding to uint8 and CLAHE. Gaussian sigma is max(2, image height/4) with reflected
border; CLAHE grid is (4,2). The optional bilateral filter uses diameter 3,
sigmaColor 10 and sigmaSpace 1 before background estimation and correction.
Gain reduction also changes how strongly intensity is recentered toward 128; it is
not a spatially selective removal of reflections. No highlight reconstruction,
super-resolution, sharpening or synthetic detail generation is performed.

## Outputs and verification

`outputs/classical-refinement-v3` contains:

- `variants/`: 130 bare grayscale PNGs (26 x 5) at native dimensions.
- `diagnostics/`: 78 background/absolute-change maps for inspection, not model inputs.
- `processing_statistics.csv`: clipping, intensity and pixel-change measurements.
- `preparation_manifest.json`: settings, source hashes and output hashes.
- `review/index.html`: human-only six-panel comparisons for all 26 queries.
- `review/rectangle_contrast.csv`: annotated-box mean intensity minus surrounding
  unannotated-context mean, measured separately for each condition.

Generation reads anonymous original PNGs and settings only, never source labels,
manual boxes or predictions. Original exports must be byte-identical to input
PNGs, and `current` must exactly reproduce every existing native
`illumination_clahe` export. Existing different outputs are rejected.

Review first verifies the sealed generated inputs, then separately checks source
image identity and annotations. Ground-truth rectangles appear only in the second
panel of each human review sheet. No manual box changes processing. Annotation-
negative samples are also shown. The source data and generated-input manifest
remain unchanged by review generation.

## How to inspect

Start with dev_006 (small deposit), dev_008 (small pores and deposit), dev_017
(surface appearance previously confused with pore/deposit), and dev_004/dev_013
(no four-class annotations). Then inspect the remaining images to avoid selecting
a variant based solely on a favorable example.

1. Locate each annotated region in the original and follow it across conditions.
2. Inspect whether its shape/context remains visible after smoothing and contrast.
3. Check whether reflections and regular texture begin to resemble cavities or
   localized material deposits.
4. Compare adjacent processed variants to identify the effect of each changed
   parameter. A sharper-looking overall image is not sufficient justification.

Rectangle/context contrast is only an intensity diagnostic. Rectangles are not
pixel segmentation masks, and their context can contain real unannotated material
or another effect. The context excludes every manually annotated rectangle but
is not certified physically normal. No manual-box-localization accuracy, defect
preservation percentage or objective best-image score can be inferred from it.
Likewise, entropy, clipping, saturation and mean pixel change are not classification
accuracy. Zero clipping does not rule out distorted appearance or loss of weak
details; lower pixel change is not automatically better either.

The current correction's mean pre-clipping fraction is about 0.008% over these
26 images. Thus widespread intensity clipping is not established as the main
failure mechanism. Its mean absolute change from the original is about 28.69 gray
levels; the softer CLAHE variant is about 16.62 and its bilateral version about
16.47. These values characterize processing strength, not improvement.

## Commands

```powershell
python scripts/prepare_classical_refinement.py --generate-only
python scripts/prepare_classical_refinement.py --review
python scripts/prepare_classical_refinement.py --verify
```

No command above calls an API or reads an API key. This step measures no LLM
accuracy. Choose a small set of visually justified processing candidates before
any later comparison under fixed model, prompt and references. Keep the consumed
100-image holdout as a historical record; use development images for refinement.
