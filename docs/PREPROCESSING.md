# Development preprocessing experiment

Current state: 30 development images, three paired variants, no model predictions
and no final test evaluation. These candidates are not claimed to be optimal.

## Variants

| Directory | Operation | Purpose |
| --- | --- | --- |
| original | Unchanged decoded grayscale pixels, exported losslessly as PNG | Reference input |
| contrast | Per-image percentile contrast stretching, 1st to 99th percentile | Expand the usable intensity range |
| contrast_bilateral | Same stretched image followed by a bilateral filter | Explore mild smoothing while retaining intensity boundaries |

The contrast mapping is `round(clip((pixel - p1) * 255 / (p99 - p1), 0, 255))`.
If the two percentiles coincide, the image is unchanged. Pixel intensity is 0-255.
Percentiles are computed independently for each image without labels or global
test-set statistics. Stretching can clip important dark or bright details, so
stronger contrast is not automatically better classification.

Bilateral settings: diameter 5, sigmaColor 15, sigmaSpace 3, reflected borders
(`BORDER_REFLECT_101`). The filter is a weighted local average that accounts for
spatial distance and intensity difference. It may still suppress small pores or
alter texture. The unfiltered contrast variant is kept for a direct comparison.

No boxes, class labels, source filenames, object cropping, super-resolution or
model-generated content are added. Model inputs retain their native pixel sizes.
The review sheets use identical nearest-neighbour magnification for the three
versions of a given sample; this enlargement is not part of the model inputs.

## Reproduce

From the repository, after preparing the development set:

```powershell
python scripts/preprocess_images.py
```

Defaults: `--input outputs/development/images`,
`--config configs/preprocessing_v1.json`, `--output outputs/preprocessing-v1`.
Existing nonempty output is protected. When changing parameters, choose a new
versioned output directory. This first review tool supports small grayscale
development images up to 380x175 pixels; it does not silently resize large inputs.

## Outputs

- `variants/original/`, `variants/contrast/`, `variants/contrast_bilateral/`:
  30 PNG files each, with matching anonymous sample IDs. Send one version at a time
  in independent model requests; do not send three-version comparison sheets.
- `review/comparison_01.jpg` through `comparison_05.jpg`: human-only comparisons.
- `image_manifest.csv`: source and output SHA-256 hashes for reproducibility.
- `image_statistics.csv`: intensity statistics and average pixel change. These
  are diagnostics, not accuracy, perceptual quality or evidence of improvement.
- `config.json`, `summary.json`: settings, runtime versions and experiment status.

## Before classification

Verify free access and practical quota for an image-capable model with a small
development pilot. Use the same model identifier and prompt in every condition.
Keep private manifests and ground-truth labels outside the model input. Freeze
parameters after development, then evaluate on a separate fixed test set.

The development set is category-enriched and cannot estimate dataset-wide
performance. No accuracy results should be reported from these image statistics.
