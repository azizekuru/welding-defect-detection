# Filter comparison — development results

Offline recalculation from saved predictions; no Gemini/API requests.
Development diagnostics only; not independent final-test results.

| Condition | Correct class decisions | Exact label sets | Macro-F1 | Binary accuracy | Balanced binary accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| blackhat_only | 80/120 (66.7%) | 4/30 | 0.635 | 83.3% | 50.0% |
| gaussian_blur_3x3 | 78/120 (65.0%) | 3/30 | 0.619 | 86.7% | 60.0% |
| gaussian_blur | 78/120 (65.0%) | 4/30 | 0.616 | 86.7% | 60.0% |
| blackhat_linear | 70/120 (58.3%) | 0/30 | 0.609 | 83.3% | 50.0% |
| original [gemini-blackhat-development-v1] | 76/120 (63.3%) | 4/30 | 0.609 | 90.0% | 70.0% |
| gaussian_blackhat | 78/120 (65.0%) | 5/30 | 0.606 | 83.3% | 58.0% |
| original [gemini-adaptive-threshold-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-blackhat-bilateral-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-blackhat-clahe-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-blackhat-linear-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-contrast-illumination-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-denoising-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-gaussian-blackhat-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-sharpening-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| original [gemini-tophat-development-v1] | 75/120 (62.5%) | 3/30 | 0.605 | 86.7% | 60.0% |
| linear_normalization | 75/120 (62.5%) | 4/30 | 0.602 | 86.7% | 60.0% |
| contrast_bilateral | 75/120 (62.5%) | 4/30 | 0.600 | 86.7% | 60.0% |
| tophat_only | 73/120 (60.8%) | 0/30 | 0.599 | 83.3% | 50.0% |
| blackhat_clahe | 67/120 (55.8%) | 1/30 | 0.591 | 83.3% | 50.0% |
| laplacian_sharpen | 75/120 (62.5%) | 4/30 | 0.588 | 86.7% | 60.0% |
| nlm_h5 | 74/120 (61.7%) | 1/30 | 0.587 | 83.3% | 50.0% |
| gamma_0_8 | 72/120 (60.0%) | 3/30 | 0.581 | 83.3% | 50.0% |
| unsharp_mask | 71/120 (59.2%) | 2/30 | 0.580 | 83.3% | 50.0% |
| contrast | 71/120 (59.2%) | 3/30 | 0.575 | 83.3% | 50.0% |
| clahe [gemini-blackhat-clahe-development-v1] | 66/120 (55.0%) | 3/30 | 0.573 | 86.7% | 60.0% |
| clahe [gemini-contrast-illumination-development-v1] | 65/120 (54.2%) | 3/30 | 0.556 | 86.7% | 60.0% |
| adaptive_binary_inv | 74/120 (61.7%) | 2/30 | 0.556 | 80.0% | 48.0% |
| gaussian_background_correction | 67/120 (55.8%) | 2/30 | 0.547 | 83.3% | 50.0% |
| high_boost | 67/120 (55.8%) | 3/30 | 0.539 | 86.7% | 60.0% |
| bilateral_filter | 75/120 (62.5%) | 5/30 | 0.537 | 86.7% | 68.0% |
| median_blur_3x3 | 73/120 (60.8%) | 4/30 | 0.516 | 80.0% | 56.0% |
| blackhat_bilateral | 79/120 (65.8%) | 5/30 | 0.500 | 66.7% | 56.0% |
| adaptive_binary | 64/120 (53.3%) | 2/30 | 0.413 | 83.3% | 50.0% |

## Source runs

- **blackhat_only:** `gemini-blackhat-bilateral-development-v1; gemini-blackhat-clahe-development-v1; gemini-blackhat-development-v1; gemini-blackhat-linear-development-v1; gemini-gaussian-blackhat-development-v1`
- **gaussian_blur_3x3:** `gemini-denoising-development-v1`
- **gaussian_blur:** `gemini-gaussian-blackhat-development-v1`
- **blackhat_linear:** `gemini-blackhat-linear-development-v1`
- **original [gemini-blackhat-development-v1]:** `gemini-blackhat-development-v1`
- **gaussian_blackhat:** `gemini-gaussian-blackhat-development-v1`
- **original [gemini-adaptive-threshold-development-v1]:** `gemini-adaptive-threshold-development-v1`
- **original [gemini-blackhat-bilateral-development-v1]:** `gemini-blackhat-bilateral-development-v1`
- **original [gemini-blackhat-clahe-development-v1]:** `gemini-blackhat-clahe-development-v1`
- **original [gemini-blackhat-linear-development-v1]:** `gemini-blackhat-linear-development-v1`
- **original [gemini-contrast-illumination-development-v1]:** `gemini-contrast-illumination-development-v1`
- **original [gemini-denoising-development-v1]:** `gemini-denoising-development-v1`
- **original [gemini-development-v1]:** `gemini-development-v1`
- **original [gemini-gaussian-blackhat-development-v1]:** `gemini-gaussian-blackhat-development-v1`
- **original [gemini-sharpening-development-v1]:** `gemini-sharpening-development-v1`
- **original [gemini-tophat-development-v1]:** `gemini-tophat-development-v1`
- **linear_normalization:** `gemini-blackhat-linear-development-v1; gemini-contrast-illumination-development-v1`
- **contrast_bilateral:** `gemini-development-v1`
- **tophat_only:** `gemini-tophat-development-v1`
- **blackhat_clahe:** `gemini-blackhat-clahe-development-v1`
- **laplacian_sharpen:** `gemini-sharpening-development-v1`
- **nlm_h5:** `gemini-denoising-development-v1`
- **gamma_0_8:** `gemini-contrast-illumination-development-v1`
- **unsharp_mask:** `gemini-sharpening-development-v1`
- **contrast:** `gemini-development-v1`
- **clahe [gemini-blackhat-clahe-development-v1]:** `gemini-blackhat-clahe-development-v1`
- **clahe [gemini-contrast-illumination-development-v1]:** `gemini-contrast-illumination-development-v1`
- **adaptive_binary_inv:** `gemini-adaptive-threshold-development-v1`
- **gaussian_background_correction:** `gemini-contrast-illumination-development-v1`
- **high_boost:** `gemini-sharpening-development-v1`
- **bilateral_filter:** `gemini-blackhat-bilateral-development-v1; gemini-denoising-development-v1`
- **median_blur_3x3:** `gemini-denoising-development-v1`
- **blackhat_bilateral:** `gemini-blackhat-bilateral-development-v1`
- **adaptive_binary:** `gemini-adaptive-threshold-development-v1`
