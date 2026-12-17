# Gemini 3.5 Flash-Lite results

This archive covers all 25 completed Gemini 3.5 Flash-Lite runs available in the project workspace. Two early diagnostics were evaluated offline from saved predictions.

- [all_results.json](all_results.json) contains 37 aggregate reports, including per-class metrics, matched comparisons, repeatability diagnostics, and holdout results.
- [condition_metrics.csv](condition_metrics.csv) contains 93 condition rows from reports with standard metrics.
- [Dilara's Gemini 3.1 development results](../dilara_results/filter_comparison.md) remain separate.

## Dilara's two filters, repeated with 3.5

The original image, black-hat (elliptical 9x9 kernel), and Gaussian blur (3x3, sigma 0.5) were compared on the same 30 development images. All 90 tasks completed. Eleven failed attempts recovered through retries.

| Image condition | Macro-F1 | Exact label sets | Binary accuracy | Balanced binary accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.471 | 4/30 | 80.0% | 72.0% |
| Black-hat | 0.410 | 2/30 | 76.7% | 62.0% |
| Gaussian blur 3x3 | 0.387 | 4/30 | 83.3% | 74.0% |

Keep development results separate from the historical holdout tests. Compare every condition with its matched control. Some runs share images or reuse responses, and some reports summarize subsets of the same predictions. Counts and scores cannot be pooled. Binary metrics refer to the presence of dataset annotations. The [frozen 100-image test](../../docs/RESULTS_CHECKPOINT.md) reports Macro-F1 of 0.696 for the original image and 0.729 for Gaussian background correction plus CLAHE.

The archive contains aggregate metrics. API keys, images, private manifests, individual predictions, and raw API responses are excluded.

## Runs

| Run | Scope | Completed tasks | Reports |
| --- | --- | ---: | --- |
| auxiliary-check-v1 | development | 36 | evaluation |
| bilateral-development-v1 | development | 78 | evaluation, subset_evaluation |
| candidate-views-v1 | development | 24 | evaluation |
| classical-refinement-check-v1 | development | 24 | evaluation, paired_comparison |
| classical-v2-pilot | development | 18 | evaluation |
| classwise-pilot-v1 | development | 32 | evaluation |
| development-v1 | development | 90 | evaluation |
| dilara-top2-development-v1 | development | 90 | evaluation |
| fewshot-development-v1 | development | 52 | evaluation, subset_evaluation |
| fewshot-v1 | development | 12 | evaluation, matched_comparison |
| filter-chains-v1 | development | 32 | evaluation |
| final-reference-test-v2 | frozen_100_image_test | 200 | evaluation, final_report |
| final-test-v1 | earlier_100_image_holdout | 300 | evaluation |
| homomorphic-check-v1 | development | 48 | evaluation, paired_report |
| illumination-check-v1 | development | 48 | evaluation |
| illumination-development-v1 | development | 104 | evaluation, subset_evaluation |
| morphological-check-v1 | development | 48 | evaluation, paired_report |
| pilot-v1 | development | 9 | evaluation |
| processing-factorial-v1 | development | 48 | evaluation, factorial_report |
| prompt-v2-check | development | 12 | matched_comparison |
| reference-atlas-v1 | development | 24 | evaluation |
| reference-guides-v1 | development | 24 | evaluation |
| scale4-check | development | 12 | matched_comparison |
| watershed-check-v1 | development | 48 | evaluation, paired_report |
| whole-reference-development-v1 | development | 26 | evaluation, protocol_comparison, subset_evaluation |
