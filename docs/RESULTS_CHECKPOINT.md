# Results checkpoint — 12 December 2026

This repository records ongoing development, not a completed high-accuracy defect
classifier. The pipeline performs classical OpenCV processing and uses existing
vision LLMs for image-level multi-label classification. No YOLO detector or neural
network is trained. Four independent labels may coexist: pore, deposit,
discontinuity and stain. Binary good/bad is operationally annotation absence/presence,
not industrial weld acceptance.

## Frozen reference experiment v2

The method was fixed before selecting 100 new low-resolution images: 80 annotation-
positive and 20 annotation-negative. Earlier development and consumed holdout capture
groups, paired images, exact decoded duplicates and invalid rectangle components
were excluded. Visually similar near-duplicates were not exhaustively identified.
Class supports: pore 33, deposit 38, discontinuity 79, stain 51; labels overlap.

Model: `gemini-3.5-flash-lite`. Four fixed whole-reference photographs and their
labels were provided; query labels and query annotation rectangles were withheld.
The original and processed photographs were requested separately under the same
prompt and settings. All 200 tasks completed, with 17 recorded failed attempts
retained in local history. API completion is separate from classification accuracy.

Processing: float Gaussian background subtraction (sigma max(2, height/4)), offset
128, clipping/rounding, then CLAHE with clip limit 2 and grid (4,2). Native image
dimensions were preserved. The reference protocol and exact parameters are in
[the experiment documentation](FINAL_REFERENCE_TEST_V2.md).

| Condition | Macro-F1 | Correct class decisions | Exact label sets | Binary accuracy | Balanced binary accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.696 | 288/400 (72.0%) | 30/100 | 82.0% | 85.0% |
| Background correction + CLAHE | 0.729 | 296/400 (74.0%) | 26/100 | 85.0% | 79.4% |

| Class | Original F1 | Processed F1 | Original FP | Processed FP |
| --- | ---: | ---: | ---: | ---: |
| Pore | 0.627 | 0.683 | 24 | 21 |
| Deposit | 0.675 | 0.617 | 15 | 27 |
| Discontinuity | 0.779 | 0.886 | 1 | 4 |
| Stain | 0.705 | 0.731 | 6 | 8 |

In this sample, processing increased Macro-F1 by 0.033, with its largest class-F1
gain for discontinuity. Deposit false positives increased. Binary annotation-
negative images incorrectly predicted positive increased from 2/20 to 6/20,
explaining the decline in balanced binary accuracy. Exact label-set accuracy also
declined. Therefore, "85% accuracy" alone is an incomplete description.

These results describe a deliberately enriched sample. They do not establish a
population estimate, industrial acceptance, statistical significance or a universal
benefit of preprocessing. The holdout was valid for the frozen method at execution.
It has since been consumed and cannot be reused as an untouched test of later
changes. Historical scores are preserved even while development continues.

## Subsequent development diagnostics

The following comparisons use the same eight selected low-resolution development
queries. They are not representative independent tests and are not comparable to
the 100-image scores as though they used the same sample.

| Method | Macro-F1 | Exact label sets | Binary accuracy |
| --- | ---: | ---: | ---: |
| Previous whole-reference baseline, Flash-Lite | 0.856 | 4/8 | 87.5% |
| Class-specific references and separate binary decisions, Flash-Lite | 0.671 | 2/8 | 100.0% |
| Whole-reference protocol, Hydrogen | 0.811 | 3/8 | 87.5% |

The class-specific package used 24 new reference specimens disjoint from prior
development and both consumed holdouts, three target-positive and three target-
negative references per class, and original/processed query views. Deposit recall
improved in this pilot, but its false positives increased and stain classification
degraded. The package was not expanded.

Hydrogen used the same visual inputs, reference photographs and prompt as the
whole-reference baseline. The initial 2048-token limit caused blank MAX_TOKENS
responses during reasoning; these were retained as errors, never treated as all-
false predictions. A separate 8192-token protocol completed all eight queries.
Its output-token cap differs from the baseline's 2048, so this is not a strictly
identical-generation-settings model comparison. Pore F1 declined from 0.750 to
0.571; the other three class-F1 values were unchanged. It was not expanded.

## Current direction and reproducibility

A native-versus-downsampled high-resolution development experiment has been
proposed but has not been executed. The high-resolution subset's median dimensions
are 779x192 pixels. It contains zero annotation-negative images and discontinuity
annotations on all 1022 images, so it cannot independently evaluate binary
specificity or discontinuity specificity.

[Aggregate result data](../reports/experiment_checkpoint.json) includes class counts,
paired changes, protocol hash and hashes of the local source metric files. No raw
responses, private manifests, query images or API keys are included. The generated
reference request template embeds images and is ignored by Git alongside runtime
outputs. The individual scripts form a chronological experiment workflow; later
runners require earlier local manifests/responses. A clean clone lacks that state,
and reissuing model requests need not reproduce exact historical responses.

See the individual method documents for preparation/dry-run commands and context
requirements. Preserve all failure history. Do not mix cached responses from
different prompts, model IDs, generation settings or visual inputs. Paper detector
mAP and this project's image-level classification metrics are different tasks.


## Later development

See [the 13 December development checkpoint](DEVELOPMENT_CHECKPOINT_2026_12_13.md).
The historical results above remain unchanged; the newer diagnostics are not
new held-out accuracy measurements.
