# Development checkpoint - 13 December 2026

The project remains in development. Recent classical-processing candidates did
not establish a reliable improvement over full Gaussian background correction
+ CLAHE 2.0. Keep that method as the working baseline; do not present it as a
finished industrial classifier. Binary good/bad remains annotation absence or
presence, not physical weld acceptance.

## Recent fresh matched comparisons

Same twelve selected development queries, four original whole-image references,
Gemini 3.5 Flash-Lite, prompt and generation settings. Two actual requests per
condition/image: 48 logical tasks in EACH experiment, including fresh controls.
Repeat labels exist only in local metadata, so repeated request bodies are
identical. All successful records and raw response parsing were revalidated
and each saved evaluation was reproduced offline for this checkpoint.

| Matched development comparison | Current mean Macro-F1 | Candidate mean Macro-F1 |
| --- | ---: | ---: |
| Bounded morphology | 0.735 | 0.740 |
| Watershed-supported morphology | 0.696 | 0.631 |
| Homomorphic correction + CLAHE | 0.705 | 0.688 |

Each row is its own fresh matched experiment. Do not rank candidates from
different rows as though their controls came from one shared run. Baseline
answers vary between runs and between identical-request repeats. Means above
average two repeat Macro-F1 scores; they do not create 24 independent images
or estimate population uncertainty reliably. These repeatedly examined queries
are not representative untouched tests. Supports are pore 4, deposit 6,
discontinuity 10, stain 6, with two annotation-negative queries; labels overlap.

Bounded morphology raised pore F1 from 0.400/0.400 to 0.545/0.600 in its two
repeats, but other classes deteriorated and overall benefit was not consistent.
Watershed left pore predictions unchanged and reduced aggregate scores.
Homomorphic correction + CLAHE also scored below its own control in both
repeats. Neither the one-repeat 100% binary score nor a favorable class score
is a final accuracy result. Preserve both gains and failures.

## Earlier parameter diagnostics

The twelve-image soft-refinement check reduced Macro-F1 from 0.794 to 0.638;
its controls were historical cached responses. The later six-image 2x2 factor
experiment used entirely fresh responses, twice per cell: mean Macro-F1 was
0.717 for full correction + CLAHE 2.0; 0.583 for half correction + CLAHE 2.0;
0.723 for full correction + CLAHE 1.0; 0.582 for half correction + CLAHE 1.0.
The tiny 0.006 difference between full-correction variants is not evidence of
a meaningful advantage. Do not mix these six-image scores with the twelve-image
table or earlier 26-image results.

## Offline feasibility checks

- Selective morphology support touched 13/31 pore rectangles. Watershed support
  touched 31/31 and at least half the area of 29/31, but also expanded mean image
  support from 19.7% to 37.4%, including normal-looking texture. Rectangle support
  is not defect localization or classification accuracy; the subsequent LLM
  comparison did not improve. Boxes are not pixel masks.
- Automatic weld ROI proposals left 24/26 photographs unchanged, removed only
  0.368% mean area, and partly cut one discontinuity rectangle in dev_007. This
  crop candidate was not submitted to the LLM.
- Homomorphic processing uses fixed log-frequency illumination correction and
  native dimensions; its standalone clipping/contrast statistics were treated
  only as diagnostics. The actual evaluated candidate included CLAHE.

## Reproduction and scope

See [classical refinement](CLASSICAL_REFINEMENT_CHECK.md),
[factor/repeatability diagnostic](PROCESSING_FACTORIAL_REPEAT.md),
[bounded morphology comparison](MORPHOLOGICAL_CHECK.md),
[watershed comparison](WATERSHED_CHECK.md),
[ROI audit](WELD_ROI.md), and
[homomorphic comparison](HOMOMORPHIC_CHECK.md).

The [machine-readable snapshot](../reports/development_checkpoint_2026_12_13.json)
contains reproduced per-class metrics, paired fixed/broken decisions,
repeatability, exact-set/binary metrics, returned model versions and provenance
hashes. It contains no API keys, image bytes, raw model response text or private
source-image/label CSV. Full raw results remain in the local ignored outputs/
folders; do not delete them. The dataset download/import workflow remains in
README. A fresh clone cannot regenerate API responses offline without those
local records or new API calls.

The [12 December checkpoint](RESULTS_CHECKPOINT.md) and its 100-image frozen
experiment are preserved. Its 0.729 processed Macro-F1 describes the frozen
method at execution; that holdout has since been consumed and is not an untouched
test for these changes. No new final test has been run for recent candidates.

Next work is an audit of persistent class confusions, source/annotation alignment
and evaluation semantics before another processing change. This is a planned
audit, not an assertion that annotations are wrong.
