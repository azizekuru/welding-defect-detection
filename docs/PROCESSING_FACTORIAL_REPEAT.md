# Separate processing factors and measure observed response repeatability

The previous softer-processing pilot changed background-correction gain and CLAHE
limit together and scored lower. This diagnostic separates those factors while
checking repeatability of exactly identical requests.

| Condition | Correction gain | CLAHE clip |
| --- | ---: | ---: |
| current | 1.0 | 2.0 |
| half_correction | 0.5 | 2.0 |
| full_soft_clahe | 1.0 | 1.0 |
| half_soft_clahe | 0.5 | 1.0 |

Gaussian sigma max(2, height/4), offset 128, reflected borders, CLAHE grid (4,2),
native dimensions and encoding remain fixed. There is no bilateral filter or
sharpening. Three cells exactly reproduce prior PNGs; full_soft_clahe is the one
new processing combination. All generation uses original images and settings,
without query annotations.

The model remains `gemini-3.5-flash-lite`, with the unchanged prompt, four original
whole-reference images/labels and generation configuration (temperature zero,
maxOutputTokens 2048, four-boolean JSON schema). Only query pixels differ between
processing cells. No query annotation, mask, crop, filename or prior model answer
is sent. No test image is used.

## Six queries, four cells, two repeats

Samples: dev_008, dev_009, dev_012, dev_013, dev_029, dev_030. They were selected
after inspecting earlier development errors and cover missed small defects and
changed decisions. They are neither representative nor independent validation
data. Class supports per repeat: pore 2, deposit 4, discontinuity 5, stain 2.
Only dev_013 is annotation-negative, making binary/balanced accuracy unstable.

All **48 logical tasks are fresh**: 6 x 4 x 2. Historical answers are validated
but not reused as new control responses. Within each condition, the two repeats
use byte-identical request bodies and images; repeat labels exist only in local
record metadata. Distinct cache keys force one request for each repeat rather
than deduplicating identical payloads. Resume skips only already successful
logical tasks in this specific run.

The fixed request schedule uses seed 4641312: each of two rounds shuffles query
order, then shuffles all four conditions per query. This avoids sending one
processing cell as a single batch. It does not eliminate temporal/service effects.
Input payloads and order are sealed before any inference result is read.

## Interpretation

The generic evaluation reports metrics for each condition/repeat separately on
the same six images. The additional factorial report contains:

- Macro-F1 for each repeat and their arithmetic mean per condition.
- Exact label sets for each repeat; no majority voting or merged prediction.
- Images and class decisions that changed between identical repeats, with class-
  specific sample IDs in JSON. There are 24 compared class-decision pairs per cell.
- One-factor score contrasts: correction gain at each fixed CLAHE limit, and
  CLAHE limit at each fixed correction gain, separately for both repeats.
- Descriptive disagreements with earlier full/half-soft historical answers.

Two repeats measure observed disagreement in this run, not a reliable population
variance estimate. Provider behavior or caching may influence repeatability.
Identical outputs here do not establish universal determinism. Averaging scores
does not create twelve independent images. Different returned model versions,
if any, are recorded. Do not claim statistical significance from six selected
development images or choose a filter from one favorable score. Inspect class-
specific false positives and missed defects in addition to averages. Disagreement
with old answers is not proof that request date alone caused a change.

## Run

```powershell
python scripts/run_processing_factorial.py --prepare-only
python scripts/run_processing_factorial.py --dry-run
python scripts/run_processing_factorial.py
```

Preparation/dry run make no API calls and read no key. Prepared inputs are under
`outputs/processing-factorial-inputs-v1`. Responses are under
`outputs/gemini-3.5-processing-factorial-v1`, with `evaluation` and
`factorial_report/comparison.md` subfolders. Existing source images, historical
responses and consumed holdouts are unchanged. Input/protocol differences are
rejected rather than silently mixed.

The real run asks for the key only in the hidden terminal prompt. All 48 tasks
must complete before reporting. HTTP 429 stops; transient errors use bounded
retries and preserve attempts. Repeat the same command to resume successes.
Installation does not commit or push.
