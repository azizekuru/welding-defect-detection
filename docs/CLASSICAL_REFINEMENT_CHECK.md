# Fixed-classifier check of softer classical processing

This is a small development comparison of two classical processing packages:

| Record condition | Actual processing | Responses |
| --- | --- | --- |
| whole_references | Existing full background correction + CLAHE clip 2.0 | Twelve immutable cached controls |
| half_soft_clahe | Background correction gain 0.5 + CLAHE clip 1.0 | Twelve new requests |

The control is already processed; it is not an original-photograph control. Both
use the same Gaussian sigma max(2, height/4), reference intensity 128, tile grid
(4,2), native dimensions and grayscale PNG encoding. No bilateral filtering,
sharpening, resizing, diagnostic maps, query boxes or query labels are supplied.

The requested model remains `gemini-3.5-flash-lite`, with the same four original
whole-reference photographs/labels, prompt, output schema and generation settings
as the completed whole-reference development run. The entire serialized control
request is reproduced byte-for-byte. Candidate request bodies replace only the
query image part. Existing reference-atlas optional-view wording is left unchanged;
no atlas is sent in either condition. No new reference bank or model is used.

The 26-image classical refinement preparation is recomputed and hash-verified
without using annotations before preparing requests. Only its bare PNG variants
are used; annotated human review sheets are never read as model inputs. Source
development protocols and all 26 valid baseline response records are checked.
The old twelve selected controls are copied byte-for-byte, with conflicts rejected.

## Sample and interpretation

The same twelve error-focused development queries used in earlier diagnostics:
dev_001, dev_004, dev_006, dev_008, dev_009, dev_012, dev_013, dev_020, dev_026,
dev_027, dev_029, dev_030. Supports: pore 4, deposit 6, discontinuity 10, stain 6;
two images are annotation-negative. These are repeatedly examined development
images, not an independent test or a representative population sample.

The primary diagnostic question is whether the softer processing reduces pore/
deposit false positives without losing true positives or damaging other classes.
Report TP/FP/FN and precision/recall/F1 for every class, exact label sets and binary
balanced accuracy. Do not choose a method from visual softness, overall binary
accuracy or fewer positive predictions alone.

The two packages change both correction gain and CLAHE limit. This classifier
check cannot isolate their individual contributions; the preceding offline
five-condition review does allow viewing the separate visual changes. Controls
come from earlier request dates; inference variability and provider updates are
not independently measured. Requested and returned model identifiers are recorded.
There is no guarantee of improvement.

## Commands

```powershell
python scripts/run_classical_refinement_check.py --prepare-only
python scripts/run_classical_refinement_check.py --dry-run
python scripts/run_classical_refinement_check.py
```

Preparation and dry run request no key and send no API calls. The actual run
requires twelve new successful responses: 24 logical tasks, of which twelve are
cached. Repeat the same command to resume without resending successful responses.
HTTP 429 stops and transient failures use existing bounded retries. Do not mix
responses from different image hashes, prompts, models or settings.

Results are under `outputs/gemini-3.5-classical-refinement-check-v1/evaluation`.
The `paired_comparison` subfolder additionally maps each class decision fixed or
broken by the softer processing, with complete per-class counts. All results
remain development results. Both consumed holdouts and their historical results
are unchanged; any later untouched evaluation must exclude every prior exposure.
