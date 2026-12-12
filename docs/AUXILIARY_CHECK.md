# Paired photograph and auxiliary-view experiment

## Question and controls

Does adding automatically computed shape information help the vision LLM
distinguish the four defect classes, compared with the same photograph alone?

The primary query photograph is the existing background-correction + CLAHE
image. The twelve queries remain dev_001, dev_004, dev_006, dev_008, dev_009,
dev_012, dev_013, dev_020, dev_026, dev_027, dev_029, dev_030. The group covers
all four eligible pore-positive and six deposit-positive development images,
two annotation-negative queries, and selected prior errors. It is deliberately
enriched and selected after development error analysis, not a test sample.

| Condition | Query views | Images per API request, including four references |
| --- | --- | ---: |
| photo_only | Same processed photograph | 5 |
| photo_canny | Same photograph + Canny map | 6 |
| photo_regions | Same photograph + inverse Otsu mask + morphological boundary | 7 |

The four original reference photographs, labels and order, requested model
gemini-3.5-flash-lite and generation settings are unchanged. Every condition
uses **the same new common multi-view instruction**. It explains that optional
maps depict the same query, not separate specimens; they are supplementary
information, not ground-truth defect labels. The photograph supplies tone and
texture. Normal ripples, shadows, reflections and weld outlines also produce
edges/white regions. A map response alone is not evidence of a defect.

**All 36 answers must be newly requested, including the twelve photo-only
controls.** The earlier photo-only responses used another instruction and are
not valid controls for isolating the added map package. Compare the three new
conditions within this experiment. Do not attribute a score change against an
old-prompt run solely to the maps. Optional view captions/image counts differ
as part of the auxiliary-view package; this is not an equal-token experiment.

## Classical processing

All maps derive from the exact same processed photograph, without query
annotations, labels, hand-selected defect crops or model predictions:

- Gaussian smoothing: 3x3, sigma 0.6, reflected borders, before Canny only.
- Canny: low/high thresholds 40/100, aperture 3, L2 gradient.
- Otsu: automatic global inverse threshold on the processed photograph;
  pixels at/below the threshold are white. These are dark-region masks, not
  defect segmentation truth.
- Morphological inner boundary: `mask - erode(mask)`, 3x3 cross, zero binary
  border. This extracts outlines of thresholded regions.

The notes cover Canny on PDF pages 27-28, Otsu on 29-30 and binary erosion /
inner-boundary extraction on 22-23. Sobel/Laplacian-only views and other
enhancement candidates remain separate possibilities; they are not claimed
as separately evaluated by this experiment.

Native grayscale dimensions are preserved. No artificial detail, reference
boxes, class text, coloured overlays or review-sheet titles are embedded in API
images. Human review uses integer nearest-neighbour enlargement only. Each
condition keeps the primary photograph; binary/edge maps do not replace it.

## Preparation, integrity and execution

```powershell
python scripts/run_auxiliary_check.py --prepare-only
python scripts/run_auxiliary_check.py --dry-run
Start-Process .\outputs\auxiliary-inputs-v1\review\index.html
python scripts/run_auxiliary_check.py
```

Preparation validates the completed 104-response development baseline, original
and processed pixels, four references and development capture/paired-duplicate
separation. Existing predictions are validated for source provenance only; they
are never used to construct maps or transmitted to the model. The map function
uses only the photograph and fixed settings. It makes no API calls.

Prepared inputs contain twelve native photographs, 36 native map PNGs, twelve
human-review sheets and **36 sealed API request JSON files**. The JSON files
contain image bytes, public instructions, reference labels and generation
settings, but **no API key or query labels**. The key remains a hidden console
prompt/environment value used by the existing request engine at run time.

For this multi-view experiment, each task's `sha256` identifies the complete
serialized API request JSON rather than one PNG. Metadata also records the
primary photograph and auxiliary-map PNG hashes explicitly. The engine verifies
the sealed request before transmission. Parsing and reserializing preserves
the same JSON bytes. Changing any image, instruction, reference, map setting or
saved context refuses incompatible resume. A primary-photo hash is identical
across its three conditions; only the optional map package differs.

Inputs: `outputs/auxiliary-inputs-v1`. Predictions:
`outputs/gemini-3.5-auxiliary-check-v1`. Existing experiments are preserved.
Repeating preparation verifies identical exports; it does not overwrite them.
Dry run makes no output writes, reads no key and sends no requests. Actual
execution starts with 36 new tasks and records limited transient retries. Retry
attempts can add requests, HTTP 429 stops, and repeating the command resumes
without resending successes. More images per request increase token usage;
free quota availability is not assumed and no billing/model switch occurs.

## Reading results

Completion writes `evaluation/metrics.json`, `image_errors.csv`, `evaluation.md`.
Compare matched twelve-query per-class precision/recall/F1, FP/FN, macro F1,
complete label matches and binary/balanced accuracy. In particular, verify that
reduced pore/deposit false alarms do not come from suppressing their real
positives. Inspect any lost discontinuity/stain detections and false alarms on
the two negative queries. More maps may confuse the model instead of helping;
their benefit is an experimental question.

One response per condition does not quantify provider variability; temperature
zero is not a repeatability guarantee. Reference/query selection is development
work. No population accuracy, statistical superiority, industrial acceptance or
final test result is established. Any later independent holdout must exclude
all explored/reference groups, their paired crops and duplicates and the
earlier evaluated holdout.
