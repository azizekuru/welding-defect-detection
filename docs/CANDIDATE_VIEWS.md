# Automatic candidate views: bounded development pilot

This experiment tests an attention aid, not a trained detector or added image detail.
Twelve previously examined development queries are classified in two conditions:

| Condition | Query input |
| --- | --- |
| photo_only | Full native background-corrected + CLAHE photograph |
| photo_candidates | Identical full photograph plus one automatic crop gallery |

The four original unmarked reference photographs and their whole-image labels,
model, generation settings and common instructions are identical. There are 24
fresh requests: previous answers cannot serve as controls for this changed prompt.
Rerunning resumes successful responses without resending them.

The query gallery contains a 4x nearest-neighbor overview with neutral numbered
automatic rectangles and up to six close-ups enlarged by an integer factor no
larger than eight. The close-ups contain unchanged processed pixels, with no
sharpening or generated details. Only location numbers appear, with no class,
polarity, feature score, source filename or query ground-truth label.

Locations come exclusively from the sealed V1 proposal algorithm: bilateral
filtering, grayscale top-hat and black-hat at two scales, Otsu thresholding of
responses, connected components, geometric filtering, contextual padding and
overlap suppression. This algorithm is recomputed and compared with all stored
maps/crops before gallery preparation, without opening query annotations or model
responses. Reference/source identity checks are then performed separately.

V1 was retained because its padded crops covered at least half of 22/31 annotated
pore boxes and 7/11 deposit boxes, versus 8/31 and 7/11 for V2. These are development
coverage measures, not classification accuracy. Twenty-five pore boxes belong to
one photograph. V1 also proposes six regions on each of the four annotation-negative
development images. The gallery can therefore include normal texture, reflections
and weld ends. Missing candidates do not mean missing defects; the full photograph
remains essential. V2 remains available for reporting the unsuccessful modification.

This pilot reuses the error-focused twelve-image subset (four pore-positive, six
deposit-positive and two annotation-negative images), not a representative sample
or an independent test. Do not expand solely because one metric improves slightly.
Assess per-class precision/recall/F1, exact label sets and binary balanced accuracy
with the paired controls. An effect here concerns the entire gallery package,
including overview, layout and enlargement; it does not isolate crop selection alone.

No human query boxes, annotated review sheets or private query labels enter the
request. Stored request JSON contains reference labels only. The private manifest
is used after prediction for local scoring. Good/bad means absence/presence of any
of the four dataset annotations, not certification of weld quality.

## Run

```powershell
python scripts/run_candidate_views.py --prepare-only
python scripts/run_candidate_views.py --dry-run
python scripts/run_candidate_views.py
```

Preparation and dry run read no API key and send no requests. The actual run asks
for the key in the terminal; never save the key in the repository. HTTP 429 stops
the run; transient errors receive the existing bounded retries. Repeat the same
command to resume. Review `outputs/candidate-view-inputs-v1/review/index.html`.
Predictions and local metrics go to `outputs/gemini-3.5-candidate-views-v1`.

Input and request hashes, source proposal manifest hash, exact crop coordinates,
gallery hashes, reference hashes and generation settings are recorded. Resume
rejects changed protocol/input identities. Installation makes no API requests and
does not commit or push.
