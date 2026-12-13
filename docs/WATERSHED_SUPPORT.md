# Distance-transform watershed support: offline development diagnostic

Same 26 development queries, current baseline, bounded_5 difference and
selective-morphology-v2 response threshold/area/shape limits. No API calls,
test images, model changes or classification claims.

Keep all originally accepted components. For each polarity separately, try
splitting only rejected components oversized in area or bounding-box side.
Use an L2 precise distance transform on the native binary parent mask with
2-pixel zero padding. Seed plateaus are 8-connected local distance maxima
in a fixed 5x5 elliptical neighbourhood with distance at least 1 pixel.
Do not choose seeds from annotations or previously correct LLM decisions.
If fewer than two seeds exist, do not split that parent.

OpenCV watershed operates on image gradients. A flat binary foreground and
strong background boundary are used as its image; distance maxima supply
markers. Using an inverted distance array directly as if OpenCV accepted
scalar terrain heights produced degenerate splitting in an initial synthetic
test and was discarded. The delivered implementation divides two touching
synthetic disks into two nondegenerate children (31 and 28 pixels).

Intersect each watershed basin with its parent, remove watershed boundaries,
and separate any disconnected pieces. Apply the unchanged component limits
to each child in global native coordinates. Union accepted children with
the old accepted components. The same 3x3 dilation/Gaussian support and
bounded_5-minus-current contrast difference then produce the new photograph.
Outside support the photograph remains byte-identical to current. No label
is inferred from a watershed basin or boundary.

Generation uses image pixels/settings only, seals source/settings/exports and
preserves native uint8 dimensions. Review verifies generation first, then
validates raw sources, annotation hashes, rectangle bounds and CSV agreement.
Manual boxes appear only on the original human panel. No query annotation
is used to generate seeds, split components, tune limits or enhance photos.

Observed offline development diagnostics:

| Measure | Unsplit | Split |
| --- | ---: | ---: |
| Pore rectangles with any support | 13/31 | 31/31 |
| Pore rectangles with support over at least half their area | 2/31 | 29/31 |
| Deposit rectangles with any support | 10/11 | 11/11 |
| Mean image support area | 19.7% | 37.4% |

Support also grows in all four annotation-negative images. E.g. dev_004:
12.5% to 20.7%; dev_013: 18.4% to 35.7%. More rectangle coverage alone does
not establish useful localization: wider support naturally touches more
regions. Boxes are not pixel masks and unannotated pixels are not necessarily
physically normal. These are not precision/recall or model accuracy scores.
No new extreme pixels or arithmetic clipping were observed; those facts do
not establish classification improvement either.

Inspect seeds, boundaries, newly retained children, old/new support and the
whole photographs together. Both normal texture and genuine structures can
be fragmented. The existing full bounded_5 photograph is included as context.
Do not substitute an annotated panel or support map for an unlabelled query.
Any later LLM comparison needs a fixed matched repeated protocol.

```powershell
python scripts/prepare_watershed_support.py --generate-only
python scripts/prepare_watershed_support.py --review
python scripts/prepare_watershed_support.py --verify
```

Review: `outputs/watershed-support-v2/review/index.html`.
The generated manifest uses the shared selective-morphology export format;
its settings include the full watershed recipe, distinguishing this protocol.
78 native photographs, 260 maps and 26 component logs are generated. Old
processing and API results remain separate and unchanged.
