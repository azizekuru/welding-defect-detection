# Morphological detail inspection

Offline development preparation only. No API requests, model changes, classification,
test images, reference changes or accuracy claims.

Use the existing 26 development queries; exclude the four reference photographs.
Keep full background correction + CLAHE 2.0 byte-identical as the control.
On this control, compute white top-hat `I - opening(I)` and black-hat
`closing(I) - I` with fixed 5x5 and 9x9 elliptical structuring elements,
one iteration and `BORDER_REFLECT_101` padding. These kernel sizes are hypotheses
for native small structures, not physical dimensions or annotation-derived choices.

For each scale, retain direct addition as a clipping diagnostic and create a bounded candidate. Let `d = 0.5 * (white_hat - black_hat)`. The direct variant is `round_clip(I+d)`. The bounded candidate is `round(I + d*h)` where `h=(255-I)/255` for positive d and `h=I/255` otherwise. This headroom weighting reduces the effect near intensity extremes, preventing new arithmetic clipping for the configured gain; it does not prove better defect classification. Initial direct addition produced mean preclip fractions of 4.94% (5x5) and 13.65% (9x9), so it remains a diagnostic rather than a selected classifier input.
All arithmetic before final clipping uses floating point; no uint8 wraparound.
There is no thresholding, automatic crop, label-dependent kernel, new sharpening,
resizing or per-map normalization. These operations amplify normal textures too.
The previous automatic-crop experiment already used morphological residuals;
this experiment instead inspects their effect on the full photograph.

Outputs: 130 native grayscale photographs (control, two direct diagnostics and two bounded candidates), 104
native residual maps, a processing manifest with source/settings/output hashes,
and pixel-change/saturation statistics. These statistics are not quality scores.

Generation reads anonymous development PNGs and recipes only. Review first
recomputes and verifies every export, then reads manual annotations and puts
boxes only on the original human-only panel. It validates source pixels,
rectangle bounds and label agreement; no metadata coordinate repair is applied.
Reference/test pictures are never added. The gallery has original, manual-box,
control and both residual/direct/bounded groups. Maps share the 0â€“255 display
scale. Browser enlargement is for inspection; exported pixels stay native.

Inspect missed pores/deposits, false positives, annotation-negative examples and
ordinary reflections. Check loss of shape, halos, amplified normal ridges and
new black/white saturation. A bright or dark residual alone is not a defect
classification. Avoid selecting a scale solely from a favorable appearance or
using annotated review images as model inputs.

```powershell
python scripts/prepare_morphological_detail.py --generate-only
python scripts/prepare_morphological_detail.py --review
python scripts/prepare_morphological_detail.py --verify
```

Review: `outputs/morphological-detail-v2/review/index.html`.
LLM evaluation requires a later matched protocol; this installer does not create
or run API requests. Keep the classifier, references, instructions and generation
settings fixed in that evaluation; account for the observed response variation.
