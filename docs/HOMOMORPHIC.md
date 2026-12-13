# Log-frequency illumination diagnostic

Offline development only: 26 existing query images; four references and test
images excluded. No API requests, model changes or accuracy claim.

The course book Gonzalez & Woods, Digital Image Processing 3rd edition,
lists Homomorphic Filtering in section 4.9.6. The implementation here is an
explicit conservative adaptation with padded mean-log restoration, not a
claim to reproduce a particular textbook example or its parameter values.

Let z=log(1+I) on a reflect-padded native grayscale photograph. Subtract its
padded mean mu, take a 2D FFT, multiply by the real radial transfer function

`H(fx,fy) = gamma_low + (gamma_high-gamma_low) *
           (1 - exp(-c*(fx^2+fy^2)/D0^2))`.

Use gamma_low=0.75, gamma_high=1.0, D0=0.025 cycles/pixel, c=1 and 32 pixels
of reflection padding. These fixed hypotheses were not fitted to annotations.
Frequency coordinates are unshifted numpy.fft.fftfreq coordinates, matching
the unshifted FFT. After inverse FFT, add mu, compute exp(z)-1, remove padding,
then clip and round to uint8. All frequency/log arithmetic uses float64.
The padding reduces periodic-boundary influence without guaranteeing zero
boundary artifacts. Restoring the padded log mean is not equivalent to
preserving the cropped photograph's arithmetic brightness mean.

At high frequencies H tends to 1.0: no extra high-frequency gain is introduced.
Relative texture/noise contrast can still increase when low frequencies are
attenuated. Log-domain shading correction differs from the previous linear
Gaussian background subtraction. The illumination/reflectance interpretation
is a model assumption, not a verified physical separation of these weld images.

Export four native full-frame conditions: original, exact existing current
baseline (full background subtraction + CLAHE 2.0), homomorphic, and
homomorphic + the same CLAHE 2.0 / 4x2 grid. No resize, crop, masks, automatic
detail generation, histogram normalization or parameter search is used.
For a future matched comparison, current versus homomorphic_clahe keeps CLAHE
fixed while changing the illumination correction. Homomorphic alone is also
included to inspect what the CLAHE stage adds.

Output: 104 photograph PNGs, 52 diagnostic maps (log-low-frequency background
in linear units and a signed log-correction display), per-image processing
statistics, settings/source/output hashes and a human-only gallery. The
log-correction display is `round_clip(128+64*(z_out-z))`; diagnostic display
clipping does not affect the photograph. Maps are never classifier inputs.

Generation reads anonymous source pixels/settings only. Review verifies all
exports first, then source hashes, native pixels, manual rectangle bounds and
CSV/annotation agreement. Boxes appear only on a separate original panel.
All four photograph conditions preserve all native pixels and dimensions.

Observed mean diagnostics on this development group: absolute change from
original about 4.19 gray levels for homomorphic alone; new extreme fraction
zero for that output, about 0.061% for homomorphic + CLAHE. Preclip fraction
about 0.00135% for homomorphic alone, involving pixels already at an extreme.
Neither fewer changed pixels nor lower saturation establishes better quality
or defect classification. Inspect stain distinction, pores, bright deposits,
normal texture and reflections alongside the original. No label accuracy is
computed in this stage.

Validation includes constant dark/gray/white fields and exact recovery under
identity frequency response gamma_low=gamma_high=1.0. The discarded imaginary
inverse-FFT component is measured and is at floating-point roundoff scale.

```powershell
python scripts/prepare_homomorphic.py --generate-only
python scripts/prepare_homomorphic.py --review
python scripts/prepare_homomorphic.py --verify
```

Review: `outputs/homomorphic-v1/review/index.html`.
No LLM experiment is installed or started by this preparation.
