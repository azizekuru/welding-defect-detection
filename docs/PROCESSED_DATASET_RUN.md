# Classify processed LoHi-WELD images

The two subsets use the same Gaussian background correction, CLAHE, Gemini 3.5
Flash-Lite model, instruction, and four labelled reference photos. Only the processed
query photo is sent. Labels for scoring stay local.

Run from the repository root after importing LoHi-WELD. In PowerShell:

```powershell
python scripts/run_high_resolution_processed.py --repo . --work outputs/low-resolution-run-v1 --subset low_resolution_welds --prepare-only
python scripts/run_high_resolution_processed.py --repo . --work outputs/low-resolution-run-v1 --subset low_resolution_welds --dry-run
python scripts/run_high_resolution_processed.py --repo . --work outputs/low-resolution-run-v1 --subset low_resolution_welds --run
```

For high resolution, use `--subset high_resolution_welds` and a separate work
directory. Existing high-resolution commands also work without `--subset`. The
runner reconstructs the original request template from the four local dataset photos
if the cached template is absent, then checks that its hash matches the protocol.

Approve the dry-run count before running: 2,000 low-resolution or 1,022
high-resolution requests. If interrupted, re-run the identical command and work
directory. Successful responses are reused. Reports appear under
`<work>/results/evaluation/`. The four reference photos and photos in their capture
groups are classified but excluded from low-resolution scoring. High resolution has
no unannotated examples, so binary balanced accuracy is undefined for that subset.
Combine predictions or per-class confusion counts before computing combined F1.
