# Matched illumination-correction comparison

Development only. Compare the current Gaussian background subtraction + CLAHE
with homomorphic mean-log-restored correction + exactly the same CLAHE 2.0 /
4x2 grid. The run refuses mismatched CLAHE settings. This tests two complete
illumination-processing chains; it does not establish the isolated benefit of
homomorphic filtering against CLAHE alone.

12 fixed development queries x 2 conditions x 2 repeats = 48 NEW tasks,
including fresh controls. Query IDs: dev_001, dev_004, dev_006, dev_008,
dev_009, dev_012, dev_013, dev_020, dev_026, dev_027, dev_029, dev_030.
Supports: pore 4, deposit 6, discontinuity 10, stain 6; two annotation-negative
queries. References and test images are excluded. This repeatedly examined
subset is not a held-out accuracy estimate.

Keep Gemini 3.5 Flash-Lite, four whole-image reference specimens and their
labels, prompt and generation settings unchanged. Only the final native
unlabelled query PNG changes. No query labels/boxes, annotated reviews,
frequency maps, crops or homomorphic-alone images are sent.

Preparation recomputes and verifies all homomorphic exports, confirms the
control wire payload is identical to its earlier version, and seals all 48
requests with hashes. Historical predictions are NOT used as new controls.
Both repeated requests for a condition/image contain identical API JSON bytes;
repeat labels are local metadata only. Separate logical keys force two calls.
There are two rounds, with fixed-seed shuffled image/condition order in each.

```powershell
python scripts/run_homomorphic_check.py --prepare-only
python scripts/run_homomorphic_check.py --dry-run
python scripts/run_homomorphic_check.py
```

Preparation/dry run do not read keys or call the API. The real run prompts for
the hidden API key and uses the established strict-response/retry/resume engine.
After interruption, run the same command: successful tasks from this exact new
run are reused; earlier protocols' answers are not. Transient errors may add
attempts above the 48 logical tasks. All tasks must succeed before evaluation.

Reports preserve all four condition/repeat score rows, exact label sets,
binary metrics and each class's TP/FP/FN, precision, recall and F1. The paired
report shows fixed/broken decisions per repeat and repeated-request disagreement.
Inspect pore/deposit misses AND false alarms alongside stain/discontinuity.
Do not select only the better repeat or mix class winners after seeing labels.
Two repeats do not create 24 independent images or estimate population variance
reliably. Two negatives make binary balanced accuracy especially unstable.

Outputs: `outputs/homomorphic-check-inputs-v1` and
`outputs/gemini-3.5-homomorphic-check-v1/{evaluation,paired_report}`.
Raw responses, returned model versions and attempt history remain available.
Earlier processing, experiments and frozen test results are preserved.
