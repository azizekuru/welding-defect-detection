# Current photograph versus watershed-supported enhancement

Development comparison only. Use the same 12 repeatedly examined queries as
the preceding morphological check: dev_001, dev_004, dev_006, dev_008, dev_009,
dev_012, dev_013, dev_020, dev_026, dev_027, dev_029, dev_030. References and
test images are excluded. Support: pore 4, deposit 6, discontinuity 10, stain 6;
two annotation-negative queries. This subset is not an independent test.

Conditions: current full correction + CLAHE 2.0 versus the native photograph
from watershed-support-v2/variants/selective_5. Watershed itself operates on
morphological responses; the classifier receives only the resulting photograph.
No support maps, seeds, boundaries, crops, annotation panels or query labels are
sent. Model, four reference photographs/labels, prompt and generation settings
remain identical to the established whole-reference protocol.

12 queries x 2 conditions x 2 repeats = 48 NEW tasks. Earlier responses are not
reused as controls. The control wire bytes must reproduce the earlier control
payload. Both repeats of a condition/image have identical wire JSON bytes;
repeat metadata is local only. Distinct logical task keys force both calls.
Use two rounds, with fixed-seed shuffled query and condition order in each.

Preparation recomputes and validates all watershed exports before sealing
request bodies and hashes. It reads no API key and sends no request. Dry run
likewise sends nothing. The real run uses hidden key entry, the existing retry
engine and strict response validation. Resume reuses successes from this exact
new protocol only; run the same command again after an interruption.

```powershell
python scripts/run_watershed_check.py --prepare-only
python scripts/run_watershed_check.py --dry-run
python scripts/run_watershed_check.py
```

Output folders: outputs/watershed-check-inputs-v1 and
outputs/gemini-3.5-watershed-check-v1. The latter contains evaluation/ and
paired_report/, raw responses and attempt history. No files from earlier
experiments are overwritten. All 48 successful logical tasks are required
before evaluation; transient errors may cause more than 48 recorded attempts.

Report all four condition/repeat rows and every class's TP/FP/FN, precision,
recall and F1. Inspect pore/deposit misses AND false alarms; inspect damage to
discontinuity/stain. The paired report records fixed/broken image decisions
and disagreement between exact repeated requests. Binary and exact-set scores
are retained. Two repeats do not create 24 independent images or reliably
estimate population variance. Never select only the better repeat or combine
class winners after looking at ground truth. Returned model versions are kept.

The earlier 31/31 pore rectangle support was an offline coverage diagnostic,
not classification success. Watershed also increased support on ordinary
texture. This experiment tests the complete current-to-watershed processing
change; it does not isolate watershed from all other morphology operations.
Do not claim improvement from increased coverage or a single favorable score.
