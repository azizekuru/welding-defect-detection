# Frozen enriched holdout protocol v1

The development comparisons have finished. Fourfold pixel replication and the
revised discontinuity definition did not fix the targeted misses in the selected
six-image diagnostic. Their raw results remain available. Final comparison uses
the original fixed prompt and Gemini 3.5 Flash-Lite on two native-size conditions:
original and 1-99 percentile contrast stretching. Bilateral filtering and 4x
enlargement are not included in this protocol.

## Freeze and selection

`configs/final_protocol_v1.json` fixes the model, complete prompt, generation
settings, preprocessing, random seed and sample counts before any final test
request. Protocol and prepared-plan hashes are checked on every resume. A change
requires a different protocol and separately described study; do not retune using
this holdout and still call it an independent test.

The test contains 150 low-resolution images: 120 with at least one annotated
defect and 30 with none. Negative examples are deliberately overrepresented for
binary evaluation. This is an enriched holdout, not a natural-prevalence sample.
Accuracy and precision describe this selected distribution. Report binary balanced
accuracy, class supports and a majority reference alongside ordinary accuracy.
No annotation is not an industrial acceptance certificate.

The selection excludes every development capture group, matching decoded pixel
duplicates and groups containing invalid rectangles. Original _0/_1 crops share
a capture group. Groups connected through identical decoded images are combined;
the test selects one image per remaining component. Group and pixel disjointness
reduces known leakage; near-duplicate scenes not exactly identical remain a dataset
limitation. Selection is deterministic and cannot be silently redrawn.

## Preparation and execution

```powershell
python scripts/prepare_final_test.py
python scripts/run_final_test.py --dry-run
python scripts/run_final_test.py
```

Preparation and the dry run send no API requests. Inputs and private labels go
under `outputs/final-test-v1/`, ignored by Git. Only anonymous PNG bytes and the
fixed prompt are sent in classifier requests. The public prepared plan has no
per-image labels; `private_manifest.csv` is used only for offline scoring.

There are 300 image/condition tasks. At six seconds between starts, allow at least
about thirty minutes; latency and transient retries can extend this. Retries may
consume extra quota. The key is read with a hidden console prompt and never saved.
Repeat the same run command after interruption to skip successful cached tasks.
HTTP 429 stops rather than repeatedly consuming quota. Transient server/network
errors receive at most two retries with waiting, with every attempt preserved.

## Reporting

Predictions go to `outputs/gemini-3.5-final-test-v1/`. After completion, offline
evaluation saves per-class precision/recall/F1, macro/micro F1, class-decision
accuracy, exact label-set accuracy, binary accuracy and balanced accuracy, a
majority reference and per-image errors. Failed responses are never treated as
negative labels or silently omitted. Returned model versions and dates remain in
raw records. If backend versions differ during the experiment, disclose that.

Do not report a preprocessing benefit until the paired holdout results are
available. Mixed or negative results are valid findings. Development and
error-selected diagnostic scores must remain separate from final holdout scores.
