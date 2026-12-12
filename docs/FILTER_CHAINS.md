# Mild bilateral / CLAHE / unsharp chains

The 26-query four-reference development run is complete. CLAHE increased macro
F1 (0.572 to 0.608) and discontinuity recall (12/22 to 16/22), but pore false
positives remained 10 and deposit false positives rose from 6 to 9. These
observations motivate this development diagnostic, not a final method choice.

## Controlled conditions

| Condition | Processing | New pilot API responses |
| --- | --- | ---: |
| original | Existing native grayscale pixels | 0: reuse eight responses |
| clahe | Existing CLAHE, clip 2.0, grid 4 columns x 2 rows | 0: reuse eight responses |
| bilateral_clahe | Mild bilateral on original, then identical CLAHE | 8 |
| bilateral_clahe_unsharp | Same bilateral + CLAHE, then mild unsharp | 8 |

Settings are fixed in `configs/filter_chains_v1.json` before model evaluation:
bilateral diameter 3, sigmaColor 10, sigmaSpace 1; unsharp Gaussian kernel 3x3,
sigma 0.8, residual weight 0.5. Image operations use reflected borders. The
unsharp computation uses float32, clipping and rounding only at final uint8
conversion. The purpose of the mild bilateral step is to test smoothing while
retaining boundaries, not to assume every small dark spot is noise. Real pores
may also be weakened. Sharpening may amplify artifacts. Improvement is unproven.

CLAHE versus bilateral+CLAHE tests adding smoothing before local enhancement.
The two chains differ only by adding unsharp, isolating that extra step. This
bilateral branch is distinct from the earlier contrast-stretch + bilateral
experiment. The unsharp amount is deliberately mild and is not selected by
trying multiple values against these query results.

## Pilot images and unchanged context

Queries: dev_001, dev_003, dev_004, dev_006, dev_008, dev_013, dev_026, dev_029.
The eight selected development queries contain all four eligible pore-positive
images, three deposit-positive images, six discontinuity-positive images, two
stain-positive images and two annotation-negative images. Labels overlap. This
diagnostic enrichment is not representative of dataset prevalence.

All four references remain the same original photographs, labels and order:
dev_011, dev_019, dev_022, dev_023. Prompt, model identifier
`gemini-3.5-flash-lite`, generation settings, native dimensions and reference
context remain unchanged. No reference image is scored as a query. Query labels,
annotation boxes, review sheets, source names and previous predictions stay out
of requests. Each new request contains four original references and one query.

The preparation exports 104 native PNGs (26 x 4) and human review sheets without
reading annotations. Only the eight-query pilot is requested initially. The
original and CLAHE bytes are verified against existing exports. New chains are
recomputed when verifying the prepared files, so changed settings or pixels
cannot be silently reused. Existing output directories are never overwritten.
All development/reference capture groups and decoded paired crop duplicates
are checked by the existing validation before a model request.

## Commands and saved results

```powershell
python scripts/prepare_filter_chains.py
python scripts/run_filter_chains.py --dry-run
Start-Process .\outputs\filter-chains-v1\review\index.html
python scripts/run_filter_chains.py
```

There are **32 task records, 16 reused successful responses and 16 new tasks**.
Only successful few-shot baseline responses with matching model, prompt,
reference context and query bytes are reused. The output is separate:
`outputs/gemini-3.5-filter-chains-v1`. Repeating the same command resumes,
preserving previous attempts and skipping successful queries. Transient retries
can add requests; free quota availability is not assumed. HTTP 429 stops the run.
Each request contains five images, as in the preceding few-shot experiment.

Completion writes `evaluation/metrics.json`, `evaluation/image_errors.csv` and
`evaluation/evaluation.md`. Compare all four conditions on these same eight
queries. Do not compare a new eight-query score directly with the old 26-query
score. Check per-class FP/FN, recall, precision/F1, macro F1, exact label matches
and binary balanced accuracy. A pipeline that reduces false pores but erases
true pores is not automatically a better method. All zeros for a class also
give no useful detection, even if many absent labels are correctly predicted.

If promising, expand on development data before choosing a method. Histogram
equalization, median/background correction and auxiliary edge/morphology maps
remain possible separate candidates; they are not removed by this experiment.
The later independent test must exclude all explored groups, related crops and
duplicates, including the earlier evaluated holdout.

## History counter correction

The helper update fixes an archive count inflated by Windows LF/CRLF copies of
equivalent JSON records during resume. Every original history file is preserved.
`recorded_attempts` now counts distinct JSON record contents;
`history_record_files` and `duplicate_history_copies` expose the archive sizes.
Different retry timestamps/content remain distinct. In the completed 26-query
run, 94 history files represent 54 distinct records: 52 successes (including
12 reused pilot responses) and two failures. This counter is not an account-wide
quota meter and the correction does not change classification results.
