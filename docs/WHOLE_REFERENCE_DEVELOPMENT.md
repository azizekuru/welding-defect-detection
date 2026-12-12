# Complete the unchanged whole-reference control on 26 development queries

The reference-atlas pilot's whole-reference condition is extended without changing
its prompt, reference images, whole-reference labels, generation settings, requested
model or query processing. The atlas condition is not extended.

- 26 queries exclude the four fixed references.
- Twelve successful `whole_references` responses are reused byte-for-byte from
  `outputs/gemini-3.5-reference-atlas-v1`.
- Only fourteen additional requests are needed.
- Each request has the same four unmarked original reference images and one native
  background-corrected + CLAHE whole query image. No atlas or query regions are sent.

The atlas-specific optional-view guidance remains unchanged even though this
condition supplies no atlas. Removing that text would create a new protocol and
invalidate reuse of the twelve controls.

## Validation and repeat runs

Preparation reconstructs/verifies the original atlas-input manifest and complete
24-response pilot. All initial twelve serialized HTTP request bodies must match
their original bytes. The original control body is then copied, replacing only
the final query's image data for additional samples. No query ground truth,
filename, rectangle, diagnostic map or crop is added to the body.

The original baseline validates all native exports, source groups and reference
identities. Exact request, context, private-manifest, reference, seed-record and
preparation hashes are recorded. Changed resume identities and conflicts with
immutable seed responses are rejected. Rerunning resumes successes without
resending them. No key is read in preparation/dry run. Installation calls no APIs,
commits nothing and pushes nothing.

## Reports and interpretation

After completion, reports are written below
`outputs/gemini-3.5-whole-reference-development-v1`:

| Folder | Contents |
| --- | --- |
| evaluation | Overall and per-class metrics on 26 queries |
| subset_evaluation | Initial 12, additional 14, all 26 separately |
| protocol_comparison | Previous four-method protocol and current whole-reference protocol on the same 26 queries |

These are development results, not independent test accuracy. The first twelve
were examined and influenced method selection. The additional fourteen were also
examined under prior protocols; they are not untouched test data. They have zero
pore-positive and zero deposit-positive images: target-class false positives can
be assessed, but target-class recall cannot. Subset Macro-F1 averages all four
classes with zero-division F1 set to zero; inspect supports before interpreting it.

The protocol comparison uses the same images, reference images and generation
settings but different guidance and request dates. It supports a descriptive
comparison, not a claim that prompt wording caused any improvement. Temperature
zero does not establish identical outputs across service requests. After this
completion, select/freeze the final method and evaluate once on a fresh grouped
test excluding every explored group and the previously consumed holdout.

```powershell
python scripts/run_whole_reference_development.py --prepare-only
python scripts/run_whole_reference_development.py --dry-run
python scripts/run_whole_reference_development.py
```

Enter the key only in the hidden terminal prompt. HTTP 429 stops the run;
transient failures use the existing bounded retries. Repeat the same command to
resume; successful seed and new responses are not resent.
