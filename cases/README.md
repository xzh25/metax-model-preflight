# Regression cases

This directory contains small, sanitized manifests distilled from confirmed
MetaX/vLLM-MetaX investigations and exact runtime observations:

- `historical/` records known failure signatures;
- `observed/` records pinned known-good runs backed by retained evidence
  digests.

It does not contain model weights, full terminal logs, host addresses,
credentials, private messages, or remote paths.

Every `CASE-*.json` file:

- conforms to `schemas/regression-case.schema.json`;
- records sanitized provenance and immutable evidence identifiers;
- captures only the minimum model/environment facts needed to understand the
  result;
- stores a short runtime-classifier excerpt under the schema's `extensions`
  field when failure-classifier coverage is relevant;
- distinguishes the verified deployment outcome from the classifier's current
  confidence.

## Observed known-good cases

These are observation-scoped, not official compatibility promises. `PASS`
applies only to the pinned model revision, structure fingerprint, captured
software/hardware environment, and runtime parameters in the case.

| Case | Exact observation | Report |
| --- | --- | --- |
| `CASE-C500-QWEN25-GPTQ-TP1-20260725` | Qwen2.5 0.5B GPTQ Int4, group 128, C500 64 GiB, TP1 | `20260725T140140Z-5aa15842db` |
| `CASE-C500-QWEN25-AWQ-TP1-20260725` | Qwen2.5 0.5B AWQ, 4 bit, group 128, C500 64 GiB, TP1 | `20260725T140246Z-e2157b4570` |

The complete evidence bundles remain outside version control. Each observed
case records the evidence-manifest, report, and runtime-result SHA-256 values,
so a retained bundle can be verified without committing raw logs.

## Historical failure cases

| Case | Confirmed symptom | Classifier expectation |
| --- | --- | --- |
| `CASE-KERNEL-SCALED-FP4-001` | `_C::scaled_fp4_quant.out` was absent | `KERNEL_MISSING / FAIL` |
| `CASE-GPTQ-TP-SHAPE-001` | GPTQ weight shape rejected two-way tensor parallelism | `CONFIGURATION / FAIL` |
| `CASE-TORCH-ACCELERATOR-001` | `torch.accelerator.empty_cache` was absent | `UNCLASSIFIED_RUNTIME / UNKNOWN` |
| `CASE-FP8-UNSUPPORTED-MACA-001` | FP8 was explicitly rejected by the MetaX platform | `CONFIGURATION / FAIL` |
| `CASE-ASCEND-W8A8-LAYOUT-OOM-001` | non-vLLM W8A8 metadata was treated as unquantized and OOMed | `OUT_OF_MEMORY / FAIL` |
| `CASE-TOKENIZER-BACKEND-001` | configured tokenizer class was unavailable | `CONFIGURATION / FAIL` |
| `CASE-MOE-DISABLE-INPLACE-001` | vLLM config API drift caused an `AttributeError` | `UNCLASSIFIED_RUNTIME / UNKNOWN` |
| `CASE-MACA-VERSION-BASELINE-001` | public MACA runtime could not close the maintained-version validation gap | no runtime classification |

An `UNCLASSIFIED_RUNTIME / UNKNOWN` expectation is deliberate. The historical
run failed, but the generic classifier does not yet have a sufficiently narrow
category for that text. A future classifier improvement should update both the
implementation and the corresponding case expectation in one reviewed change.

## Adding a case

1. Start from an observed or verified source.
2. Remove prompts, generated text, hostnames, IPs, usernames, tokens, and
   absolute remote paths.
3. Keep the error excerpt short and preserve its semantically important words.
4. Use `FAIL` only for deterministic, reviewable evidence. Transient or
   unclassified environment failures remain `UNKNOWN`.
5. For `known_good`, pin the model revision and structure fingerprint, record
   runtime `PASS`, and include evidence-manifest/report digests.
6. Add a stable provenance reference and sanitization notes.
7. Run:

   ```bash
   python -m pytest tests/test_historical_cases.py
   ```

If `jsonschema` is installed, the test performs full Draft 2020-12 validation.
Without it, the dependency-free contract checks and classifier regressions
still run.

To replay the historical detector and verify the retained known-good evidence:

```bash
metax-model-preflight evaluate-cases --cases-dir cases --artifacts-dir artifacts
```

Without `--artifacts-dir`, known-good observations are intentionally
unverified and the combined threshold fails. A digest recorded in a case is an
index, not a substitute for the referenced report, runtime result, and complete
bundle.
