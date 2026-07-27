# Changelog

Notable user-visible changes are recorded here.

## Unreleased

### Documentation

- Recorded the post-release C500 validation of the exact `v0.1.0` tag: two TP1
  `OBSERVED_RUNTIME_PASS` doctor reports, the six-run GPTQ/AWQ TP1/TP2 A/B
  matrix, evidence digests, and explicit scope boundaries. No package behavior
  changed.

## [0.1.0] - 2026-07-26

### Added

- A CPU-safe `lint` command for GPTQ/AWQ checkpoint metadata, safetensors
  headers, Qwen2 projection coverage, packed shapes, and target tensor-parallel
  contracts.
- Three stable static rule IDs: `MXPF-WEIGHT-001`, `MXPF-WEIGHT-002`, and
  `MXPF-WEIGHT-003`.
- Text and JSON output with strict `PASS / FAIL / UNKNOWN` semantics and a
  versioned lint-report Schema.
- A packaged, source-pinned Route B ruleset for exact vLLM `0.17.0` through
  `0.20.0` static contracts. C500 runtime evidence for this release remains
  limited to the recorded vLLM `0.17.0` environment.
- Explicitly gated, timeout-bounded `doctor` runtime evidence and
  `export-support` sanitization for existing reports.
- Versioned JSON reports, integrity manifests, report revalidation, regression
  cases, contribution templates, maintenance policy, and security guidance.

### Validated release-candidate facts

- The remote CPU gate completed with `241 passed`; GPU-marked tests were
  excluded from that CPU run.
- A wheel was built, installed into a clean remote virtual environment, passed
  `pip check`, exposed both console and module CLI entry points, and resolved
  and validated all four shipped JSON Schemas outside the source checkout.
- On the recorded C500 environment and exact Qwen2.5 0.5B snapshots, GPTQ TP1
  and AWQ TP1 each produced static `PASS` and completed their corresponding
  bounded direct runtime.
- For those same recorded GPTQ and AWQ snapshots at TP2, static lint produced
  deterministic `FAIL`, and the corresponding bounded direct runtime also
  failed. These are two exact model/environment/parameter observations, not a
  general GPTQ/AWQ support matrix or failure-rate estimate.

### Known boundaries

- Static `PASS` covers only the documented checkpoint contracts. It is not a
  C500 deployment certificate or production-performance result.
- Non-quantized checkpoint weight completeness, other model architectures,
  other quantization families, and unreviewed vLLM versions remain outside the
  stable rule surface.
- Missing, conflicting, stale, or out-of-scope evidence remains `UNKNOWN`.
- The Git tag and GitHub Release must point to the final verified commit; they
  are release operations rather than evidence created by the test runs above.
