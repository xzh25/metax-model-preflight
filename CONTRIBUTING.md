# Contributing

MetaX Model Preflight is experimental and unofficial. Contributions must keep
conclusions limited to the exact evidence recorded in a report.

## Development workflow

1. Create a branch from `main`.
2. Install CPU development dependencies with `scripts/bootstrap_cpu.sh`.
3. Add focused tests for every behavior change.
4. Run `scripts/check_cpu.sh`.
5. Submit a pull request describing the evidence boundary and compatibility
   impact.

The default workflow must remain importable without torch, vLLM, MACA,
mcoplib, or a GPU.

## Evidence rules

- A deterministic incompatibility may be `FAIL`.
- Missing, provisional, stale, conflicting, or untrusted evidence stays
  `UNKNOWN`.
- A successful eager smoke applies only to the recorded model, software,
  hardware, and parameters; it is not production certification.
- Capability claims require a source, authority, applicability, lifecycle, and
  test case.

## GPU changes

GPU tests require an explicit maintenance window,
`METAX_PREFLIGHT_ENABLE_GPU=1`, and the repository GPU wrapper. Do not add GPU
initialization to CPU collection or import paths.

Do not commit model weights, generated evidence, private logs, credentials,
host addresses, or large runtime artifacts. Use sanitized fixtures and record
external evidence by revision, report ID, and digest.
