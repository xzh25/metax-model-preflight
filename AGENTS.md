# Repository guidance

This repository builds the thin MetaX C500 deployment-preflight layer described
in `MetaX_Model_Preflight_项目说明书.md`.

- Keep CPU paths importable without `torch`, `vllm`, MACA, mcoplib, or a GPU.
- Never run `mx-smi` unless `--probe-hardware` is explicit. Never run model
  loading/inference unless both `--run-runtime` and
  `METAX_PREFLIGHT_ENABLE_GPU=1` are present.
- Preserve layered verdict semantics: deterministic incompatibility becomes
  `BLOCKED`; missing/untrusted evidence remains `UNKNOWN`; CPU-only checks never
  become `OBSERVED_RUNTIME_PASS`.
- Put target support values in versioned capability manifests, not Python
  conditionals. Provisional capability data cannot cause a hard rejection.
- Keep GPU imports inside `src/metax_model_preflight/runtime/worker.py`; the
  parent CLI must execute that worker in a subprocess.
- JSON evidence is the source of truth; derive text output from it. Never commit
  generated evidence, model weights, credentials, tokens, or raw private logs.
- Before handoff, run `scripts/check_cpu.sh`. GPU tests require an explicit
  maintenance window and are never part of the default check.
