# Repository guidance

This repository implements Route B: a small, auditable checkpoint linter and
support-evidence tool for vLLM-MetaX users. It is not a deployment certificate
or an inference framework.

- Keep `lint MODEL --tensor-parallel-size N --target-vllm-version X` as the
  primary user path. `doctor` is the advanced environment/runtime evidence path.
- The stable static surface contains only `MXPF-WEIGHT-001/002/003`. Capability,
  environment, kernel, and resource rules remain preview until their evidence
  contracts are promoted explicitly.
- Keep reviewed target-version logic in the packaged Route B ruleset. Missing,
  unsupported, or inapplicable contracts return `UNKNOWN` for TP1 and TP>1;
  they do not become guessed support or rejection.
- Treat vLLM-MetaX as an adapter plugin that reuses the same-version upstream
  `from_config`, `get_config_filenames`, and `create_weights` implementations,
  not as a complete quantization fork. Versions 0.17.0-0.20.0 are a static
  source-contract scope; cited C500 runtime evidence currently covers 0.17.0.
- Do not turn checker boundaries into upstream enums or loader requirements.
  AWQ `version` is not part of the stable contract; GPTQ `desc_act` and AWQ
  `zero_point` require boolean types, not fixed false/true values. Non-empty
  GPTQ `dynamic`, `modules_in_block_to_quantize`, or `lm_head`, and non-empty
  AWQ `modules_to_not_convert`, remain `UNKNOWN` until modeled.
- Keep CPU paths importable without `torch`, `vllm`, MACA, mcoplib, or a GPU.
  Never run `mx-smi` unless `--probe-hardware` is explicit.
- Never load a model or run inference unless both `--run-runtime` and
  `METAX_PREFLIGHT_ENABLE_GPU=1` are present. Keep GPU imports in
  `runtime/worker.py` and execute the worker in a subprocess.
- A successful `LLM()` plus `generate()` proves only that those combined API
  stages completed. Do not claim independent engine-internal initialization,
  weight-load, prefill, or decode timings without separate instrumentation.
- Preserve strict evidence semantics: deterministic incompatibility becomes
  `FAIL/BLOCKED`; missing or untrusted evidence remains `UNKNOWN`; static lint
  never becomes `OBSERVED_RUNTIME_PASS` or a deployment certification.
- JSON is the fact source for rendered output. Support exports must omit
  `extensions.internal`, host/user identity, absolute paths, and raw runtime
  logs by default.
- Never commit generated evidence, model weights, credentials, tokens, or raw
  private logs. Before source handoff, run `scripts/check_cpu.sh`; GPU tests
  require an explicit remote maintenance window.
