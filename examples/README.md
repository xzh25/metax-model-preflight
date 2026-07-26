# Route B examples

The synthetic fixture contains no third-party model weights and never probes a
GPU. Its generator is a repository example, not an installed package resource;
run it only from a source checkout:

```bash
python examples/create_synthetic_fixture.py /tmp/mxpf-synthetic-model
```

The primary workflow is static lint:

```bash
metax-model-preflight lint /tmp/mxpf-synthetic-model \
  --tensor-parallel-size 2 \
  --target-vllm-version 0.20.0 \
  --format text
```

Use `--format json` for automation. This deliberately small fixture does not
contain every tensor and config field needed to prove a real Qwen2 checkpoint,
so one or more stable rules may be `UNKNOWN`. That is the expected conservative
result. A synthetic result is not evidence that a model runs on C500.

## Advanced evidence example

`doctor` creates an auditable evidence directory. Without explicit GPU flags it
does not call `mx-smi` or vLLM:

```bash
metax-model-preflight doctor /tmp/mxpf-synthetic-model \
  --output-dir /tmp/mxpf-synthetic-evidence
```

The committed `sample-report/` is a sanitized example derived from this
fixture. It contains tensor metadata and digests, but no model payload. Validate
its Schema, manifest, and current fixture identity with:

```bash
metax-model-preflight check-report examples/sample-report/report.json \
  --model /tmp/mxpf-synthetic-model
```

`VALID` means the recorded comparison inputs still match; it does not mean
deployment compatibility. `STALE` on a different software environment can be
expected. Schema or integrity errors must not be ignored.

To generate a new evidence sample from a source checkout:

```bash
python examples/generate_sample_bundle.py \
  /tmp/mxpf-synthetic-model \
  /tmp/mxpf-synthetic-report-current
```

## Shareable support example

Create a derived support bundle from an existing report or evidence directory:

```bash
metax-model-preflight export-support \
  /tmp/mxpf-synthetic-evidence \
  --output-dir /tmp/mxpf-synthetic-support
```

The destination must not already exist. The export keeps findings and digests
while omitting internal fields, host/user identity, absolute paths, and raw
runtime logs by default. Review the result before attaching it to a public
issue; the original evidence remains the audit record.
