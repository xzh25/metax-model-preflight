# CPU-safe synthetic example

This example creates a tiny synthetic GPTQ-like checkpoint. It contains no
third-party model weights and never probes a GPU. Run the commands from an
installed or editable checkout of this repository.

```bash
python examples/create_synthetic_fixture.py /tmp/mxpf-synthetic-model
metax-model-preflight doctor /tmp/mxpf-synthetic-model \
  --output-dir /tmp/mxpf-synthetic-report
```

Expected final decision: evidence remains incomplete because no reviewed C500
capability or runtime was supplied. The example demonstrates static inspection
and evidence generation; it does not demonstrate deployment compatibility.

The committed `sample-report/` was generated from this fixture and then
sanitized to remove machine paths, hostnames, credentials, and the internal
pipeline object. It contains tensor metadata and digests, but no model payload.
Validate its Schema and manifest, and compare it with the regenerated fixture:

```bash
metax-model-preflight check-report examples/sample-report/report.json \
  --model /tmp/mxpf-synthetic-model
```

`VALID` means the fixture and current CPU software inputs still match the
captured sample. `STALE` on another Python/package environment is also an
expected, useful result; `schema_errors` and `integrity_errors` must remain
empty.

To create a fresh bundle that must self-validate as `VALID` in the current
environment:

```bash
python examples/generate_sample_bundle.py \
  /tmp/mxpf-synthetic-model \
  /tmp/mxpf-synthetic-report-current
```

The generator calls the project pipeline with GPU probing and runtime disabled,
publishes only the sanitized public report, rebuilds `manifest.json`, and runs
the same validity checker used by `check-report`.
