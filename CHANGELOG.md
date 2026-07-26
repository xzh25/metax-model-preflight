# Changelog

Notable user-visible changes are recorded here.

## Unreleased

Target: `v0.1.0`. No `v0.1.0` release or tag is claimed by this entry.

### Available in the development branch

- GPTQ/AWQ checkpoint metadata and tensor-layout linting.
- CPU-safe environment fact collection and versioned capability matching.
- Explicitly gated, timeout-bounded C500 runtime validation.
- Versioned JSON reports, integrity manifests, report revalidation, and
  sanitized regression/support-case records.
- Strict evidence-aware `PASS / FAIL / UNKNOWN` semantics and scoped public
  assessment states.

### Release gate

- Confirm the documented CLI and install path from a built distribution.
- Run the CPU handoff checks and record any applicable remote C500 validation.
- Review schemas, examples, privacy boundaries, licenses, and release notes.
- Update this section with the final release date and commit before creating a
  tag.
