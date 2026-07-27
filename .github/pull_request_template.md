## What changed

<!-- Describe the user-visible change and why it is needed. -->

## Evidence boundary

<!-- State the exact model, revision, environment, and claim this change covers.
Explain what remains UNKNOWN or out of scope. Link a sanitized issue/case when applicable. -->

## Validation

<!-- List commands and results. GPU work must name the external evidence reference;
do not upload raw private logs or generated evidence directories. -->

- [ ] `scripts/check_cpu.sh` passed, or the reason it was not applicable is stated.
- [ ] Behavior changes have focused tests.
- [ ] GPU/runtime behavior is unchanged, or explicitly gated remote validation is referenced.

## Review checklist

- [ ] Missing, conflicting, provisional, or untrusted evidence remains `UNKNOWN`.
- [ ] New capability or incompatibility claims include source, authority,
      applicability, coverage, lifecycle, and a test case.
- [ ] No credentials, host addresses, private paths, model weights, restricted
      data, or raw private logs are included.
- [ ] Schemas, examples, user documentation, and `CHANGELOG.md` are updated when applicable.
- [ ] The change does not imply official MetaX certification or support.
