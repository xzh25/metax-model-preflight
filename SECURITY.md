# Security Policy

## Supported versions

| Version | Security review status |
| --- | --- |
| Latest `0.1.x` release | Supported |
| Latest commit on `main` | Supported development branch |
| Earlier development snapshots and versions below `0.1` | Not supported |

Security support covers vulnerabilities in this repository. It does not provide
a production-support SLA or a MetaX, vLLM-MetaX, model, or checkpoint
compatibility guarantee.

## Reporting a vulnerability

Do not include credentials, access tokens, private model paths, host addresses,
restricted model files, or raw private logs in a public issue.

Use GitHub's private vulnerability-reporting entry when it is available. If it
is unavailable, open a public issue containing only a request for a private
contact channel and a non-sensitive impact summary.

Reports should include the affected Git revision, the smallest safe
reproduction, and whether the issue can expose secrets or trigger unintended
GPU/network activity.

## Operational boundary

The default command is CPU-safe. Hardware probing, network downloads, remote
writes, and C500 runtime execution require explicit opt-in. A security report
should identify which gate was bypassed or behaved unexpectedly.
