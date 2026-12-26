# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes (Active) |
| `0.2.x` | Upcoming / Preview |

## Reporting a Vulnerability

Do **not** open a public issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via GitHub Security Advisories at `https://github.com/a2o-labs/zipsr-mlx/security/advisories/new`. Include:

- Affected package version and commit hash;
- Apple Silicon chip, macOS, MLX, and Python versions;
- Minimal reproducible proof-of-concept (PoC) and impact assessment (for example, Metal shader out-of-bounds buffer indexing, non-uniform threadgroup barrier UB/GPU hang, silent NaN/Inf/FTZ state corruption, supply-chain/workflow privilege escalation, or unsafe staging extension builds).

### Duplicate & AI-Assisted Report Triage

- Security advisories are credited to the first valid reporter only.
- Automated or AI-assisted reports without a reproducible PoC demonstrating concrete impact against a supported version will be closed without CVE assignment.

## Metal Shader & Numerical State Integrity

- All Metal 3.1 kernels enforce uniform threadgroup barrier guards (`blk_id * 128u >= numel`), `mem_device` writeback fences, and strict dimension/dtype validation (`numel > 0`, `numel % 128 == 0`, `uint16` BF16 bit views) before kernel dispatch.
- Unverified C++ `Primitive` staging code under `src/zipsr_mlx/staging/` is quarantined and excluded from shipped wheels (`pyproject.toml` `[tool.setuptools.packages.find]`).
- GitHub Actions workflows enforce least-privilege job-level `permissions`, strict 40-char commit SHA pinning, `zizmor --pedantic`, CodeQL, Bandit, and copyleft license auditing.
