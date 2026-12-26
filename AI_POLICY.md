# AI Assistance Policy

This repository welcomes carefully reviewed engineering contributions, including patches drafted with AI assistance, subject to the following rules:

1. **Human accountability**: The submitting author is responsible for every line of code, license compatibility, numerical correctness, Metal shader safety, and security implications.
2. **Clean-room provenance**: Never copy copyleft code (e.g., GPL/AGPL/LGPL) into this Apache-2.0 repository. Implement interoperability from public specifications and API semantics only.
3. **Disclosure**: Note material AI assistance in the pull request description so reviewers know where to focus verification.
4. **Verification**: All PRs must pass CPU unit and contract tests (`pytest tests/cpu/`), linting and formatting (`ruff check`, `ruff format --check`), static type checking (`mypy src/zipsr_mlx`), strict architecture hygiene (`python3 -B scripts/a2o_checkpatch.py --strict`), and SHA-pinning validation (`python3 -B scripts/check_github_actions_pins.py .github/workflows/*.yml`). Claims about Apple Silicon Metal throughput, 0-bit parity, or unified-memory savings must include reproducible commands (`zipsr-mlx-bench` or `pytest tests/metal/`) and exact chip / macOS / Python / MLX environment details.
