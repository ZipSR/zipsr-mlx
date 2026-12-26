# Contributing to ZipSR-MLX

Thank you for your interest in contributing.

## Development Setup

On Linux, macOS, or CI (zero `torch` and zero `mlx` required for CPU oracle and contract tests):

```bash
python -m pip install -e ".[dev]"
```

Run pure-CPU verification:

```bash
pytest tests/cpu/ -v
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/zipsr_mlx
python3 -B scripts/a2o_checkpatch.py --strict
python3 -B scripts/check_github_actions_pins.py .github/workflows/*.yml
```

Run live Apple Silicon Metal 3.1 parity and memory tests (on Apple Silicon macOS with `mlx>=0.29` installed):

```bash
pytest tests/metal/ -v
```

## Coding & Governance Standards

- Keep core runtime dependencies minimal (`numpy>=1.24`, plus `mlx>=0.29` gated strictly to `darwin`/`arm64`; zero `torch` dependency).
- Preserve `docs/PUBLIC_ABI.json` exports and keep `src/zipsr_mlx/staging/` excluded from the shipped wheel.
- Maintain 0-bit SHA-256 parity between the NumPy CPU oracle (`src/zipsr_mlx/core/oracle.py`) and Metal 3.1 kernels (`src/zipsr_mlx/kernels/zipsr_metal.metal`) against `tests/fixtures/golden_vectors.json`.
- Keep all GitHub Actions `uses:` pinned to full 40-character lowercase commit SHAs and pass `scripts/a2o_checkpatch.py --strict` with `total=0`.
- Sign off every commit under the Developer Certificate of Origin (`DCO`) using `git commit -s` (`Signed-off-by:`).
- License all contributions under Apache-2.0, with standard Apache-2.0 headers on all `src/zipsr_mlx/**/*.py` modules.
