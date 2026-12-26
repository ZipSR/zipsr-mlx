## Summary

Describe what changed and why.

## Verification

- [ ] `pytest tests/cpu/ -v` passes
- [ ] `ruff check src tests scripts` passes
- [ ] `ruff format --check src tests scripts` passes
- [ ] `mypy src/zipsr_mlx` passes (or note `not_checked` if unavailable locally)
- [ ] `python3 -B scripts/a2o_checkpatch.py --strict` reports `total=0`
- [ ] `python3 -B scripts/check_github_actions_pins.py .github/workflows/*.yml` passes
- [ ] Golden vector 0-bit parity (`tests/fixtures/golden_vectors.json`) remains intact
- [ ] Every commit carries a valid DCO trailer (`git commit -s` / `Signed-off-by:`)
- [ ] Apple Silicon Metal tests (`pytest tests/metal/ -v`) run if Metal kernel / MLX paths changed (or state `not_checked`)
- [ ] Clean-room Apache-2.0 provenance confirmed (no copyleft code copied)

## AI Assistance

- [ ] None / minor editing
- [ ] Material AI assistance used (reviewed and verified locally)
