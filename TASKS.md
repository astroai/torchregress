# TASKS

Handoff log for work driven from the pixels-to-cosmo project (cosmodist,
torchsky, torchregress). Newest first.

## 2026-12-01: block bootstrap (800a8ef)

Done:

- `metrics.block_bootstrap_indices` and `metrics.block_bootstrap_ci`: block
  (cluster) bootstrap, any scalar or vector statistic of row indices, paired
  comparisons on shared draws. Docs in `docs/metrics/distribution.md`
  ("Block bootstrap for dependent rows"), API table, changelog, parity
  registry (no external library reference: scipy's bootstrap is iid only).
- Checks: lint, docs (strict build and quality audit), full test suite.
  `pixi run typecheck` reports 71 diagnostics, all from before this change.

Next:

- cosmodist `p2c.anchor_eval` still has its own copy (HSC patches as blocks).
  Switch it to `block_bootstrap_ci` once cosmodist's lock and its CANFAR env
  move to a torchregress commit at or after 800a8ef.

Open questions: none.
