# Benchmark results

> ← [Reports](index.md) | [Home](../index.md) →

The comparisons against external libraries are in the [Benchmarks](../benchmarks/index.md)
tab. Its pages are generated from one parity run of the benchmark harness, and every page
gives the run's dates, the torchregress version and the seeds.

## Research benchmarks not in the parity run

These are directional, single-seed or small-seed measurements from later harness runs.
They are not on the Benchmarks pages yet.

### Errors in variables

On the synthetic EIV designs, `TLS`/`ODR` win low-noise linear problems, while
`EnsembleEIV` and `RC` are safer at high noise.

### Imbalanced targets

On California housing, `BMC` gives the best tail/worst-region tradeoff among
loss-level methods, `GroupDRO` wins worst-group MAE, and `VIR` wins NLL/CRPS.
On the synthetic stress target, simpler methods and representation-level losses
remain competitive; `RankSim` is neutral under the shared budget.

### LSST DESC PZ Data Challenge

The harness benchmarks the official challenge task-set-1 files with
torchregress heads and TabM. On a held-out 20% split of the 100k training
catalog, the NSF flow gave the best 10yr point/p(z) metrics
(RMSE ≈ 0.020, σ_NMAD ≈ 0.010, NLL ≈ −2.70) while TabM was nearly as accurate
in ~30 s instead of ~45 min. These are strong internal numbers, **not** an
official leaderboard result: the challenge test labels are withheld.
