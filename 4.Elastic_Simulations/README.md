# 4. Elastic simulations

3-D elastic finite differences with clamped air above the topography. All
queues are resumable. Except for the first, their traces are in the results
pack; those of the 1-m baseline are committed.

| Script | What it runs | Time (12–20 threads) |
|---|---|---|
| `01.run_baseline_1m.sh` | the 14 events at 1 m | ~73 h |
| `02.run_signature_variants.sh` | 8 variants of the calibration shot (source, mechanism, V<sub>S</sub> ± 10 %, random heterogeneity) | 2–4 h each |
| `03.run_multires.sh` | the 14 events in 6 coarse configurations, plus one harmonic average (85 runs) | ~4 h |

Needs: the models of `2.Build_Models` and the container. `SConstruct` is the
simulation itself, called by the scripts; `batch_1m/` keeps the exact
version that produced the 1-m baseline. `check_stability.py` is called after
each run.
