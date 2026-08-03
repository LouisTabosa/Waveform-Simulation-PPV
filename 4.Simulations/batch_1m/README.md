# batch_1m — single-hole validation batch (14 simulations, ~73 h with 20 threads)

This directory is the exact kit used for the published 1-m baseline
runs. The `SConstruct` here is the verbatim copy used for those runs — it intentionally predates the `PLACE`,
`RES`, `VSSCALE` and `ISO` extensions of `4.Simulations/SConstruct`; keep it
unchanged so the 1-m baseline stays reproducible bit-for-bit. The copy of
`check_stability.py` here is deliberate for the same reason: this kit is
meant to be self-contained, so it does not reach outside itself.

How to run:

1. Build the Docker image first (see `0.Environment/`).
2. From anywhere:
       bash 4.Simulations/batch_1m/run_batch.sh
   (`THREADS=16 bash ...` to reduce; default 20)
3. The batch is RESUMABLE: if interrupted (reboot, backup, ...), just run
   `run_batch.sh` again — already-collected runs are skipped.
4. `results_1m.tar.gz` is refreshed after EACH run — partial results can be
   copied elsewhere at any time (no need to wait the full ~73 h).
5. Disk: peak ~65 GB (heavy intermediates are cleaned after each run; the
   wavefield snapshots stay in `runs/*/RSFDATA` — deletable after backup).
   The script warns below 30 GB free and aborts below 10 GB.
6. If "INSTABILITY DETECTED" appears: do NOT continue; keep the
   `RESULTS/baseline_1m` folder + `runs/<run>/stability.json` for analysis.

Run order: 2 (anchor, ~3.6 h) -> 1911_F05..F10 (~4.7 h each)
-> 2023_F4, F8, F5, F6, F1, F2, F3 (~5-7 h each).

Note: the repository already ships the collected results of this batch in
`4.Simulations/RESULTS/baseline_1m/` — re-running is only needed to reproduce them
from scratch.
