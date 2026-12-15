# 7. Attenuation calibration and viscoelastic simulations

| Script | What it does | Time |
|---|---|---|
| `01.futterman_ceiling.py` | what a spectral correction alone can recover | 30 s |
| `02.calibrate_alpha.py` | *Q* = α·V<sub>S</sub> with α from the field, global calibration (needs the 1-m models) | seconds |
| `03.calibrate_alpha_per_fold.py` | α and reference frequency from the training areas of each held-out fold | seconds |
| `04.bootstrap_alpha.py` | confidence interval of α per fold | seconds |
| `05.prepare_event_3d.py` to `12.place_sources_coarse.py` | building blocks of the runs, called by 13 | |
| `13.run_all.sh` | **every viscoelastic run of the article**, by blocks | see below |

| Block of `13.run_all.sh` | Runs |
|---|---|
| `base` | 14 events at 1 m: attenuation × surface (4–9 h per run) |
| `factorial` | 14 events × 6 coarse configurations (minutes per run) |
| `folds` | 14 events at 1 m, calibration of each held-out fold: the main result (43 runs, ~6 h each) |
| `folds_coarse` | the same in D10 and L25/dx25 (86 runs, minutes each) |
| `geology` | interfaces shifted by −35, −10, +10 and +35 m (56 runs, minutes each) |
| `geometry` | position of source and receivers, and width of the source |

The traces of every block are in the results pack (`RESULTS/runs/`): one
folder per run, named `<event>[__<configuration>][__<variant>]`, with the
traces (`dat_*.rsf`), the parameters (`par3d.json`) and the log.

A quick test of the whole chain, about 10 minutes with the models ready:

```bash
W=0.Environment/run_madagascar.sh
mv 7.Viscoelastic_Simulations/RESULTS/runs/2023_F8__L50dx50 /tmp/
$W "python3 7.Viscoelastic_Simulations/05.prepare_event_3d.py --event 2023_F8 --config L50dx50"
$W "python3 7.Viscoelastic_Simulations/07.run_event_3d.py --event 2023_F8 --config L50dx50 --runs gate,visco_vm1"
```
