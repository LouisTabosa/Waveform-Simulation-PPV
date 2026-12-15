# Full-waveform modelling of blast-induced ground vibration: reproduction package

Code, field data and reference results for the article

> **Physics-based full-waveform modelling of blast-induced ground vibration in an open-pit mine: a held-out evaluation**
> L. D. G. Tabosa, J. J. S. de Figueiredo, V. F. N. Torres, S. S. Martins
> (*Rock Mechanics and Rock Engineering*, under review, 2026)

Fourteen production blasts of a large open-pit iron-ore mine in Brazil are
simulated in 3-D by finite differences, with an elastic and a viscoelastic
model, over six combinations of averaging window and grid spacing. The
synthetics are compared with three-component seismograph records, and the
peak particle velocity is predicted for mine areas left out of the
calibration.

## How the repository is organised

**Folders and files are numbered in the order of use.** A numbered file is
something you run; a file without a number is a helper that other files
import or call.

| Folder | What it does | Time |
|---|---|---|
| `0.Environment/` | container, solvers, results pack, run-all and check scripts | ~1–2 h once |
| `1.Data/` | field records: audit, segmentation, event geometry | 1 min |
| `2.Build_Models/` | geological models at 1 m and averaged models | ~5 min |
| `3.Source_STF/` | source time function from the calibration shot | 1 min * |
| `4.Elastic_Simulations/` | 3-D elastic runs | days ** |
| `5.Elastic_Analysis/` | analyses of the elastic runs | ~5 min |
| `6.Solver_Verification/` | solver source and benchmarks against independent solutions | 1 min * |
| `7.Viscoelastic_Simulations/` | attenuation calibration and 3-D viscoelastic runs | weeks ** |
| `8.Viscoelastic_Analysis/` | **the main results of the article** | ~18 min |
| `9.Pilot_Studies/` | 2-D and 2.5-D pilots and controls cited in the Supplementary Information | ~5 min * |
| `common/` | functions shared by the numbered scripts (nothing to run) | |

\* analyses only. \*\* the traces are in the results pack: **no simulation is
needed to reproduce the analyses.**

In every folder, `inputs/` holds what must be supplied, `RESULTS/` what the
scripts write, and `README.md` lists the scripts, what each one needs and
what it produces.

## Three ways to use it

### Route 1. Look at the numbers (nothing to install)

Every number of the article comes from the JSON and CSV files in the
`RESULTS/data/` folders, all committed. The table
[below](#which-script-produces-which-result) tells which file holds which
result. For example, the held-out evaluation is in
`8.Viscoelastic_Analysis/RESULTS/data/heldout_per_fold.json`, with one line
per station and event in `heldout_per_fold_pairs.csv`.

### Route 2. Redo the analyses (no simulation)

```bash
git clone https://github.com/LouisTabosa/Waveform-Simulation-PPV
cd Waveform-Simulation-PPV
bash 0.Environment/01.build_container.sh         # once, ~1-2 h

# a) the analyses that read only committed files (~3 min)
bash 0.Environment/04.run_analyses.sh tables

# b) all of them: download results_pack.tar.gz (Release v2.0) to this folder
bash 0.Environment/03.unpack_results.sh
W=0.Environment/run_madagascar.sh
$W --pip-openpyxl "python3 2.Build_Models/01.build_model123.py"
$W --pip-openpyxl "python3 2.Build_Models/02.build_model_crop.py"
bash 0.Environment/04.run_analyses.sh all        # ~25 min

# compare what you got with the reference outputs
python3 0.Environment/05.check_results.py
```

To run a single script, use the container wrapper from the root of the
repository:

```bash
0.Environment/run_madagascar.sh "python3 8.Viscoelastic_Analysis/07.heldout_per_fold.py"
```

A script that lacks an input stops and says what to run or unpack.

### Route 3. Redo the simulations

After the first two model scripts above:

```bash
bash 2.Build_Models/03.upscale_all.sh                   # averaged models, ~3 min
bash 0.Environment/02.compile_solvers.sh                 # 1 min
bash 3.Source_STF/02.run_ricker_shots.sh                 # 2-4 h each
bash 4.Elastic_Simulations/01.run_baseline_1m.sh         # ~73 h, 20 threads
bash 4.Elastic_Simulations/02.run_signature_variants.sh  # 2-4 h each
bash 4.Elastic_Simulations/03.run_multires.sh            # ~4 h
bash 7.Viscoelastic_Simulations/13.run_all.sh base factorial folds folds_coarse geology geometry
```

Every queue is resumable and skips complete runs, so with the results pack
unpacked nothing is recomputed: move or delete the run you want to redo.
The coarse grids take minutes per event and are the place to start. The
verification benchmarks are in `6.Solver_Verification/README.md`.

## Requirements

- Linux with Docker. The image compiles Madagascar from source, pinned to the
  commit used in the article; it also carries the Python used by almost every
  script (numpy 1.26, scipy 1.11, matplotlib 3.6).
- Analyses: 8 GB of RAM. Simulations at 1 m: ~20 GB of RAM and 12 or more
  threads.
- Disk: ~200 MB for the clone, ~1.5 GB with the results pack unpacked, ~6 GB
  with the models.
- Two optional parts need packages outside the container: the residual
  learner (`0.Environment/requirements_learners.txt`) and the reference
  solutions of the benchmarks (`0.Environment/requirements_benchmarks.txt`).

## Which script produces which result

Sections of the article and, with an S, of the Supplementary Information.
Outputs are in the `RESULTS/` of the same folder.

| Result | Section | Script | Output |
|---|---|---|---|
| Field records matched to the blasts | 2.2 | `1.Data/01.audit_mirroring.py` | `mirror_audit.json` |
| Elevation misfit of the model surface | S2.2 | `2.Build_Models/05.datum_by_area.py` | `datum_by_area.json` |
| Source time function | 3.2, S4.1 | `3.Source_STF/03.stf_deconvolution.py` | `stf_deconvolution.json` |
| Transfer of the source between sub-areas | S4.3 | `5.Elastic_Analysis/06.stf_transfer.py` | `stf_transfer.json` |
| Sensitivity to V<sub>S</sub> and to the source mechanism | S2.3, S4 | `5.Elastic_Analysis/10.sens_analysis.py` | `sens_analysis.json` |
| Cost of coarsening, elastic model | 4.1, S7 | `5.Elastic_Analysis/05.multires_analysis.py` | `multires_analysis.json` |
| Attenuation measured on the records, *t*\*(*d*) | S6 | `5.Elastic_Analysis/07.qef_filter.py` | `qef_filter.json` |
| Verification against independent solutions | 4.1, S10 | `6.Solver_Verification/06`, `07`, `08` | `benchmark_errors.json`, `error_vs_distance.json`, `moment_source.json` |
| Ceiling of a spectral correction | S6.2 | `7.Viscoelastic_Simulations/01.futterman_ceiling.py` | `futterman_ceiling.json` |
| Attenuation calibration, global and per fold | 3.1, S5 | `7.Viscoelastic_Simulations/02`, `03`, `04` | `calibrate_alpha*.json`, `bootstrap_alpha.json` |
| Both models against the field, all events | 4.2, S7 | `8.Viscoelastic_Analysis/01.dataset_metrics.py` | `dataset_metrics.json`, `.csv` |
| **Physics factorial: attenuation × free surface** | 4.2 | `8.Viscoelastic_Analysis/06.physics_factorial.py` | `physics_factorial.json` |
| **Held-out scalar PPV, calibration per fold** | 4.3 | `8.Viscoelastic_Analysis/07.heldout_per_fold.py` | `heldout_per_fold.json` |
| The same on the coarse grids | 4.1, 4.3 | `8.Viscoelastic_Analysis/08.heldout_per_fold_coarse.py` | `heldout_per_fold_coarse.json` |
| Event-level statistics | 4.2, 4.3, S9.2 | `8.Viscoelastic_Analysis/09`, `10` | `event_statistics_*.json` |
| Near and far strata | 4.3 | `8.Viscoelastic_Analysis/11.near_far_strata.py` | `near_far_strata.json` |
| Ordering of stations against distance | 4.2 | `8.Viscoelastic_Analysis/12.rank_vs_distance.py` | `rank_vs_distance.json` |
| **Spectral centroid and regulatory frequency** | 4.4 | `8.Viscoelastic_Analysis/13`, `14` | `frequency*.json` |
| Window factorial for both models | 4.1, S7.1 | `8.Viscoelastic_Analysis/03.resolution_factorial.py` | `resolution_factorial.json` |
| Attenuation delivered by the solver | S7.2 | `8.Viscoelastic_Analysis/04.delivered_tstar.py` | `delivered_tstar.json` |
| Null level for the correlations | S7.5 | `8.Viscoelastic_Analysis/21`, `22` | `parity_and_nulls.json`, `null_correlations_by_event.json` |
| Distance exponents | S8.3 | `8.Viscoelastic_Analysis/25.dataset_decay.py` | `dataset_decay.json` |
| Alignment and phase | S9.1 | `8.Viscoelastic_Analysis/05.alignment_sensitivity.py` | `alignment_sensitivity.json` |
| Composition of the dataset, multi-hole events | S9.3 | `8.Viscoelastic_Analysis/24.dataset_sufficiency.py` | `dataset_sufficiency.json` |
| Band-limited and broadband peaks | S9.4 | `8.Viscoelastic_Analysis/15.band_sensitivity.py` | `band_sensitivity.json` |
| Leave-one-event-out and other robustness checks | 4.3, S9 | `8.Viscoelastic_Analysis/16.robustness_per_fold.py` | `robustness_per_fold.json` |
| Position of the geological interfaces | S2.4 | `8.Viscoelastic_Analysis/17.geology_sensitivity.py` | `geology_sensitivity.json` |
| Geometry control of the coarse grids | S10.6 | `8.Viscoelastic_Analysis/18.geometry_control.py` | `geometry_control.json` |
| Residual learner | 5.4, S11 | `8.Viscoelastic_Analysis/02.residual_learner.py` | `residual_learner.json` |

The figures and tables of the article are typeset by a separate manuscript
pipeline that is not part of this package: what is distributed here are the
analyses and the numbers behind them.

## Glossary

Comments and messages are in English. Some variable names, some keys of the
JSON and CSV files and some command-line options are still in Portuguese:
they are the on-disk format of the project, and renaming them would change
every reference file without changing a number.

| Term | Meaning |
|---|---|
| `2`, `E2` | the calibration shot (event A-1 in the article), which supplies the source time function |
| `1911_F05` … `2023_F8` | event keys: campaign and hole |
| `D10` | 1-m geology sampled on a 10-m grid |
| `L25dx25`, `L50dx10` … | averaging window (m) and grid spacing (m) |
| `elast` / `visco` | elastic / viscoelastic model |
| `vm0` / `vm1` | surface treatment: clamped air / traction-free surface |
| `sem_B`, `sem_C`, `sem_D`, `BD` | calibration without area B, C, D; calibration on all of B–D |
| `estrito` / `publicado` | calibration per held-out fold (**main result**) / global calibration |
| `campo`, `evento`, `estacao`, `pares` | field, event, station, station–event pairs |
| `fator`, `erro`, `mediana`, `ic95` | factor, error, median, 95 % confidence interval |
| `lei_dm`, `usbm` | empirical law in distance and charge; scaled-distance law |
| `escala`, `pico` | site law fitted to the waveform scale; to the ratio of peaks |
| `hibrido`, `aprendiz` | hybrid predictor, residual learner |
| SD | scaled distance, m kg<sup>-1/2</sup> |

## Data statement

The field dataset is de-identified: neither the mine nor the operator is
named; coordinates are in a local frame; the waveform files keep only the
numeric samples (the vendor exports contain personal and site metadata and
are not distributed); the blast and monitoring spreadsheet uses neutral area
keys and only the columns that the pipeline reads. The vendor exports are
available from the corresponding author upon reasonable request, subject to
the approval of the operator.

## License and citation

- Code: **GPL-2.0-or-later** (the solvers derive from `sfewefd3d` of
  Madagascar, Colorado School of Mines, GPL-2+). See `LICENSE`.
- Field data (`1.Data/`): **CC-BY-4.0**.
- Please cite the article (see `CITATION.cff`).

## Versions

**v2.0** accompanies the revised article. New: calibration per held-out fold,
physics factorial over every event, event-level statistics, regulatory
frequency, benchmarks against independent solutions, sensitivity to the
interfaces, geometry control and residual learner. Folders and files were
renumbered in the order of use.

Corrections to v1.0:

- `corpus_visco_metrics.csv` stored the synthetic peaks with six decimal
  places, that is, one or two significant digits. It now keeps seven
  significant digits (`dataset_metrics.csv`). The main metrics were computed
  before rounding and do not change; a few secondary quantities read from
  that table do, in the second digit.
- Several scripts looked for an input under an old name, or read and wrote
  outside `RESULTS/`, and did not run on a fresh clone.
- Some run files of the results pack carried absolute paths of the authors'
  machine; they are now relative.

**v1.0** (`git checkout v1.0`) is the state at the first submission.
