# Full-waveform modelling of blast-induced ground vibration — reproduction package

Code, field data and reference results for the article

> **An experiment design for physics-based, full-waveform modelling of
> blast-induced ground vibration in an open-pit mine**
> L. D. G. Tabosa, J. J. de Figueiredo, V. F. N. Torres, S. S. Martins
> (submitted to *Rock Mechanics and Rock Engineering*, 2026)

The study builds a two-tier modelling experiment around production blasts at
a large open-pit iron-ore mine in Brazil: an **elastic screening tier**
(14 single-hole events, 3-D finite differences, multi-resolution factorial)
and a **viscoelastic physics reference tier** (SLS attenuation calibrated on
the field data), validated against three-component seismograph records.

The folders are numbered in execution order; each stage only depends on the
previous ones.

| Folder | Contents |
|---|---|
| `0.Environment/` | Dockerfile (Madagascar pinned to the exact commit used), custom elastic solver source, container wrapper `run_madagascar.sh` |
| `1.Data/` | segmentation and audit scripts; `inputs/` holds what you must have (65 beheaded waveform CSVs, `blast_data.xlsx`) and `RESULTS/` what they produce (`segments_signature/`, `segments_batch/`, `mirror_audit.json`, `events.json`) |
| `2.Build_Models/` | scripts that build the models; `inputs/` holds the geological surfaces, `RESULTS/` holds everything they write: the 1-m models (`Model3D*`), the upscaled grids (`upscaled/`) and the datum table |
| `3.Source_STF/` | source chain of the signature shot: wavelet fit, STF deconvolution, `RESULTS/wav_stf_nt15001.rsf` (the empirical STF used by every simulation) |
| `4.Simulations/` | SConstruct + drivers: 1-m baseline batch (`batch_1m/`), multi-resolution matrix, signature-shot variants; outputs under `RESULTS/` (`baseline_1m/` in git, `multires/` and `signature_variants/` in the release pack) |
| `5.Elastic_Analysis/` | elastic screening-tier analyses (field x synthetic metrics, multi-resolution, amplitude calibration, Q_ef spectral ratios, STF sensitivity) + reference outputs in `RESULTS/data/` |
| `6.Viscoelastic_Analysis/` | viscoelastic solvers (`src/`), stages 0–5: Futterman ceiling, Q=α·Vs calibration, 2-D pilot, 2.5-D section, 3-D runs, anchor analyses, and the corpus-scale analyses of stage 5 + reference outputs in `RESULTS/stage*/data/` |

## Requirements

- Linux with Docker (the image builds Madagascar from source; ~1–2 h once).
- ~20 GB RAM and 12+ threads for the 1-m simulations (analyses need much less).
- Disk: repo ~190 MB; results pack 432 MB (~525 MB unpacked); re-running the 1-m
  batch peaks at ~65 GB. The corpus-scale analyses of stage 5 need only
  two CSV files (173 kB, already in git) unless you re-run the three
  scripts that read the receiver traces.

## Shortest path: check the paper's numbers from two CSV files

Most of the corpus-scale analysis reads only two comma-separated
tables, 173 kB together, both committed to git:

```
6.Viscoelastic_Analysis/RESULTS/stage5/data/corpus_visco_metrics.csv
6.Viscoelastic_Analysis/RESULTS/stage5/data/corpus_factorial_metrics.csv
```

One row per station, event and tier: distance, charge, field peak,
synthetic peak, waveform correlation, spectral centroid, optimal
scale. Seven of the ten stage-5 scripts need nothing else, so after
building the container image you can reproduce the waveform, spectral,
ranking and held-out-PPV results without downloading the heavy pack
and without running a single simulation:

```bash
W=0.Environment/run_madagascar.sh
$W "python3 6.Viscoelastic_Analysis/stage5/analyze_corpus_decay.py"
$W "python3 6.Viscoelastic_Analysis/stage5/analyze_nearfield_power.py"
$W "python3 6.Viscoelastic_Analysis/stage5/analyze_window_and_empirical_law.py"
$W "python3 6.Viscoelastic_Analysis/stage5/figure_spectral_centroid.py"
python3 6.Viscoelastic_Analysis/stage5/test_centroid_trend.py   # numpy only
```

Each writes into `RESULTS/stage5/data/`. The files already committed
there are the reference outputs: re-running should overwrite them with
identical content.

## Quick start (skip the simulations)

All heavy simulation outputs are shipped, so every analysis and figure of
the paper can be reproduced without running a single simulation:

```bash
git clone <this repo> && cd <repo>
# 1. build the container image (~1-2 h, once)
docker build --build-arg USERNAME=$USER --build-arg UID=$(id -u) \
    --build-arg GID=$(id -g) -t madagascar:1.0 0.Environment/docker/
# 2. fetch the heavy results from the GitHub Release and unpack
#    (results_pack.tar.gz next to unpack_results.sh)
./unpack_results.sh
# 3. compile the viscoelastic solvers (~1 min)
0.Environment/run_madagascar.sh "bash 6.Viscoelastic_Analysis/src/build.sh"
# 4. rebuild the 1-m models (~2 min) — several analyses read them
0.Environment/run_madagascar.sh --pip-openpyxl \
    "python3 2.Build_Models/build_model123.py && python3 2.Build_Models/build_model_crop.py"
bash 2.Build_Models/run_upscale_all.sh          # upscaled grids (~15 min)
# 5. run the analyses (minutes each) — see the stage-by-stage list below
```

## Full pipeline, stage by stage

Estimated wall-clock costs in parentheses (12–20 threads).

**0. Environment** — build the Docker image (above). The Madagascar source
is pinned via `ARG MADAGASCAR_COMMIT` to the commit inside the image used
for all published runs. `run_madagascar.sh` mounts the repo at the same
path inside the container so RSF headers stay valid on both sides.

**1. Field data** (seconds–minutes each; `--pip-openpyxl` variants of the
wrapper install openpyxl in the container):

```bash
cd 1.Data
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl 'python3 audit_mirroring.py'
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl 'python3 extract_signature.py'
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl 'python3 make_events_json.py'
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh --pip-openpyxl 'python3 extract_batch_segments.py'
```

The audit maps every spreadsheet row to a waveform window by PPV
fingerprint; the extractors cut the analysis windows; `make_events_json.py`
turns the spreadsheet into the simulation geometry file. The shipped
`segments_*`, `mirror_audit.json` and `events.json` are exactly what these
scripts produce. Diagnostics: `diagnose_untabulated_sequence.py`, `campaign_bbox.py`.

**2. Models** (~2 min for the 1-m models, ~15 min for the upscaled set):

```bash
0.Environment/run_madagascar.sh --pip-openpyxl "python3 2.Build_Models/build_model123.py"
0.Environment/run_madagascar.sh --pip-openpyxl "python3 2.Build_Models/build_model_crop.py"
bash 2.Build_Models/run_upscale_all.sh
0.Environment/run_madagascar.sh "python3 2.Build_Models/make_stochastic_model.py"   # optional (stoch variant)
```

**3. Source (STF)** — needs the 2_ricker20/2_f0fit runs (from the pack
or stage 4):

```bash
cd 3.Source_STF
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh 'python3 fit_wavelet.py'
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh 'python3 stf_deconvolution.py'
RUN_DIR=$PWD ../0.Environment/run_madagascar.sh 'python3 make_wav_nt15001.py'
```

**4. Simulations** (all resumable; skip if you unpacked the results pack):

```bash
bash 4.Simulations/batch_1m/run_batch.sh      # 14 x 1-m baseline (~73 h, 20 thr)
bash 4.Simulations/run_e2_variants.sh         # 8 signature-shot variants (~2-4 h each)
bash 4.Simulations/run_multires.sh            # 85 multi-resolution runs (~4 h)
```

**5. Elastic analyses** (minutes each, in this order):

```bash
cd 5.Elastic_Analysis
W=../0.Environment/run_madagascar.sh
RUN_DIR=$PWD $W 'python3 compare_e2.py 20hz=2_ricker20 f0fit=2_f0fit liso15=../4.Simulations/RESULTS/baseline_1m/2'
RUN_DIR=$PWD $W 'python3 compare_batch.py'
RUN_DIR=$PWD $W 'python3 multires_analysis.py'
RUN_DIR=$PWD $W 'python3 qef_filter.py'
RUN_DIR=$PWD $W 'python3 stf_transfer.py'
RUN_DIR=$PWD $W 'python3 stf_trunc.py'
RUN_DIR=$PWD $W 'python3 sens_analysis.py'
RUN_DIR=$PWD $W 'python3 heldout_baseline.py'
# calib_stf.py re-runs 4 small simulations (~1 h); its output ships in
# 4.Simulations/RESULTS/calib_stf/calib_factors_stf.json
```

**6. Viscoelastic tier** (analyses are minutes; simulations noted):

```bash
cd 6.Viscoelastic_Analysis
W=../0.Environment/run_madagascar.sh
RUN_DIR=$PWD $W 'python3 stage0_futterman_loao.py'          # Futterman ceiling
python3 stage1/calibrate_alpha.py                            # Q = alpha*Vs (plain python, no container)
# stage1 2-D pilot + stage2 2.5-D section re-simulation: extract_slice2d /
# run_analyze_pairs / extract_section25d / run_section25d (hours; the
# section outputs ship in RESULTS/stage2/section_F8*)
RUN_DIR=$PWD $W 'python3 stage2/q_sr_vs_cfs.py'
RUN_DIR=$PWD $W 'python3 stage2/ratio_vs_futterman.py'
# stage3 3-D visco simulations: prepare_f8_3d/run_f8_3d (gates + 2x2),
# prepare_e2_3d/run_e2_3d, and stage3/queue_visco_factorial.sh for the
# anchors + coarse factorial (~85 h + ~3 h; outputs ship in RESULTS/stage3/runs)
RUN_DIR=$PWD $W 'python3 stage3/analyze_f8_3d.py'
RUN_DIR=$PWD $W 'python3 stage3/analyze_anchor_panel.py'
RUN_DIR=$PWD $W 'python3 stage4/analyze_field_ppv.py'
RUN_DIR=$PWD $W 'python3 stage4/analyze_multires_visco.py'
RUN_DIR=$PWD $W 'python3 stage4/analyze_loao_visco.py'
RUN_DIR=$PWD $W 'python3 stage4/analyze_f5_corner.py'
RUN_DIR=$PWD $W 'python3 stage4/analyze_vm_imprint.py'
# two A/B controls that re-run a few short simulations each (minutes):
RUN_DIR=$PWD $W 'python3 stage4/ab_alpha_quadruple.py'
RUN_DIR=$PWD $W 'python3 stage4/ab_source_footprint.py'
```

**Stage 5 — corpus scale.** Stages 0–4 work on four anchor events;
stage 5 runs the same comparisons over every event. The first three
scripts read the receiver traces in `RESULTS/stage3/runs/` (shipped in
the results pack); the rest need only the two CSV files those first
scripts write, so they can be run on their own (see the shortcut
section above).

```bash
cd 6.Viscoelastic_Analysis
W=../0.Environment/run_madagascar.sh
# needs the run directories:
$W 'python3 stage5/analyze_corpus_visco.py'         # ~10 min
$W 'python3 stage5/analyze_corpus_factorial.py'     # ~10 min
$W 'python3 stage5/verify_delivered_tstar.py'
# need only the two CSV files written above:
$W 'python3 stage5/analyze_parity_and_nulls.py'
$W 'python3 stage5/analyze_canonical_ablation.py'
$W 'python3 stage5/analyze_nearfield_power.py'
$W 'python3 stage5/analyze_window_and_empirical_law.py'
$W 'python3 stage5/analyze_corpus_decay.py'
$W 'python3 stage5/figure_spectral_centroid.py'
python3 stage5/test_centroid_trend.py               # numpy only, no container
```

Also on the model side, and independent of everything above:

```bash
0.Environment/run_madagascar.sh --pip-openpyxl \
    "python3 2.Build_Models/datum_by_area.py"
```

Every analysis writes JSON/CSV into the corresponding `RESULTS/` folder;
the versions committed to git are the reference outputs used by the paper —
re-running should reproduce them (numerically identical under the pinned
container).

## Which script produces which result

The folders follow the execution order, not the order of the paper.
This table goes the other way: from a result in the article to the
script that computes it and the file it writes.

| Result in the paper | Script | Output |
|---|---|---|
| One source time function transfers across areas (held-out gate) | `5.Elastic_Analysis/stf_transfer.py` | `stf_transfer.json` |
| Truncating the source changes nothing | `5.Elastic_Analysis/stf_trunc.py` | `stf_trunc.json` |
| Resolution factorial: cost of coarsening, elastic tier | `5.Elastic_Analysis/multires_analysis.py` | `multires_analysis.csv/.json` |
| Site law and amplitude calibration | `5.Elastic_Analysis/distance_vs_amplitude.py`, `charge_vs_amplitude.py` | in `RESULTS/data/` |
| Effective Q from field/synthetic spectral ratios | `5.Elastic_Analysis/qef_filter.py` | `qef_filter.json` |
| Held-out scalar-PPV baseline (empirical law vs physical chains) | `5.Elastic_Analysis/heldout_baseline.py` | `heldout_baseline.json` |
| Futterman ceiling: ideal spectral correction | `6.Viscoelastic_Analysis/stage0_futterman_loao.py` | `stage0/data/` |
| Q = alpha x Vs calibration | `stage1/calibrate_alpha.py` | `stage1/data/calibrate_alpha.json` |
| Solver verified against the exact SLS operator | `stage1/validate_homogeneous.py` | `stage1/data/` |
| Two t* estimators disagree on the field | `stage2/q_sr_vs_cfs.py` | `stage2/data/q_sr_vs_cfs.json` |
| Full-waveform ratio vs the 1-D Futterman operator | `stage2/ratio_vs_futterman.py` | `stage2/data/` |
| Surface x attenuation ablation at the anchors | `stage3/analyze_f8_3d.py`, `stage4/analyze_f5_corner.py` | `stage3/data/`, `stage4/data/` |
| Clamped-air surface suppresses far-field vertical peaks | `stage3/analyze_f8_3d.py` | `stage3/data/analyze_f8_3d.json` |
| Robustness of the tier to alpha (both directions) | `stage4/ab_alpha_half.py`, `stage4/ab_alpha_quadruple.py` | `stage4/data/` |
| Numerical dispersion or source footprint? | `stage4/ab_source_footprint.py` | `stage4/data/ab_source_footprint.json` |
| **Waveform, spectrum, ranking and held-out PPV at corpus scale** | `stage5/analyze_corpus_visco.py` | `stage5/data/corpus_visco*` |
| **Window/grid factorial at corpus scale; resolution guideline** | `stage5/analyze_corpus_factorial.py` | `stage5/data/corpus_factorial*` |
| Does the solver deliver the attenuation it was given? | `stage5/verify_delivered_tstar.py` | `stage5/data/delivered_tstar.json` |
| Near-field parity: how much power does the stratum have? | `stage5/analyze_nearfield_power.py` | `stage5/data/nearfield_power.json` |
| Phase-randomised null; alpha leakage; band retention | `stage5/analyze_parity_and_nulls.py` | `stage5/data/parity_and_nulls.json` |
| Ablation under the canonical chain; twin events | `stage5/analyze_canonical_ablation.py` | `stage5/data/canonical_ablation.json` |
| Distance-decay exponents; centroid bias convention | `stage5/analyze_corpus_decay.py` | `stage5/data/corpus_decay.json` |
| Window at fixed grid; the empirical law written out | `stage5/analyze_window_and_empirical_law.py` | `stage5/data/window_and_empirical_law.json` |
| Spectral centroid versus distance | `stage5/figure_spectral_centroid.py` | `stage5/figs/spectral_centroid*.png` |
| Do the centroid curves capture the trend? | `stage5/test_centroid_trend.py` | `stage5/data/centroid_trend.json` |
| Datum consistency of the model surface, per area | `2.Build_Models/datum_by_area.py` | `2.Build_Models/RESULTS/data/datum_by_area.json` |

Figures and tables of the article are typeset from a separate
manuscript pipeline that is not part of this package; what is
distributed here are the analyses and the numeric results behind them.

## Data statement

The field dataset is de-identified: the mine and operator are not named
anywhere; the local metric coordinate frame is site-internal; waveform CSVs
are "beheaded" (numeric samples only — the original vendor exports contain
personal and site metadata and are not distributed); the blast/monitoring
spreadsheet ships with neutral area keys (`Area_A/B/CD...`) and only the
columns the pipeline uses. Raw vendor exports may be made available by the
authors upon reasonable request, subject to the operator's approval.

## License and citation

- Code: **GPL-2.0-or-later** (the finite-difference solvers derive from
  Madagascar's `sfewefd3d`, Colorado School of Mines, GPL-2+; everything
  else follows). See `LICENSE`.
- Field data (`1.Data/`): **CC-BY-4.0**.
- Please cite the article (see `CITATION.cff`).

## Notes

- Comments and console messages are in English; some *data* keys inside
  JSON/CSV outputs remain in Portuguese (e.g. `n_segmentos`, `mediana`,
  `visco_ganha`) — they are part of the published pipeline's on-disk
  format and were kept verbatim so shipped and regenerated outputs stay
  byte-comparable. Renaming them would change every reference file
  without changing a single number.
- Script names describe what the script computes, not the order in
  which the analyses were written. A few scripts group several checks
  that share the same inputs; their module docstring lists the blocks
  and the table above says which result each one supports.
- `4.Simulations/batch_1m/SConstruct` is intentionally an older variant of
  `4.Simulations/SConstruct`: it is the exact file used for the published
  1-m baseline (see `batch_1m/README.md`).
- Directory names follow the execution order 0→6. Inside every numbered
  folder the same rule holds: scripts at the top level, files you must
  supply under `inputs/`, everything the scripts write under `RESULTS/`.
  Simulation outputs are named after the event key, so the signature
  shot is `2` in `RESULTS/baseline_1m/` and `2_stf`, `2_ricker20`, ...
  in `RESULTS/signature_variants/`. Heavy outputs are distributed via
  the GitHub Release (`results_pack.tar.gz`, see `unpack_results.sh`).
