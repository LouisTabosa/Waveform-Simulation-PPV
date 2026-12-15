# 5. Analyses of the elastic runs

Run them in order: later scripts read tables of earlier ones. All of them
take from seconds to two minutes and need the results pack, except 03, 04,
06, 07 and 11 (committed files).

| Script | Question | Output (in `RESULTS/data/`) |
|---|---|---|
| `01.compare_signature.py` | variants of the calibration shot against the records | `metrics_e2.csv`, `summary_e2.json` |
| `02.compare_batch.py` | every event and configuration against the records | `metrics_batch.csv`, `summary_batch.json` |
| `03.charge_vs_amplitude.py` | does the charge show in the peaks? | console |
| `04.distance_vs_amplitude.py` | and the distance? | console |
| `05.multires_analysis.py` | cost of coarsening against the 1-m run | `multires_analysis.json`, `.csv` |
| `06.stf_transfer.py` | does the source transfer to other areas? | `stf_transfer.json` |
| `07.qef_filter.py` | attenuation measured on the records | `qef_filter.json` |
| `08.stf_trunc.py` | pulse or tail of the source? | `stf_trunc.json` |
| `09.wl_sens_stf.py` | water level of the deconvolution | `wl_sens_stf.json` |
| `10.sens_analysis.py` | V<sub>S</sub> ± 10 % and isotropic source | `sens_analysis.json` |
| `11.heldout_baseline.py` | held-out empirical law and elastic model | `heldout_baseline.json` |
| `12.coda_test.py` | smooth against random heterogeneity | console, figure |
| `13.calib_stf.py` | amplitude of the source across grids: **runs 4 small simulations** (~1 h) | `4.Elastic_Simulations/RESULTS/calib_stf/` |
| `14.fc_futterman.py` | spectral centroid after the filter of the *t*\*(*d*) law | `fc_futterman.json` |

`01.compare_signature.py` takes the runs to compare:

```bash
0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/01.compare_signature.py 20hz=2_ricker20 f0fit=2_f0fit liso15=../baseline_1m/2"
```
