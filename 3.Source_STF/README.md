# 3. Source time function

Estimated once, on the calibration shot, and injected in every other run.

| Script | What it does | Needs | Writes (in `RESULTS/`) |
|---|---|---|---|
| `01.fit_wavelet.py` | dominant frequency of the shot | `1.Data` | `wavelet_fit.json` |
| `02.run_ricker_shots.sh` | two elastic runs of the shot with Ricker sources (hours) | models | `4.Elastic_Simulations/RESULTS/signature_variants/` |
| `03.stf_deconvolution.py` | deconvolves the synthetics from the records | 02 or the results pack | `stf_deconvolution.json` |
| `04.make_wav_nt15001.py` | pads the result to the length of the simulations | the `2_stf` run (stage 4, 02) or the results pack | `wav_stf_nt15001.rsf` |

`wav_stf_nt15001.rsf` is committed: the simulations can start from it.
