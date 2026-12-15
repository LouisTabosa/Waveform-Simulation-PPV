# 2. Geological models

`inputs/` holds the interpreted top surfaces of the units. The models are
not committed (they are large and take minutes to rebuild): run 01 to 03
once.

| Script | What it does | Writes (in `RESULTS/`) | Time |
|---|---|---|---|
| `01.build_model123.py` | 1-m model of the calibration area | `Model3D/` | 30 s |
| `02.build_model_crop.py` | 1-m model around each of the other events | `Model3D_*/` | 90 s |
| `03.upscale_all.sh` | averaged models (calls `upscale_crop.py`) | `upscaled/` | ~3 min |
| `04.make_stochastic_model.py` | (optional) random heterogeneity inside the units, for one sensitivity run | `Model3D_stoch/` | 1 min |
| `05.datum_by_area.py` | model surface against surveyed elevations | `data/datum_by_area.json` | seconds |

01, 02 and 05 need `--pip-openpyxl`.
