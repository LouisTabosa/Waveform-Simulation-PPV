# 8. Viscoelastic analyses: the main results

None of these scripts simulates anything. All but 12, 18, 20 and 23 to 28
read the traces of the results pack. Run them in order: later scripts read
the tables of earlier ones. Outputs in `RESULTS/data/`, with the number
dropped: `07.heldout_per_fold.py` writes `heldout_per_fold.json` and
`heldout_per_fold_pairs.csv`.

| Script | Question |
|---|---|
| `01.dataset_metrics.py` | how do both models compare with the 77 station-event pairs? (global calibration) |
| `02.residual_learner.py` | what does a learner fitted on the residuals add? (needs scikit-learn and xgboost, see `0.Environment/README.md`) |
| `03.resolution_factorial.py` | what does coarsening cost, in each model? (4 min) |
| `04.delivered_tstar.py` | does the solver deliver the attenuation it was given? |
| `05.alignment_sensitivity.py` | do the correlations depend on the alignment? |
| **`06.physics_factorial.py`** | **what do attenuation and the free surface restore, separately?** |
| **`07.heldout_per_fold.py`** | **how well is the PPV of an area predicted without using that area?** |
| `08.heldout_per_fold_coarse.py` | and on the coarse grids? |
| `09.event_statistics_global.py` | paired comparisons with the event as the unit, global calibration |
| `10.event_statistics_per_fold.py` | the same, calibration per fold |
| `11.near_far_strata.py` | do the conclusions depend on the near/far split? |
| `12.rank_vs_distance.py` | is the modelled ordering better than ordering by distance? |
| `13.frequency.py` | centroid and regulatory frequency against held-out baselines |
| **`14.frequency_per_fold.py`** | **the same, calibration per fold** |
| `15.band_sensitivity.py` | band-limited against broadband peaks |
| `16.robustness_per_fold.py` | leave-one-event-out and other checks of 07 |
| `17.geology_sensitivity.py` | effect of the elevation of the interfaces |
| `18.geometry_control.py` | coarsening split into placement, source width and resolution |
| `19.canonical_ablation.py` | ablation at the calibration shot and at repeated blasts |
| `20.window_and_empirical_law.py` | averaging window at fixed grid; the empirical law written out |
| `21.parity_and_nulls.py` | near-field parity and correlations expected by chance |
| `22.null_correlations_by_event.py` | the same null, per event |
| `23.moment_source_decay.py` | does the error of the moment source change the decay exponents? |
| `24.dataset_sufficiency.py` | do the two multi-hole events, or any event, decide the results? |
| `25.dataset_decay.py` | distance exponents of the field and of both models |
| `26.nearfield_power.py` | what can the few near-field pairs resolve? |
| `27.spectral_centroid.py` | spectral centroid against distance |
| `28.centroid_trend.py` | do the models follow its trend, or only its level? |

Scripts 07, 10, 11, 14 and 16 use the calibration per held-out fold, which is
the main result of the article. 01, 03, 06, 09 and 13 use the global
calibration.
