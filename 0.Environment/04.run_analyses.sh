#!/usr/bin/env bash
# ============================================================================
# 04.run_analyses.sh — every analysis of the article, in order
#
# Usage: bash 0.Environment/04.run_analyses.sh tables|all [text in the path]
#
#   tables  the analyses that need only the files committed to git: no
#           results pack, no model, no simulation (~3 min)
#   all     the whole list (~25 min). Needs the results pack
#           (03.unpack_results.sh) and, for a few scripts marked M below, the
#           1-m models (2.Build_Models, 01 and 02, 2 min)
#
#   With a text, only the scripts whose path contains it, for example:
#       bash 0.Environment/04.run_analyses.sh all heldout_per_fold
#
# Each script overwrites its own output under RESULTS/. Afterwards,
#   python3 0.Environment/05.check_results.py
# compares everything with the reference outputs. Nothing here simulates.
# Logs: 0.Environment/logs/.
#
# The residual learner needs scikit-learn and xgboost, which are not in the
# container: install 0.Environment/requirements_learners.txt in any Python
# and point to it with LEARNER_PYTHON=/path/to/python (default: python3). If
# the packages are missing the script is skipped and its shipped output is
# used by the ones that follow.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-}"; ONLY="${2:-}"
case "$MODE" in tables|all) ;; *) sed -n '2,27p' "$0"; exit 1 ;; esac
LEARNER_PYTHON="${LEARNER_PYTHON:-python3}"
LOGS=0.Environment/logs; mkdir -p "$LOGS"

# T = tables only; P = results pack; M = pack (or inputs) and models
LIST=(
    "T 1.Data/01.audit_mirroring.py"
    "T 1.Data/02.extract_signature.py"
    "T 1.Data/03.make_events_json.py"
    "T 1.Data/04.extract_batch_segments.py"
    "T 1.Data/05.campaign_bbox.py"
    "T 1.Data/06.diagnose_untabulated_sequence.py"
    "M 2.Build_Models/05.datum_by_area.py"
    "T 3.Source_STF/01.fit_wavelet.py"
    "P 3.Source_STF/03.stf_deconvolution.py"
    "P 3.Source_STF/04.make_wav_nt15001.py"
    "P 5.Elastic_Analysis/01.compare_signature.py 20hz=2_ricker20 f0fit=2_f0fit liso15=../baseline_1m/2"
    "P 5.Elastic_Analysis/02.compare_batch.py"
    "T 5.Elastic_Analysis/03.charge_vs_amplitude.py"
    "T 5.Elastic_Analysis/04.distance_vs_amplitude.py"
    "P 5.Elastic_Analysis/05.multires_analysis.py"
    "T 5.Elastic_Analysis/06.stf_transfer.py"
    "T 5.Elastic_Analysis/07.qef_filter.py"
    "P 5.Elastic_Analysis/08.stf_trunc.py"
    "P 5.Elastic_Analysis/09.wl_sens_stf.py"
    "P 5.Elastic_Analysis/10.sens_analysis.py"
    "T 5.Elastic_Analysis/11.heldout_baseline.py"
    "P 5.Elastic_Analysis/12.coda_test.py"
    "P 5.Elastic_Analysis/14.fc_futterman.py"
    "P 6.Solver_Verification/06.benchmark_errors.py"
    "T 6.Solver_Verification/07.error_vs_distance.py"
    "P 6.Solver_Verification/08.moment_source.py"
    "T 7.Viscoelastic_Simulations/01.futterman_ceiling.py"
    "M 7.Viscoelastic_Simulations/02.calibrate_alpha.py"
    "T 7.Viscoelastic_Simulations/03.calibrate_alpha_per_fold.py"
    "T 7.Viscoelastic_Simulations/04.bootstrap_alpha.py"
    "P 8.Viscoelastic_Analysis/01.dataset_metrics.py"
    "T 8.Viscoelastic_Analysis/02.residual_learner.py"
    "P 8.Viscoelastic_Analysis/03.resolution_factorial.py"
    "P 8.Viscoelastic_Analysis/04.delivered_tstar.py"
    "P 8.Viscoelastic_Analysis/05.alignment_sensitivity.py"
    "P 8.Viscoelastic_Analysis/06.physics_factorial.py"
    "P 8.Viscoelastic_Analysis/07.heldout_per_fold.py"
    "P 8.Viscoelastic_Analysis/08.heldout_per_fold_coarse.py"
    "T 8.Viscoelastic_Analysis/09.event_statistics_global.py"
    "P 8.Viscoelastic_Analysis/10.event_statistics_per_fold.py"
    "P 8.Viscoelastic_Analysis/11.near_far_strata.py"
    "T 8.Viscoelastic_Analysis/12.rank_vs_distance.py"
    "P 8.Viscoelastic_Analysis/13.frequency.py"
    "P 8.Viscoelastic_Analysis/14.frequency_per_fold.py"
    "P 8.Viscoelastic_Analysis/15.band_sensitivity.py"
    "P 8.Viscoelastic_Analysis/16.robustness_per_fold.py"
    "P 8.Viscoelastic_Analysis/17.geology_sensitivity.py"
    "P 8.Viscoelastic_Analysis/18.geometry_control.py"
    "P 8.Viscoelastic_Analysis/19.canonical_ablation.py"
    "T 8.Viscoelastic_Analysis/20.window_and_empirical_law.py"
    "P 8.Viscoelastic_Analysis/21.parity_and_nulls.py"
    "P 8.Viscoelastic_Analysis/22.null_correlations_by_event.py"
    "T 8.Viscoelastic_Analysis/23.moment_source_decay.py"
    "T 8.Viscoelastic_Analysis/24.dataset_sufficiency.py"
    "T 8.Viscoelastic_Analysis/25.dataset_decay.py"
    "T 8.Viscoelastic_Analysis/26.nearfield_power.py"
    "T 8.Viscoelastic_Analysis/27.spectral_centroid.py"
    "T 8.Viscoelastic_Analysis/28.centroid_trend.py"
    "M 9.Pilot_Studies/05.select_section.py"
    "P 9.Pilot_Studies/09.analyze_section25d.py"
    "P 9.Pilot_Studies/10.compare_dx.py"
    "P 9.Pilot_Studies/11.q_sr_vs_cfs.py"
    "P 9.Pilot_Studies/12.ratio_vs_futterman.py"
    "P 9.Pilot_Studies/13.stf_local.py"
    "P 9.Pilot_Studies/14.phase_dependent_cef.py"
    "P 9.Pilot_Studies/17.analyze_reference_event.py"
    "P 9.Pilot_Studies/18.figures_reference_event.py"
    "M 9.Pilot_Studies/19.feasibility_screening.py"
    "P 9.Pilot_Studies/20.stf_visco_signature.py"
    "P 9.Pilot_Studies/21.five_event_panel.py"
    "P 9.Pilot_Studies/22.multires_visco.py"
    "P 9.Pilot_Studies/23.surface_imprint.py"
    "P 9.Pilot_Studies/24.single_event_2x2.py"
    "P 9.Pilot_Studies/25.field_ppv.py"
    "T 9.Pilot_Studies/26.loao_four_events.py"
    "P 9.Pilot_Studies/28.source_footprint.py"
)

ok=0; failed=0
for item in "${LIST[@]}"; do
    need="${item%% *}"; cmd="${item#* }"; script="${cmd%% *}"
    [ "$MODE" = tables ] && [ "$need" != T ] && continue
    [[ -n "$ONLY" && "$script" != *"$ONLY"* ]] && continue
    log="$LOGS/$(basename "$script" .py).log"
    t0=$SECONDS
    if [[ "$script" == *residual_learner.py ]]; then
        if ! "$LEARNER_PYTHON" -c 'import sklearn, xgboost' 2>/dev/null; then
            echo "skipped   $script (scikit-learn/xgboost not found)"
            continue
        fi
        "$LEARNER_PYTHON" $cmd > "$log" 2>&1
    else
        bash 0.Environment/run_madagascar.sh --pip-openpyxl "python3 $cmd" \
            < /dev/null > "$log" 2>&1
    fi
    if [ $? -eq 0 ]; then
        ok=$((ok + 1)); echo "ok        $script ($((SECONDS - t0)) s)"
    else
        failed=$((failed + 1)); echo "FAILED    $script (see $log)"
    fi
done
echo "$ok done, $failed failed. Compare with: python3 0.Environment/05.check_results.py"
[ "$failed" -eq 0 ]
