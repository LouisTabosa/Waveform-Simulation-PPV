#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
03.resolution_factorial.py — the window/grid factorial at
corpus scale, screening tier against reference tier
============================================================================

Factorial of averaging windows and grid spacings, over every event, with
the elastic (screening) and the viscoelastic (reference) tiers side by
side. It answers four questions:

  F1 field     how much of the reference tier's advantage survives
               coarsening? Standard chain per cell and tier: correlation
               against the field, spectral centroid, PPV and ranking.
  F2 guideline correlation of each configuration against the 1-m
               reference OF ITS OWN TIER, plus the apparent t* and the
               centroid shift.
  F3 scalar    leave-one-area-out scalar PPV per configuration and
               tier, pooled over the leakage-free areas: does the gain
               measured at 1 m depend on the grid?
  F4 spectrum  the coarse VISCOELASTIC centroid series: level, trend
               and per-pair error.

SANITY: the elastic tier of every configuration, recomputed here, must
reproduce the published elastic metrics pair by pair.

The script reads the field data, the
coarse elastic results and the viscoelastic run directories, and writes
only into its own RESULTS folder.

Outputs: RESULTS/data/resolution_factorial_metrics.csv
         RESULTS/data/resolution_factorial.json
         RESULTS/figs/resolution_factorial.png
Usage: 0.Environment/run_madagascar.sh \
       "python3 8.Viscoelastic_Analysis/03.resolution_factorial.py"
============================================================================
"""
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('multires', 'visco')
from dataset_metrics import teste_sinal, CHARGE_E2  # noqa: E402
from resolution_factorial import (  # noqa: E402
    CONFIGS, CORPUS_1M, EVJSON, OUT_DADOS, TIERS, coleta, figura,
    guideline_por_evento, resumo_config, sanidade)


def main():
    os.makedirs(OUT_DADOS, exist_ok=True)
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2

    rows, walls = coleta()
    campos = ['evkey', 'area', 'config', 'station', 'serial', 'dist_m',
              'tier', 'lag_s', 'corr', 'scale', 'ppv_field', 'syn_raw',
              'ppv_syn_scaled', 'pvs_field', 'pvs_syn_raw', 'fc_field',
              'fc_syn', 'corr_vs1m', 'atraso_ms', 'dfc_vs1m_hz',
              'tstar_app_ms', 'ppv_ratio_raw']
    csv_path = os.path.join(OUT_DADOS, 'resolution_factorial_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6e' % v if isinstance(v, float) else v)
                        for k, v in r.items() if k in campos})
    print('✓ %s (%d rows)' % (csv_path, len(rows)))

    out = dict(_comment='Window/grid factorial at corpus scale '
                        '(14 events x 6 configurations, two tiers). '
                        'The elastic tier is recomputed with the standard '
                        'chain and checked against the published '
                        'elastic metrics; the viscoelastic tier is '
                        'dat_visco_vm1. Robustness = correlation '
                        'against the 1-m reference of the same tier.',
               sanidade_elast=sanidade(rows))

    res = resumo_config(rows, charge)

    # 1-m reference values, for the dashed lines and the summary
    c1 = json.load(open(CORPUS_1M))
    ref1m = dict(corr_elast=c1['q1_waveform']['elast']['mediana'],
                 corr_visco=c1['q1_waveform']['visco']['mediana'],
                 rank_elast=c1['q3_ranking']['mediana_elast'],
                 rank_visco=c1['q3_ranking']['mediana_visco'],
                 rank_usbm=c1['q3_ranking']['mediana_usbm'],
                 loao_elast=c1['q4_ppv_loao']['elast'][
                     'pooled_bd_factor'],
                 loao_visco=c1['q4_ppv_loao']['visco'][
                     'pooled_bd_factor'],
                 loao_usbm=c1['q4_ppv_loao']['usbm'][
                     'pooled_bd_factor'])
    out['referencia_1m'] = ref1m

    print('\naggregate per configuration (medians):')
    print('%-9s %5s | %-28s | %-13s | %-13s | %-11s | %s'
          % ('config', 'tier', 'corr_campo  fc_vies  fc_pearson',
             'rank (n_ev)', 'LOAO B-D', 'corr_vs1m', 't*app dfc'))
    for cfg in CONFIGS:
        for tier in TIERS:
            r = res[cfg][tier]
            print('%-9s %5s |   %.3f     %+5.2f     %+.3f      | '
                  '%+.2f (%d)    | x%-5.2f       |   %.3f     | '
                  '%s ms %+.2f Hz'
                  % (cfg, tier, r['corr_campo_med'], r['fc_vies_med'],
                     r['fc_pearson_campo'], r['ranking_med'],
                     r['ranking_n_ev'], r['loao_pooled_bd'],
                     r['robustez_corr_vs1m_med'], r['tstar_app_ms_med'],
                     r['dfc_vs1m_hz_med']))

    # paired sign tests (visco vs elast, per configuration)
    print('\npaired tests per configuration:')
    for cfg in CONFIGS:
        fe = res[cfg]['elast'].pop('_flats')
        fv = res[cfg]['visco'].pop('_flats')
        comuns = sorted(set(fe) & set(fv))
        sin_bd = teste_sinal([fe[k][0] for k in comuns],
                             [fv[k][0] for k in comuns])
        sin_rk = teste_sinal(res[cfg]['visco'].pop('_rk'),
                             res[cfg]['elast'].pop('_rk'))
        res[cfg]['sinal'] = dict(elast_pior_bd=sin_bd,
                                 visco_rk_maior=sin_rk)
        print('  %-9s | B-D: elast worse on %d/%d (p=%s) | ranking: '
              'visco higher on %d/%d (p=%s)'
              % (cfg, sin_bd['a_ganha'], sin_bd['n_sem_empate'],
                 sin_bd['p'], sin_rk['a_ganha'],
                 sin_rk['n_sem_empate'], sin_rk['p']))
    out['por_config'] = res

    out['walls_visco_s'] = {c: round(float(np.median(v)), 0)
                            for c, v in walls.items()}
    print('\nviscoelastic wall time per config (median, s):',
          out['walls_visco_s'])

    gl = guideline_por_evento(rows)
    out['guideline_robustez_visco_por_evento'] = gl
    print('\nguideline (viscoelastic robustness per event):')
    print('  %-9s ' % 'event' + ' '.join('%8s' % c for c in CONFIGS))
    for ev, d in gl.items():
        print('  %-9s ' % ev + ' '.join(
            '%8s' % ('%.3f' % d[c] if c in d else '-')
            for c in CONFIGS))

    figura(res, ref1m, os.path.join(RP.ANALYSIS_FIGS, 'resolution_factorial.png'))

    pj = os.path.join(OUT_DADOS, 'resolution_factorial.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('\n✓ %s' % pj)


if __name__ == '__main__':
    main()
