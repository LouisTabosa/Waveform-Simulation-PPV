#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
01.dataset_metrics.py — the viscoelastic tier against the
field, at corpus scale
============================================================================

This is the central analysis of the reference tier. It applies the SAME
processing chain to two tiers over the same station-event pairs:

  elast  = 1-m elastic reference, clamped-air surface (rec_model.rsf)
  visco  = 1-m viscoelastic, per-lithology Q, true free surface
           (dat_visco_vm1.rsf)

and answers four questions:

  Q1 waveform  does modelling the missing physics recover what an ideal
               spectral correction cannot? (median correlation against
               the field, compared with the in-sample Futterman ceiling)
  Q2 spectrum  does the synthetic spectral centroid come down to the
               field's, and does it track its decay with distance?
  Q3 ranking   does the within-event Spearman correlation of raw
               synthetic peaks against the field rise from the elastic
               level to the empirical law's baseline?
  Q4 scalar    leave-one-area-out scalar PPV (empirical law, elastic
               chain, viscoelastic chain), stratified near/far in
               scaled distance and pooled over the leakage-free areas,
               plus the site-law exponents each tier implies.

The script reads the field data, the 1-m
elastic results and the viscoelastic run directories, and writes only
into its own RESULTS folder. The processing chain is imported rather
than reimplemented, and the elastic tier is re-checked against the
published elastic metrics before anything else runs.

Outputs: RESULTS/data/dataset_metrics.csv (pair x tier)
         RESULTS/data/dataset_metrics.json (summaries)
         RESULTS/figs/dataset_metrics.png
Usage: 0.Environment/run_madagascar.sh \
       "python3 8.Viscoelastic_Analysis/01.dataset_metrics.py"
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
RP.need('visco')
from loao_chain import (  # noqa: E402
    AREAS, AREA_SHORT, fisica, flat_bd, loao, ols, strat_sd, usbm)
from dataset_metrics import (  # noqa: E402
    CHARGE_E2, EVENTOS, EVJSON, OUT_DADOS, QEFJSON, TIERS, coleta, figura,
    pares_do_tier, sanidade, spearman, teste_sinal)


def main():
    os.makedirs(OUT_DADOS, exist_ok=True)
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2

    rows = coleta()
    campos = ['evkey', 'area', 'station', 'serial', 'dist_m', 'tier',
              'lag_s', 'corr', 'scale', 'ppv_field', 'syn_raw',
              'ppv_syn_scaled', 'pvs_field', 'pvs_syn_raw', 'fc_field',
              'fc_syn']
    csv_path = os.path.join(OUT_DADOS, 'dataset_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6e' % v if isinstance(v, float) else v)
                        for k, v in r.items() if k in campos})
    n_par = len({(r['evkey'], r['station']) for r in rows})
    print('✓ %s (%d rows; %d pairs)' % (csv_path, len(rows), n_par))

    out = dict(_comment='Viscoelastic tier at corpus scale: one '
                        'processing chain, two tiers over the same pairs. '
                        'elast = 1-m elastic reference (rec_model); '
                        'visco = dat_visco_vm1 (SLS attenuation under '
                        'the true free surface).',
               n_pares=n_par,
               n_eventos=len({r['evkey'] for r in rows}),
               sanidade_elast=sanidade(rows))

    by = {t: {(r['evkey'], r['station']): r for r in rows
              if r['tier'] == t} for t in TIERS}
    chaves = sorted(set(by['elast']) & set(by['visco']))

    # ---- Q1 waveform -----------------------------------------------
    print('\nQ1 waveform (vertical correlation, standard chain):')
    q1 = {}
    for t in TIERS:
        c = np.array([by[t][k]['corr'] for k in chaves])
        q1[t] = dict(mediana=round(float(np.median(c)), 3),
                     media=round(float(c.mean()), 3),
                     p25=round(float(np.percentile(c, 25)), 3),
                     p75=round(float(np.percentile(c, 75)), 3))
    dif = np.array([by['visco'][k]['corr'] - by['elast'][k]['corr']
                    for k in chaves])
    q1['pareada_visco_menos_elast'] = dict(
        med_delta=round(float(np.median(dif)), 3),
        n_melhor=int((dif > 0).sum()), n=len(dif),
        sinal=teste_sinal([by['visco'][k]['corr'] for k in chaves],
                          [by['elast'][k]['corr'] for k in chaves]))
    rs = json.load(open(QEFJSON))['resumo']['GLOBAL']
    q1['referencia_artigo'] = dict(
        corr_1m=round(rs['corr_1m'], 3),
        corr_1m_futterman_lei=round(rs['corr_1m_qef'], 3),
        corr_1m_futterman_in_sample=round(rs['corr_1m_qef_ins'], 3),
        corr_modelo_medio_L25=round(rs['corr_w25'], 3))
    for t in TIERS:
        print('  %-6s median %.3f (IQR %.3f-%.3f)'
              % (t, q1[t]['mediana'], q1[t]['p25'], q1[t]['p75']))
    print('  paired visco-elast: %+.3f in correlation (better on %d/%d)'
          % (q1['pareada_visco_menos_elast']['med_delta'],
             q1['pareada_visco_menos_elast']['n_melhor'], len(dif)))
    # per event
    q1['por_evento'] = {}
    for ev in EVENTOS:
        ks = [k for k in chaves if k[0] == ev]
        if not ks:
            continue
        me = float(np.median([by['elast'][k]['corr'] for k in ks]))
        mv = float(np.median([by['visco'][k]['corr'] for k in ks]))
        gan = int(sum(by['visco'][k]['corr'] > by['elast'][k]['corr']
                      for k in ks))
        q1['por_evento'][ev] = dict(n=len(ks), elast=round(me, 3),
                                    visco=round(mv, 3), visco_ganha=gan)
    out['q1_waveform'] = q1

    # ---- Q2 spectrum -----------------------------------------------
    print('\nQ2 spectral centroid (Hz):')
    fcf = np.array([by['elast'][k]['fc_field'] for k in chaves])
    q2 = dict(campo_mediana=round(float(np.median(fcf)), 2))
    for t in TIERS:
        fcs = np.array([by[t][k]['fc_syn'] for k in chaves])
        q2[t] = dict(mediana=round(float(np.median(fcs)), 2),
                     vies_med=round(float(np.median(fcs - fcf)), 2),
                     n_acima=int((fcs > fcf).sum()))
        print('  %-6s median fc %.2f Hz | median bias %+.2f Hz '
              '| above the field on %d/%d'
              % (t, q2[t]['mediana'], q2[t]['vies_med'],
                 q2[t]['n_acima'], len(chaves)))
    print('  field  median fc %.2f Hz' % q2['campo_mediana'])
    out['q2_espectro'] = q2

    # ---- Q3 ranking ------------------------------------------------
    print('\nQ3 per-event PPV ranking (Spearman against the field):')
    q3 = {'por_evento': {}}
    acc = {t: [] for t in TIERS}
    acc['usbm'] = []
    acc['pvs_elast'], acc['pvs_visco'] = [], []
    for ev in EVENTOS:
        ks = [k for k in chaves if k[0] == ev]
        if len(ks) < 3:
            continue
        f = np.array([by['elast'][k]['ppv_field'] for k in ks])
        d = np.array([by['elast'][k]['dist_m'] for k in ks])
        r_u = spearman(f, -d)             # USBM: m fixo no evento
        e = dict(n=len(ks), usbm=round(r_u, 3))
        acc['usbm'].append(r_u)
        for t in TIERS:
            s = np.array([by[t][k]['syn_raw'] for k in ks])
            r = spearman(f, s)
            e[t] = round(r, 3)
            acc[t].append(r)
        fp = np.array([by['elast'][k]['pvs_field'] for k in ks])
        for t in TIERS:
            sp = np.array([by[t][k]['pvs_syn_raw'] for k in ks])
            r = spearman(fp, sp)
            e['pvs_' + t] = round(r, 3)
            acc['pvs_' + t].append(r)
        q3['por_evento'][ev] = e
        print('  %-9s n=%d | usbm %+.2f | elast %+.2f | visco %+.2f '
              '| PVS elast %+.2f visco %+.2f'
              % (ev, e['n'], e['usbm'], e['elast'], e['visco'],
                 e['pvs_elast'], e['pvs_visco']))
    for k, v in acc.items():
        q3['mediana_' + k] = round(float(np.median(v)), 3)
        q3['n_pos_' + k] = int(sum(x > 0 for x in v))
    q3['n_eventos'] = len(acc['usbm'])
    ge = sum(1 for ev in q3['por_evento']
             if q3['por_evento'][ev]['visco']
             > q3['por_evento'][ev]['elast'])
    q3['visco_melhor_que_elast'] = ge
    q3['sinal'] = dict(
        visco_vs_elast=teste_sinal(acc['visco'], acc['elast']),
        visco_vs_usbm=teste_sinal(acc['visco'], acc['usbm']),
        pvs_visco_vs_usbm=teste_sinal(acc['pvs_visco'], acc['usbm']))
    print('  sign test: visco>elast %d/%d (p=%s) | visco>usbm %d/%d (p=%s) '
          '| PVS visco>usbm %d/%d (p=%s)'
          % (q3['sinal']['visco_vs_elast']['a_ganha'],
             q3['sinal']['visco_vs_elast']['n_sem_empate'],
             q3['sinal']['visco_vs_elast']['p'],
             q3['sinal']['visco_vs_usbm']['a_ganha'],
             q3['sinal']['visco_vs_usbm']['n_sem_empate'],
             q3['sinal']['visco_vs_usbm']['p'],
             q3['sinal']['pvs_visco_vs_usbm']['a_ganha'],
             q3['sinal']['pvs_visco_vs_usbm']['n_sem_empate'],
             q3['sinal']['pvs_visco_vs_usbm']['p']))
    print('  MEDIANS (n=%d events): usbm %+.2f | elast %+.2f | '
          'visco %+.2f  (visco > elast on %d events)'
          % (q3['n_eventos'], q3['mediana_usbm'], q3['mediana_elast'],
             q3['mediana_visco'], ge))
    print('  PVS: elast %+.2f | visco %+.2f'
          % (q3['mediana_pvs_elast'], q3['mediana_pvs_visco']))
    out['q3_ranking'] = q3

    # ---- Q4 scalar PPV: site law + leave-one-area-out ---------------
    print('\nQ4 held-out scalar PPV (leave one area out):')
    q4 = {}
    pares = {t: pares_do_tier(rows, t, charge) for t in TIERS}
    errs_u = loao(pares['elast'], usbm)
    s_u = strat_sd(errs_u)
    pool_u = np.concatenate([errs_u[a][0][~np.isnan(errs_u[a][0])]
                             for a in AREAS
                             if a != 'E2_2106' and a in errs_u])
    q4['usbm'] = dict(near=s_u['near'], far=s_u['far'],
                      pooled_bd_factor=round(
                          float(10 ** np.median(pool_u)), 2),
                      por_area={AREA_SHORT[a]: round(float(
                          10 ** np.median(errs_u[a][0][
                              ~np.isnan(errs_u[a][0])])), 2)
                          for a in errs_u})
    q4['n_areas'] = {AREA_SHORT[a]: dict(
        teste=sum(1 for p in pares['elast'] if p['area'] == a),
        treino=sum(1 for p in pares['elast'] if p['area'] != a))
        for a in AREAS}
    flat_u = flat_bd(errs_u)
    print('  usbm   near x%.2f (n=%d) | far x%.2f (n=%d) | pooled B-D '
          'x%.2f' % (s_u['near']['factor'], s_u['near']['n'],
                     s_u['far']['factor'], s_u['far']['n'],
                     q4['usbm']['pooled_bd_factor']))
    flats = {}
    for t in TIERS:
        p = pares[t]
        X = np.column_stack([np.ones(len(p)),
                             [np.log(q['d']) for q in p],
                             [np.log(q['m']) for q in p]])
        beta = ols(X, np.log([q['scale'] for q in p]))
        errs = loao(p, fisica(p))
        s = strat_sd(errs)
        pool = np.concatenate([errs[a][0][~np.isnan(errs[a][0])]
                               for a in AREAS
                               if a != 'E2_2106' and a in errs])
        flats[t] = flat_bd(errs)
        q4[t] = dict(n=len(p),
                     lei_sitio=dict(a=round(float(beta[0]), 3),
                                    b=round(float(beta[1]), 3),
                                    c=round(float(beta[2]), 3)),
                     near=s['near'], far=s['far'],
                     pooled_bd_factor=round(
                         float(10 ** np.median(pool)), 2),
                     por_area={AREA_SHORT[a]: round(float(
                         10 ** np.median(errs[a][0][
                             ~np.isnan(errs[a][0])])), 2)
                         for a in errs})
        print('  %-6s law b=%+.2f c=%+.2f | near x%.2f (n=%d) | far '
              'x%.2f (n=%d) | pooled B–D x%.2f'
              % (t, beta[1], beta[2], s['near']['factor'],
                 s['near']['n'], s['far']['factor'], s['far']['n'],
                 q4[t]['pooled_bd_factor']))
        print('         signed bias (dex): near %+.3f (above on '
              '%d%%) | far %+.3f (above on %d%%)'
              % (s['near']['med_signed'],
                 int(100 * s['near']['frac_over']),
                 s['far']['med_signed'],
                 int(100 * s['far']['frac_over'])))
    # paired visco minus elast on the same B-D pairs
    comuns = sorted(set(flats['elast']) & set(flats['visco']))
    q4['pareada_visco_menos_elast'] = {}
    for tag, cond in (('near_sd', lambda d, m: d / np.sqrt(m) < 10),
                      ('far_sd', lambda d, m: d / np.sqrt(m) >= 10)):
        dd = np.array([flats['visco'][k][0] - flats['elast'][k][0]
                       for k in comuns
                       if cond(flats['elast'][k][1],
                               flats['elast'][k][2])])
        q4['pareada_visco_menos_elast'][tag] = dict(
            med_dex=round(float(np.median(dd)), 3),
            factor=round(float(10 ** np.median(dd)), 2),
            n=int(len(dd)), n_melhor=int((dd < 0).sum()))
        print('  paired visco-elast %s: %+.3f dex (x%.2f); visco '
              'better on %d/%d'
              % (tag, q4['pareada_visco_menos_elast'][tag]['med_dex'],
                 q4['pareada_visco_menos_elast'][tag]['factor'],
                 q4['pareada_visco_menos_elast'][tag]['n_melhor'],
                 len(dd)))
    # paired sign test over B-D (smaller error wins)
    q4['sinal_bd'] = dict(
        elast_pior_que_visco=teste_sinal(
            [flats['elast'][k][0] for k in comuns],
            [flats['visco'][k][0] for k in comuns]),
        visco_pior_que_usbm=teste_sinal(
            [flats['visco'][k][0] for k in comuns],
            [flat_u[k][0] for k in comuns]))
    print('  sign test B-D: elast worse than visco on %d/%d (p=%s) | visco '
          'worse than usbm on %d/%d (p=%s)'
          % (q4['sinal_bd']['elast_pior_que_visco']['a_ganha'],
             q4['sinal_bd']['elast_pior_que_visco']['n_sem_empate'],
             q4['sinal_bd']['elast_pior_que_visco']['p'],
             q4['sinal_bd']['visco_pior_que_usbm']['a_ganha'],
             q4['sinal_bd']['visco_pior_que_usbm']['n_sem_empate'],
             q4['sinal_bd']['visco_pior_que_usbm']['p']))
    out['q4_ppv_loao'] = q4

    figura(out, by, chaves, os.path.join(RP.ANALYSIS_FIGS, 'dataset_metrics.png'))

    pj = os.path.join(OUT_DADOS, 'dataset_metrics.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('\n✓ %s' % pj)


if __name__ == '__main__':
    main()
