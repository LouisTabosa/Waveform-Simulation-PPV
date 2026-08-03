#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_corpus_factorial.py — Stage 5: the window/grid factorial at
corpus scale, screening tier against reference tier
============================================================================

The paper's resolution guideline comes from a factorial of averaging
windows and grid spacings run in the elastic screening tier. This
script re-runs that same factorial comparison with the viscoelastic
reference tier alongside it, over every event rather than over the four
anchors, and answers four questions:

  F1 field     how much of the reference tier's advantage survives
               coarsening? Frozen chain per cell and tier: correlation
               against the field, spectral centroid, PPV and ranking.
  F2 guideline correlation of each configuration against the 1-m
               reference OF ITS OWN TIER, plus the apparent t* and the
               centroid shift. This is the 10-25 m guideline tested on
               every event instead of on four.
  F3 scalar    leave-one-area-out scalar PPV per configuration and
               tier, pooled over the leakage-free areas: does the gain
               measured at 1 m depend on the grid?
  F4 spectrum  the coarse VISCOELASTIC centroid series: level, trend
               and per-pair error, which the elastic-only version of
               the figure could not show.

SANITY: the elastic tier of every configuration, recomputed here, must
reproduce the published elastic metrics pair by pair.

Nothing upstream is modified: the script reads the field data, the
coarse elastic results and the viscoelastic run directories, and writes
only into its own RESULTS folder.

Outputs: RESULTS/stage5/data/corpus_factorial_metrics.csv
         RESULTS/stage5/data/corpus_factorial.json
         RESULTS/stage5/figs/corpus_factorial.png
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_corpus_factorial.py"
============================================================================
"""
import csv
import json
import os
import re
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, os.path.join(VE, 'stage4'))
sys.path.insert(0, VF)
sys.path.insert(0, VE)
sys.path.insert(0, SCRIPT_DIR)
from stage0_futterman_loao import (                           # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, fisica, flat_bd, loao, read_rsf,
    load_field_for, strat_sd, usbm)
from analyze_corpus_visco import (                            # noqa: E402
    metricas_par, spearman, teste_sinal, EVENTOS, CHARGE_E2)
from multires_analysis import velocity_3c, centroid            # noqa: E402
from analyze_multires_visco import corr_lag, par_estacoes     # noqa: E402
from qshift import tstar_sr                                   # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
METRICS_ART = os.path.join(VF, 'RESULTS', 'data', 'metrics_batch.csv')
SEL_SECAO = os.path.join(VE, 'RESULTS', 'stage2', 'data',
                         'section_selection.json')
CORPUS_1M = os.path.join(E5, 'data', 'corpus_visco.json')
OUT_DADOS = os.path.join(E5, 'data')

# display order: decimation, then averages at dx=10, then coarser acompanha L
CONFIGS = ('D10', 'L10dx10', 'L25dx10', 'L50dx10', 'L25dx25', 'L50dx50')
TIERS = ('elast', 'visco')
DT = 1e-4


def acha(recs, x, y, tol):
    return next((r for r in recs if abs(r['x_m'] - x) < tol
                 and abs(r['y_m'] - y) < tol), None)


def coleta():
    """rows: one line per (event, configuration, station, tier)."""
    ev_cfg = json.load(open(EVJSON))
    sel_nomes = [e['nome'] for e in json.load(open(
        SEL_SECAO))['escolha']['estacoes']]
    rows, faltantes, walls = [], [], {}
    fs = 1.0 / DT
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        loc_fino = os.path.join(E3, 'runs', ev)
        par3_fino = json.load(open(os.path.join(loc_fino,
                                                'par3d.json')))
        art = os.path.join(LOTE, par3_fino.get('run_artigo', ev))
        rec_fino_e, dt_fe = read_rsf(os.path.join(art, 'rec_model.rsf'))
        geo_fino = json.load(open(os.path.join(
            art, 'geometry_effective.json')))['receivers']
        rec_fino_v, _ = read_rsf(os.path.join(loc_fino,
                                              'dat_visco_vm1.rsf'))
        serial_de = {}
        for rb in geo_fino:
            for s, fd in field.items():
                if (abs(rb['x_m'] - fd['xm']) < 1.0
                        and abs(rb['y_m'] - fd['ym']) < 1.0):
                    serial_de[rb['idx']] = s
        for cfg in CONFIGS:
            name = '%s__%s' % (ev, cfg)
            ref_g = os.path.join(MRES, name)
            run_g = os.path.join(E3, 'runs', name)
            if not (os.path.exists(os.path.join(ref_g, 'rec_model.rsf'))
                    and os.path.exists(os.path.join(
                        run_g, 'dat_visco_vm1.rsf'))):
                faltantes.append(name)
                continue
            rec_gro_e, dt_ge = read_rsf(os.path.join(ref_g,
                                                     'rec_model.rsf'))
            geo_g = json.load(open(os.path.join(
                ref_g, 'geometry_effective.json')))
            rec_gro_v, _ = read_rsf(os.path.join(run_g,
                                                 'dat_visco_vm1.rsf'))
            par3_g = json.load(open(os.path.join(run_g, 'par3d.json')))
            lg = os.path.join(run_g, 'log_stage3.txt')
            mm = re.findall(r'/dat_visco_vm1\] CONCLU.DO em (\d+) s',
                            open(lg, errors='ignore').read()) \
                if os.path.exists(lg) else []
            walls.setdefault(cfg, []).append(float(mm[-1])) \
                if mm else None
            for rb, rc in par_estacoes(geo_fino, geo_g['receivers']):
                serial = serial_de.get(rb['idx'])
                jg = next((j for j, r in
                           enumerate(par3_g['receptores'])
                           if abs(r['x_m'] - rc['x_m']) < 0.011
                           and abs(r['y_m'] - rc['y_m']) < 0.011), None)
                if ev == '2023_F8':
                    jf = (sel_nomes.index(serial)
                          if serial in sel_nomes else None)
                else:
                    jf = rb['idx']
                base = dict(evkey=ev, area=AREA_SHORT[AREA_OF_EV[ev]],
                            config=cfg, station='R%02d' % rc['idx'],
                            serial=serial or '',
                            dist_m=round(rc['dist3d_m'], 1))
                # robustness against the 1-m reference of the same tier
                rob = {}
                vb = velocity_3c(rec_fino_e, dt_fe, rb['idx'])
                vc = velocity_3c(rec_gro_e, dt_fe, rc['idx'])
                c, krel = corr_lag(vb[0], vc[0], fs)
                ts = tstar_sr(vb[0], vc[0], fs)
                rob['elast'] = dict(
                    corr_vs1m=round(c, 3),
                    atraso_ms=round(1000.0 * krel / fs, 1),
                    dfc_vs1m_hz=round(centroid(vc[0], fs)
                                      - centroid(vb[0], fs), 2),
                    tstar_app_ms=round(1000.0 * ts, 2)
                    if ts is not None else None,
                    ppv_ratio_raw=round(float(
                        np.abs(vc[0]).max()
                        / (np.abs(vb[0]).max() + 1e-30)), 4))
                if jf is not None and jg is not None:
                    vbv = velocity_3c(rec_fino_v, DT, jf)
                    vcv = velocity_3c(rec_gro_v, DT, jg)
                    c, krel = corr_lag(vbv[0], vcv[0], fs)
                    ts = tstar_sr(vbv[0], vcv[0], fs)
                    rob['visco'] = dict(
                        corr_vs1m=round(c, 3),
                        atraso_ms=round(1000.0 * krel / fs, 1),
                        dfc_vs1m_hz=round(centroid(vcv[0], fs)
                                          - centroid(vbv[0], fs), 2),
                        tstar_app_ms=round(1000.0 * ts, 2)
                        if ts is not None else None,
                        ppv_ratio_raw=round(float(
                            np.abs(vcv[0]).max()
                            / (np.abs(vbv[0]).max() + 1e-30)), 4))
                # frozen chain against the field
                frozen = {}
                if serial is not None:
                    fd = field[serial]
                    m = metricas_par(rec_gro_e, dt_ge, geo_g, fd, rc)
                    if m:
                        frozen['elast'] = m
                    if jg is not None:
                        m = metricas_par(rec_gro_v, DT, geo_g, fd,
                                         dict(rc, idx=jg))
                        if m:
                            frozen['visco'] = m
                for tier in TIERS:
                    if tier not in rob and tier not in frozen:
                        continue
                    r = dict(base, tier=tier)
                    r.update(rob.get(tier, {}))
                    r.update(frozen.get(tier, {}))
                    rows.append(r)
        n_par = len({r['station'] for r in rows
                     if r['evkey'] == ev and r.get('corr') is not None})
        print('%s ok (%d stations with field; %d rows so far)'
              % (ev, n_par, len(rows)))
    if faltantes:
        print('!! missing cells:', ', '.join(faltantes))
    return rows, walls


def sanidade(rows):
    """the elastic tier recomputed per configuration must reproduce
    the published elastic metrics."""
    art = {}
    for r in csv.DictReader(open(METRICS_ART)):
        if r['comp'] == 'V' and r['config'] in CONFIGS:
            art[(r['evkey'], r['config'], r['serial'])] = (
                float(r['corr']), float(r['scale']))
    dc, ds, n = [], [], 0
    for r in rows:
        if r['tier'] != 'elast' or r.get('corr') is None:
            continue
        a0 = art.get((r['evkey'], r['config'], r['serial']))
        if a0 is None:
            continue
        dc.append(abs(r['corr'] - a0[0]))
        ds.append(abs(r['scale'] / a0[1] - 1.0))
        n += 1
    out = dict(n=n, max_dcorr=round(float(max(dc)), 4),
               max_dscale_rel=round(float(max(ds)), 4),
               ok=bool(max(dc) <= 5e-3 and max(ds) <= 5e-3))
    print('sanity, elastic vs published metrics (6 configs): n=%d  '
          'max|dcorr|=%.4f  max|dscale/scale|=%.4f  %s'
          % (n, out['max_dcorr'], out['max_dscale_rel'],
             'OK' if out['ok'] else '!! DIVERGE'))
    return out


def resumo_config(rows, charge):
    """aggregates per configuration and tier: correlation, ranking,
    held-out scalar PPV and centroid."""
    by = {}
    for r in rows:
        by.setdefault((r['config'], r['tier']), []).append(r)
    out = {}
    for cfg in CONFIGS:
        out[cfg] = {}
        for tier in TIERS:
            rr = by.get((cfg, tier), [])
            cc = [r['corr'] for r in rr if r.get('corr') is not None]
            fcs = [r['fc_syn'] for r in rr if r.get('fc_syn') is not None]
            fcf = [r['fc_field'] for r in rr
                   if r.get('fc_syn') is not None]
            rob = [r['corr_vs1m'] for r in rr
                   if r.get('corr_vs1m') is not None]
            tsa = [r['tstar_app_ms'] for r in rr
                   if r.get('tstar_app_ms') is not None]
            dfc = [r['dfc_vs1m_hz'] for r in rr
                   if r.get('dfc_vs1m_hz') is not None]
            # per-event ranking (events with at least 3 field stations)
            rk, rk_ub = [], []
            for ev in EVENTOS:
                ks = [r for r in rr if r['evkey'] == ev
                      and r.get('syn_raw') is not None]
                if len(ks) < 3:
                    continue
                f = np.array([k['ppv_field'] for k in ks])
                rk.append(spearman(f, [k['syn_raw'] for k in ks]))
                rk_ub.append(spearman(f, [-k['dist_m'] for k in ks]))
            # leave-one-area-out of the site law (pooled over B-D)
            pares = [dict(ev=r['evkey'], area=AREA_OF_EV[r['evkey']],
                          st=r['station'], d=float(r['dist_m']),
                          m=float(charge[r['evkey']]),
                          ppv=float(r['ppv_field']),
                          syn_raw=float(r['syn_raw']),
                          scale=float(r['scale']))
                     for r in rr if r.get('scale') is not None
                     and charge.get(r['evkey']) is not None]
            errs = loao(pares, fisica(pares))
            s = strat_sd(errs)
            pool = np.concatenate([errs[a][0][~np.isnan(errs[a][0])]
                                   for a in AREAS
                                   if a != 'E2_2106' and a in errs])
            errs_u = loao(pares, usbm)
            pool_u = np.concatenate(
                [errs_u[a][0][~np.isnan(errs_u[a][0])]
                 for a in AREAS if a != 'E2_2106' and a in errs_u])
            # centroid trend against the field (per pair)
            # erro de PPV re-ancorado in situ (receita do artigo):
            # A = median ratio per event; error = |normalised - 1|
            errs_n = []
            for ev in EVENTOS:
                rr_ev = [r['ppv_ratio_raw'] for r in rr
                         if r['evkey'] == ev
                         and r.get('ppv_ratio_raw') is not None]
                if len(rr_ev) < 2:
                    continue
                A = float(np.median(rr_ev))
                errs_n += [abs(x / A - 1.0) for x in rr_ev]
            fq = np.array(fcf)
            fy = np.array(fcs)
            out[cfg][tier] = dict(
                erro_ppv_norm_pct_med=round(
                    100.0 * float(np.median(errs_n)), 1),
                n_pares=len(cc),
                corr_campo_med=round(float(np.median(cc)), 3),
                fc_syn_med=round(float(np.median(fcs)), 2),
                fc_vies_med=round(float(np.median(fy - fq)), 2),
                fc_pearson_campo=round(float(
                    np.corrcoef(fy, fq)[0, 1]), 3),
                fc_err_med=round(float(np.median(np.abs(fy - fq))), 2),
                ranking_med=round(float(np.median(rk)), 3),
                ranking_n_ev=len(rk),
                ranking_usbm_med=round(float(np.median(rk_ub)), 3),
                loao_pooled_bd=round(float(10 ** np.median(pool)), 2),
                loao_near=s['near'], loao_far=s['far'],
                loao_usbm_bd=round(float(10 ** np.median(pool_u)), 2),
                robustez_corr_vs1m_med=round(float(np.median(rob)), 3),
                tstar_app_ms_med=round(float(np.median(tsa)), 1),
                dfc_vs1m_hz_med=round(float(np.median(dfc)), 2),
                _flats=flat_bd(errs), _rk=rk)
    return out


def guideline_por_evento(rows):
    """viscoelastic robustness: median correlation against the 1-m
    reference, per event and configuration."""
    out = {}
    for ev in EVENTOS:
        out[ev] = {}
        for cfg in CONFIGS:
            v = [r['corr_vs1m'] for r in rows
                 if r['evkey'] == ev and r['config'] == cfg
                 and r['tier'] == 'visco'
                 and r.get('corr_vs1m') is not None]
            if v:
                out[ev][cfg] = round(float(np.median(v)), 3)
    return out


def figura(res, ref1m, png):
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.8))
    x = np.arange(len(CONFIGS))
    cores = dict(elast='tab:red', visco='tab:blue')
    rot = [c.replace('dx', '/dx') for c in CONFIGS]

    def barras(a, chave, titulo, ylab, refs=None, linhas=None):
        for i, tier in enumerate(TIERS):
            v = [res[c][tier][chave] for c in CONFIGS]
            a.bar(x + (i - 0.5) * 0.38, v, 0.36, color=cores[tier],
                  label='elastic' if tier == 'elast' else
                  'viscoelastic')
            for xi, vi in zip(x + (i - 0.5) * 0.38, v):
                a.annotate('%.2f' % vi, (xi, vi), ha='center',
                           va='bottom', fontsize=7)
        if refs:
            for tier, v, ls in refs:
                a.axhline(v, color=cores[tier], ls=ls, lw=1.2)
        if linhas:
            for v, lab in linhas:
                a.axhline(v, color='k', ls=':', lw=1.2)
                a.annotate(lab, (0.99, v), xycoords=('axes fraction',
                                                     'data'),
                           ha='right', va='bottom', fontsize=7.5)
        a.set_xticks(x)
        a.set_xticklabels(rot, rotation=30, fontsize=8)
        a.set_ylabel(ylab, fontsize=9)
        a.set_title(titulo, fontsize=10)
        a.grid(alpha=0.3, axis='y')

    a = ax[0, 0]
    barras(a, 'corr_campo_med',
           '(a) Field-waveform correlation by config (median, %d '
           'pairs)' % res[CONFIGS[0]]['visco']['n_pares'],
           'median corr vs field (V, frozen chain)',
           refs=[('elast', ref1m['corr_elast'], '--'),
                 ('visco', ref1m['corr_visco'], '--')])
    a.annotate('dashed: 1 m tiers (%.2f / %.2f)'
               % (ref1m['corr_elast'], ref1m['corr_visco']),
               (0.02, 0.96), xycoords='axes fraction', fontsize=8,
               va='top')
    a.legend(fontsize=8, loc='lower right')

    barras(ax[0, 1], 'robustez_corr_vs1m_med',
           '(b) Robustness to coarsening: corr vs own 1 m tier',
           'median corr vs 1 m reference (V)')

    barras(ax[1, 0], 'ranking_med',
           '(c) Per-event PPV ranking (median Spearman, %d events)'
           % res[CONFIGS[0]]['visco']['ranking_n_ev'],
           'median per-event Spearman',
           refs=[('elast', ref1m['rank_elast'], '--'),
                 ('visco', ref1m['rank_visco'], '--')],
           linhas=[(ref1m['rank_usbm'], 'empirical law %.2f'
                    % ref1m['rank_usbm'])])

    barras(ax[1, 1], 'loao_pooled_bd',
           '(d) Held-out scalar PPV, pooled areas B–D (LOAO)',
           'median error factor (×)',
           refs=[('elast', ref1m['loao_elast'], '--'),
                 ('visco', ref1m['loao_visco'], '--')],
           linhas=[(ref1m['loao_usbm'], 'empirical law ×%.2f'
                    % ref1m['loao_usbm'])])

    fig.suptitle('Window/grid factorial at corpus scale: 14 events '
                 '× 6 configs, elastic vs viscoelastic tier',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=150)
    print('✓ %s' % png)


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
    csv_path = os.path.join(OUT_DADOS, 'corpus_factorial_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items() if k in campos})
    print('✓ %s (%d rows)' % (csv_path, len(rows)))

    out = dict(_comment='Window/grid factorial at corpus scale '
                        '(14 events x 6 configurations, two tiers). '
                        'The elastic tier is recomputed with the frozen '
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

    figura(res, ref1m, os.path.join(E5, 'figs', 'corpus_factorial.png'))

    pj = os.path.join(OUT_DADOS, 'corpus_factorial.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('\n✓ %s' % pj)


if __name__ == '__main__':
    main()
