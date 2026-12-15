#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/03.resolution_factorial.py (the
window/grid factorial at corpus scale, screening tier against reference
tier).

The method is documented in that script.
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
import repo_paths as RP

from loao_chain import (                           # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, fisica, flat_bd, loao, read_rsf,
    load_field_for, strat_sd, usbm)
from dataset_metrics import (                            # noqa: E402
    metricas_par, spearman, teste_sinal, EVENTOS, CHARGE_E2)
from multires import velocity_3c, centroid            # noqa: E402
from multires_visco import corr_lag, par_estacoes     # noqa: E402
from qshift import tstar_sr                                   # noqa: E402

LOTE = RP.BASELINE_1M
MRES = RP.MULTIRES
EVJSON = RP.EVENTS_JSON
METRICS_ART = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
CORPUS_1M = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.json')
OUT_DADOS = RP.ANALYSIS_DATA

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
    # the stations of the event of the 2.5-D section (9.Pilot_Studies/05)
    sel_nomes = ev_cfg['events']['2023_F8']['receivers_names']
    rows, faltantes, walls = [], [], {}
    fs = 1.0 / DT
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        loc_fino = os.path.join(RP.VISCO_RUNS, ev)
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
            run_g = os.path.join(RP.VISCO_RUNS, name)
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
            lg = os.path.join(run_g, 'log_run.txt')
            mm = re.findall(r'/dat_visco_vm1\] DONE in (\d+) s',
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
                # standard chain against the field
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
            # PPV error re-anchored in situ (recipe of the article):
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
           'median corr vs field (V, standard chain)',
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
