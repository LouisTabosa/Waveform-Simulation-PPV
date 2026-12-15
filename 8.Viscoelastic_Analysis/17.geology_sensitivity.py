#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sensitivity to the elevation of the geological interfaces

Compares, per event and station, the viscoelastic D10 run
(RESULTS/runs/<event>__D10) with the runs of shifted interfaces
(RESULTS/runs/<event>__D10__c5<t>, t = m35, m10, p10, p35: minus or plus
35 and 10 m; see 7.Viscoelastic_Simulations/10.shift_interfaces.py).

Per pair (station with field record), vertical component, 2-40 Hz:
  dlog_ppv   log10(perturbed synthetic PPV / base synthetic PPV)
  dlog_res   dlog_ppv minus the median of the event (the part that a
             calibration per event or per area does NOT absorb)
  dfc        perturbed fc - base fc (Hz)
  corr       correlation with the field (base and perturbed)
  corr_base  waveform correlation perturbed x base (lag +-0.1 s)
Per event: Spearman of synthetic against field PPV (ranking).

Context on the same D10: the difference D10 x 1 m
(resolution_factorial_metrics.csv) and the held-out prediction factor
(robustness_per_fold.json / heldout_per_fold.json).

Gate G1: the base recomputed here reproduces corr and fc_syn of
resolution_factorial_metrics.csv (D10, viscoelastic) to 1e-3.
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

from loao_chain import (                           # noqa: E402
    AREA_OF_EV, AREA_SHORT, read_rsf, load_field_for)
from dataset_metrics import metricas_par, EVENTOS        # noqa: E402
from multires import velocity_3c                      # noqa: E402
from multires_visco import corr_lag                   # noqa: E402

E3 = RP.VISCO_RUNS
E5 = RP.ANALYSIS_DATA
OUT = RP.ANALYSIS_DATA
MRES = RP.MULTIRES
EVJSON = RP.EVENTS_JSON
DZ = {'m35': -35, 'm10': -10, 'p10': 10, 'p35': 35}
DT = 1e-4


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def sinal(x):
    """two-sided exact sign test: (n_pos, n, p)."""
    from scipy.stats import binomtest
    x = [v for v in x if v != 0 and np.isfinite(v)]
    k = sum(v > 0 for v in x)
    return k, len(x), (float(binomtest(k, len(x)).pvalue) if x else None)


def le_csv_d10():
    ref = {}
    for r in csv.DictReader(open(os.path.join(E5, 'resolution_factorial_metrics.csv'))):
        if r['config'] == 'D10' and r['tier'] == 'visco':
            ref[(r['evkey'], r['serial'])] = r
    return ref


def coleta():
    ev_cfg = json.load(open(EVJSON))
    ref = le_csv_d10()
    rows, g1, falta = [], [], []
    fs = 1.0 / DT
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        geo_g = json.load(open(os.path.join(
            MRES, '%s__D10' % ev, 'geometry_effective.json')))
        base_dir = os.path.join(E3, '%s__D10' % ev)
        par3 = json.load(open(os.path.join(base_dir, 'par3d.json')))
        rb, _ = read_rsf(os.path.join(base_dir, 'dat_visco_vm1.rsf'))
        pert = {}
        for t in DZ:
            d = os.path.join(E3, '%s__D10__c5%s' % (ev, t))
            f = os.path.join(d, 'dat_visco_vm1.rsf')
            if not os.path.exists(f):
                falta.append('%s/%s' % (ev, t))
                continue
            p3 = json.load(open(os.path.join(d, 'par3d.json')))
            assert p3['receptores'] == par3['receptores'], ev
            pert[t], _ = read_rsf(f)
        for rc in geo_g['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(rc['x_m'] - fd['xm']) < 1.0
                           and abs(rc['y_m'] - fd['ym']) < 1.0), None)
            jg = next((j for j, r in enumerate(par3['receptores'])
                       if abs(r['x_m'] - rc['x_m']) < 0.011
                       and abs(r['y_m'] - rc['y_m']) < 0.011), None)
            if serial is None or jg is None:
                continue
            fd = field[serial]
            mb = metricas_par(rb, DT, geo_g, fd, dict(rc, idx=jg))
            if not mb:
                continue
            k = (ev, serial)
            if k in ref:
                g1.append(max(abs(mb['corr'] - float(ref[k]['corr'])),
                              abs(mb['fc_syn'] - float(ref[k]['fc_syn']))))
            vb = velocity_3c(rb, DT, jg)
            base = dict(evkey=ev, area=AREA_SHORT[AREA_OF_EV[ev]],
                        serial=serial, dist_m=round(rc['dist3d_m'], 1),
                        ppv_field=mb['ppv_field'],
                        ctx_d10_vs1m_ratio=(float(ref[k]['ppv_ratio_raw'])
                                            if k in ref and
                                            ref[k]['ppv_ratio_raw']
                                            else None),
                        ctx_d10_vs1m_dfc=(float(ref[k]['dfc_vs1m_hz'])
                                          if k in ref and
                                          ref[k]['dfc_vs1m_hz'] else None))
            rows.append(dict(base, dz='p0', dz_m=0, corr=mb['corr'],
                             fc_syn=mb['fc_syn'], syn_raw=mb['syn_raw'],
                             dlog_ppv=0.0, dfc=0.0, corr_base=1.0))
            for t, rp in pert.items():
                mp = metricas_par(rp, DT, geo_g, fd, dict(rc, idx=jg))
                if not mp:
                    continue
                vp = velocity_3c(rp, DT, jg)
                c, _ = corr_lag(vb[0], vp[0], fs)
                rows.append(dict(
                    base, dz=t, dz_m=DZ[t], corr=mp['corr'],
                    fc_syn=mp['fc_syn'], syn_raw=mp['syn_raw'],
                    dlog_ppv=float(np.log10(mp['syn_raw']
                                            / mb['syn_raw'])),
                    dfc=round(mp['fc_syn'] - mb['fc_syn'], 2),
                    corr_base=round(c, 3)))
        print('%s: %d pairs, %d perturbations' % (
            ev, sum(r['evkey'] == ev and r['dz'] == 'p0' for r in rows),
            len(pert)))
    return rows, g1, falta


def resumo(rows):
    out = {}
    evs = sorted({r['evkey'] for r in rows})
    for t in DZ:
        rr = [r for r in rows if r['dz'] == t]
        if not rr:
            continue
        for ev in evs:
            sub = [r for r in rr if r['evkey'] == ev]
            if sub:
                med = float(np.median([r['dlog_ppv'] for r in sub]))
                for r in sub:
                    r['dlog_res'] = r['dlog_ppv'] - med
        dl = np.array([r['dlog_ppv'] for r in rr])
        dr = np.array([r['dlog_res'] for r in rr])
        dfc = np.array([r['dfc'] for r in rr])
        # ranking per event (>= 3 stations), base x perturbed
        rk_b, rk_p, dcorr_ev = [], [], []
        for ev in evs:
            b = [r for r in rows if r['evkey'] == ev and r['dz'] == 'p0']
            p = {r['serial']: r for r in rr if r['evkey'] == ev}
            b = [r for r in b if r['serial'] in p]
            if len(b) >= 3:
                fld = [r['ppv_field'] for r in b]
                rk_b.append(spearman(fld, [r['syn_raw'] for r in b]))
                rk_p.append(spearman(fld, [p[r['serial']]['syn_raw']
                                           for r in b]))
            if b:
                dcorr_ev.append(float(np.median(
                    [p[r['serial']]['corr'] - r['corr'] for r in b])))
        ev_med_dl = [float(np.median([r['dlog_ppv'] for r in rr
                                      if r['evkey'] == ev]))
                     for ev in evs if any(r['evkey'] == ev for r in rr)]
        out[t] = dict(
            dz_m=DZ[t], n_pares=len(rr), n_ev=len(ev_med_dl),
            dlog_ppv_med=float(np.median(dl)),
            dlog_ppv_absmed=float(np.median(np.abs(dl))),
            dlog_ppv_absmax=float(np.max(np.abs(dl))),
            fator_absmed=float(10 ** np.median(np.abs(dl))),
            fator_absmax=float(10 ** np.max(np.abs(dl))),
            frac_acima_125=float(np.mean(np.abs(dl) > np.log10(1.25))),
            dlog_res_absmed=float(np.median(np.abs(dr))),
            ev_dlog_sinal=sinal(ev_med_dl),
            dfc_med=float(np.median(dfc)),
            dfc_absmed=float(np.median(np.abs(dfc))),
            dfc_absmax=float(np.max(np.abs(dfc))),
            corr_base_med=float(np.median([r['corr_base'] for r in rr])),
            corr_base_min=float(np.min([r['corr_base'] for r in rr])),
            corr_campo_med_base=float(np.median(
                [r['corr'] for r in rows if r['dz'] == 'p0'
                 and any(q['evkey'] == r['evkey'] and
                         q['serial'] == r['serial'] for q in rr)])),
            corr_campo_med=float(np.median([r['corr'] for r in rr])),
            dcorr_ev_sinal=sinal(dcorr_ev),
            rank_base_med=float(np.nanmedian(rk_b)) if rk_b else None,
            rank_pert_med=float(np.nanmedian(rk_p)) if rk_p else None,
            rank_n_ev=int(np.sum(np.isfinite(np.array(rk_b)
                                             - np.array(rk_p)))),
            rank_dif_absmed=(float(np.nanmedian(np.abs(
                np.array(rk_p) - np.array(rk_b)))) if rk_b else None),
            rank_dif_absmax=(float(np.nanmax(np.abs(
                np.array(rk_p) - np.array(rk_b)))) if rk_b else None))
    # context: ppv_ratio_raw of the CSV mixes units between 1 m and D10 (only
    # the relative part within an event is meaningful), hence the residual
    # about the median of the event, the definition of dlog_res
    b = [r for r in rows if r['dz'] == 'p0' and r['ctx_d10_vs1m_ratio']]
    cr = []
    for ev in evs:
        x = [np.log10(r['ctx_d10_vs1m_ratio']) for r in b
             if r['evkey'] == ev]
        cr += [abs(v - np.median(x)) for v in x]
    cf = [abs(r['ctx_d10_vs1m_dfc']) for r in rows if r['dz'] == 'p0'
          and r['ctx_d10_vs1m_dfc'] is not None]
    ctx = dict(d10_vs_1m_dlog_res_absmed=float(np.median(cr)),
               d10_vs_1m_dfc_absmed=float(np.median(cf)))
    le = json.load(open(os.path.join(OUT, 'heldout_per_fold.json')))
    ctx['fator_visco_estrito'] = le['variantes']['estrito_com_A'][
        'cadeias']['visco_escala']['factor_bd']
    return out, ctx


def main():
    rows, g1, falta = coleta()
    ok = bool(g1) and max(g1) <= 1e-3
    print('G1 base D10 x resolution_factorial_metrics: %d pairs, max deviation '
          '%.2e -> %s' % (len(g1), max(g1) if g1 else np.nan,
                          'PASSA' if ok else 'FALHA'))
    if not ok:
        sys.exit('G1 failed')
    res, ctx = resumo(rows)
    for t, r in res.items():
        print('%4s (%+d m): |dlogPPV| med %.3f (x%.2f) max x%.2f, '
              '>25%% %.0f%%, residual %.3f; |dfc| med %.2f max %.2f Hz; '
              'corr base med %.3f min %.3f; corr field %.3f->%.3f; '
              'rank %.2f->%.2f (|d| %.2f, n=%d)'
              % (t, r['dz_m'], r['dlog_ppv_absmed'], r['fator_absmed'],
                 r['fator_absmax'], 100 * r['frac_acima_125'],
                 r['dlog_res_absmed'], r['dfc_absmed'], r['dfc_absmax'],
                 r['corr_base_med'], r['corr_base_min'],
                 r['corr_campo_med_base'], r['corr_campo_med'],
                 r['rank_base_med'], r['rank_pert_med'],
                 r['rank_dif_absmed'], r['rank_n_ev']))
    print('contexto:', ctx)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(completo=not falta, faltantes=falta,
                   portao=dict(G1_desvio_max=max(g1), n=len(g1), ok=ok),
                   por_dz=res, contexto=ctx),
              open(os.path.join(OUT, 'geology_sensitivity.json'), 'w'),
              indent=1)
    campos = ['evkey', 'area', 'serial', 'dist_m', 'dz', 'dz_m',
              'ppv_field', 'syn_raw', 'dlog_ppv', 'dlog_res', 'corr',
              'corr_base', 'fc_syn', 'dfc']
    with open(os.path.join(OUT, 'geology_sensitivity_pairs.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('faltantes:', falta or 'nenhum')


if __name__ == '__main__':
    main()
