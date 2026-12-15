#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
band-limited versus broadband PPV

Per record (77 station-event pairs), over the whole field segment:
  - fraction of the peak that survives the 2-40 Hz band, per component
    (V, L, T), on the largest component and on the PVS;
  - zero-crossing frequency of the peak (fzc) of the largest component,
    broadband and in the band;
  - check against the curve of ABNT NBR 9653:2018 (15 mm/s at 4 Hz to
    20 mm/s at 15 Hz; 20 to 50 mm/s from 15 to 40 Hz; 50 mm/s above),
    with (PPV, fzc) of the largest component, broadband and in the band:
    ratio PPV/limit and number of records above the limit;
  - held-out error (LOAO, B-D) of the USBM law and of the viscoelastic
    model when the target is the broadband PPV (the law is refitted on it;
    the physics does not change).
Distance ranges: 0-100, 100-300 and 300-800 m.

Gate: the vertical component reproduces heldout_baseline.json.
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

import loao_chain as E0                                    # noqa
import dataset_metrics as ACV                                    # noqa
from frequency import fzc                                       # noqa

OUT = RP.ANALYSIS_DATA
CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
REVJ = os.path.join(RP.ELASTIC_DATA, 'heldout_baseline.json')
BINS = ((0, 100), (100, 300), (300, 800))
BD = ('W_1911', 'N_2023', 'S_2023')


def limite_nbr(f):
    if f <= 4.0:
        return 15.0
    if f <= 15.0:
        return 15.0 + (f - 4.0) * 5.0 / 11.0
    if f <= 40.0:
        return 20.0 + (f - 15.0) * 30.0 / 25.0
    return 50.0


def coleta():
    ev_cfg = json.load(open(ACV.EVJSON))
    pub = {(r['evkey'], r['station']): r
           for r in csv.DictReader(open(CSV_E5)) if r['tier'] == 'visco'}
    filtro = E0.band_filter
    out = []
    for ev in ACV.EVENTOS:
        banda = E0.load_field_for(ev, ev_cfg)
        E0.band_filter = lambda x, fs: x
        try:
            larga = E0.load_field_for(ev, ev_cfg)
        finally:
            E0.band_filter = filtro
        _, _, geo = ACV.fontes_do_evento(ev)
        for r in geo['receivers']:
            serial = next((s for s, fd in banda.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            st = 'R%02d' % r['idx']
            p = pub[(ev, st)]
            b, l = banda[serial], larga[serial]
            L = dict(evkey=ev, station=st, serial=serial,
                     area=E0.AREA_OF_EV[ev], dist_m=float(p['dist_m']),
                     ppv_janela=float(p['ppv_field']),
                     syn_raw=float(p['ppv_syn_scaled']) / float(p['scale']),
                     scale=float(p['scale']), fs=b['fs'])
            for c in ('V', 'Lg', 'Tr'):
                L['b_' + c] = float(np.max(np.abs(b[c])))
                L['l_' + c] = float(np.max(np.abs(l[c])))
            L['b_PVS'] = float(np.max(np.sqrt(b['V'] ** 2 + b['Lg'] ** 2
                                              + b['Tr'] ** 2)))
            L['l_PVS'] = float(np.max(np.sqrt(l['V'] ** 2 + l['Lg'] ** 2
                                              + l['Tr'] ** 2)))
            cb = max(('V', 'Lg', 'Tr'), key=lambda c: L['b_' + c])
            cl = max(('V', 'Lg', 'Tr'), key=lambda c: L['l_' + c])
            L['b_max'], L['l_max'] = L['b_' + cb], L['l_' + cl]
            L['comp_max_larga'] = cl
            L['fzc_b'] = fzc(b[cb], b['fs'])
            L['fzc_l'] = fzc(l[cl], l['fs'])
            for k in ('b', 'l'):
                L['razao_limite_' + k] = (L[k + '_max']
                                          / limite_nbr(L['fzc_' + k]))
            out.append(L)
    return out


def resumo(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), med=round(float(np.median(x)), 3),
                minimo=round(float(x.min()), 3),
                p10=round(float(np.percentile(x, 10)), 3))


def main():
    os.makedirs(OUT, exist_ok=True)
    L = coleta()
    c8 = json.load(open(REVJ))['c8']
    # gate: V reproduces the published band survival
    ok = True
    for (lo, hi), pb in zip(BINS, c8['bins']):
        s = resumo([x['b_V'] / x['l_V'] for x in L
                    if lo <= x['dist_m'] < hi])
        ok &= (s['n'] == pb['n'] and abs(s['med'] - pb['med']) <= 1e-3
               and abs(s['minimo'] - pb['minimo']) <= 1e-3)
    print('GATE band survival:', 'OK' if ok else 'FAILED')
    if not ok:
        sys.exit(1)
    res = dict(_doc=__doc__, portao_ok=True, sobrevivencia={})
    for q in ('V', 'Lg', 'Tr', 'max', 'PVS'):
        res['sobrevivencia'][q] = dict(
            global_=resumo([x['b_' + q] / x['l_' + q] for x in L]),
            faixas={'%d-%d' % b: resumo([x['b_' + q] / x['l_' + q]
                                         for x in L
                                         if b[0] <= x['dist_m'] < b[1]])
                    for b in BINS})
    # NBR 9653
    res['nbr9653'] = dict(
        acima_larga=int(sum(x['razao_limite_l'] > 1 for x in L)),
        acima_banda=int(sum(x['razao_limite_b'] > 1 for x in L)),
        razao_max_larga=round(max(x['razao_limite_l'] for x in L), 3),
        razao_max_banda=round(max(x['razao_limite_b'] for x in L), 3),
        faixas={'%d-%d' % b: dict(
            razao_med_larga=round(float(np.median(
                [x['razao_limite_l'] for x in L
                 if b[0] <= x['dist_m'] < b[1]])), 3),
            razao_med_banda=round(float(np.median(
                [x['razao_limite_b'] for x in L
                 if b[0] <= x['dist_m'] < b[1]])), 3))
            for b in BINS},
        comp_max_larga={c: sum(x['comp_max_larga'] == c for x in L)
                        for c in ('V', 'Lg', 'Tr')},
        fzc_larga_med=round(float(np.nanmedian([x['fzc_l'] for x in L])), 2),
        fzc_banda_med=round(float(np.nanmedian([x['fzc_b'] for x in L])), 2))
    # LOAO with a broadband target (V), B-D
    ev_cfg = json.load(open(ACV.EVJSON))['events']
    carga = {k: v.get('charge_kg') for k, v in ev_cfg.items()}
    carga['2'] = ACV.CHARGE_E2
    res['loao_alvo'] = {}
    for alvo in ('ppv_janela', 'l_V'):
        pares = [dict(ev=x['evkey'], area=x['area'], st=x['station'],
                      d=x['dist_m'], m=float(carga[x['evkey']]),
                      ppv=x[alvo], syn_raw=x['syn_raw'], scale=x['scale'])
                 for x in L]
        r = {}
        for nome, prev in (('usbm', E0.usbm), ('visco', E0.fisica(pares))):
            e = E0.loao(pares, prev)
            s = E0.strat_sd(e)
            pool = np.concatenate([e[a][0][~np.isnan(e[a][0])] for a in BD])
            sg = np.concatenate([e[a][4][~np.isnan(e[a][4])] for a in BD])
            r[nome] = dict(fator_bd=round(float(10 ** np.median(pool)), 2),
                           vies_bd_dex=round(float(np.median(sg)), 3),
                           near=s['near'], far=s['far'])
        res['loao_alvo'][alvo] = r
    json.dump(res, open(os.path.join(OUT, 'band_sensitivity.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)
    for q, v in res['sobrevivencia'].items():
        print('%-4s global med %.2f p10 %.2f | ' % (q, v['global_']['med'],
                                                   v['global_']['p10'])
              + ' | '.join('%s n=%d med %.2f min %.2f p10 %.2f'
                           % (k, f['n'], f['med'], f['minimo'], f['p10'])
                           for k, f in v['faixas'].items()))
    print('NBR:', json.dumps(res['nbr9653'], ensure_ascii=False))
    print('LOAO:', json.dumps(res['loao_alvo']))


if __name__ == '__main__':
    main()
