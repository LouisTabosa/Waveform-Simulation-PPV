#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
is the dataset sufficient, and do the two multi-hole events matter?

Two events detonated adjacent holes simultaneously: 2023_F4 (2 holes,
120 kg) and 2023_F8 (3 holes, 180 kg), both in area C.

  1. Main results WITH and WITHOUT F4/F8 (removed from training and test):
     held-out PPV pooled over B-D and per area (USBM, elastic,
     viscoelastic), paired tests (per pair and per event), median
     waveform correlation, per-event Spearman ranking.
  2. Are the residuals of the two events atypical? (their errors against
     those of the other events of area C)
  3. Sufficiency: pairs and events per area; leave-one-event-out
     jackknife of the pooled factors; smallest number of event wins that
     a sign test with 13 (or 11) events can declare significant.

Gate: the full set reproduces dataset_metrics.json (pooled factors
1.75 / 4.69 / 2.78 and per area) and the median rankings.
"""
import contextlib
import csv
import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

import loao_chain as E0                                    # noqa
import dataset_metrics as ACV                                    # noqa
from event_statistics import analisa, p_sinal                             # noqa

E5 = RP.ANALYSIS_DATA
OUT = RP.ANALYSIS_DATA
MULTI = ('2023_F4', '2023_F8')
BD = ('W_1911', 'N_2023', 'S_2023')


def le():
    rows = list(csv.DictReader(open(os.path.join(E5, 'dataset_metrics.csv'))))
    for r in rows:
        for k in ('dist_m', 'corr', 'scale', 'ppv_field', 'syn_raw',
                  'pvs_field', 'pvs_syn_raw', 'fc_field', 'fc_syn',
                  'ppv_syn_scaled'):
            r[k] = float(r[k])
        # rebuild the full precision of syn_raw from the scaled peak
        r['syn_raw_csv'] = r['syn_raw']
        r['syn_raw'] = r['ppv_syn_scaled'] / r['scale']
    ev_cfg = json.load(open(ACV.EVJSON))
    charge = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    charge['2'] = ACV.CHARGE_E2
    return rows, charge


def bloco(rows, charge, excl=()):
    rows = [r for r in rows if r['evkey'] not in excl]
    pares = {t: ACV.pares_do_tier(rows, t, charge)
             for t in ('elast', 'visco')}
    errs = {'usbm': E0.loao(pares['elast'], E0.usbm),
            'elast': E0.loao(pares['elast'], E0.fisica(pares['elast'])),
            'visco': E0.loao(pares['visco'], E0.fisica(pares['visco']))}
    out = dict(n_pares=len(pares['elast']),
               n_eventos=len({p['ev'] for p in pares['elast']}))
    fl = {}
    for k, e in errs.items():
        pool = np.concatenate([e[a][0][~np.isnan(e[a][0])]
                               for a in BD if a in e])
        out['fator_bd_' + k] = round(float(10 ** np.median(pool)), 2)
        out['por_area_' + k] = {E0.AREA_SHORT[a]: round(float(
            10 ** np.nanmedian(e[a][0])), 2) for a in e}
        fl[k] = E0.flat_bd(e)
    serial = {(r['evkey'], r['station']): r['serial'] for r in rows}
    ks = sorted(set(fl['usbm']) & set(fl['elast']) & set(fl['visco']))
    with contextlib.redirect_stdout(io.StringIO()):
        out['visco_menor_elast'] = analisa(
            'v<e', [(k[0], serial[k], fl['visco'][k][0], fl['elast'][k][0])
                    for k in ks], True, None, 'dex')
        out['usbm_menor_visco'] = analisa(
            'u<v', [(k[0], serial[k], fl['usbm'][k][0], fl['visco'][k][0])
                    for k in ks], True, None, 'dex')
    for k in ('visco_menor_elast', 'usbm_menor_visco'):
        c = out[k]
        out[k] = dict(pares='%d/%d' % (c['a_ganha'], c['n_sem_empate']),
                      p_pares=c['p_sinal_pares'],
                      eventos='%d/%d' % (c['evento']['a_ganha'],
                                         c['evento']['n_sem_empate']),
                      p_eventos_sinal=c['evento']['p_sinal'],
                      p_eventos_wilcoxon=c['evento']['p_wilcoxon'],
                      ic95_evento_fator=c['boot_evento'][
                          'ic95_fator_A_sobre_B'])
    by = {t: {(r['evkey'], r['station']): r for r in rows
              if r['tier'] == t} for t in ('elast', 'visco')}
    ch = sorted(set(by['elast']) & set(by['visco']))
    out['corr_mediana'] = {t: round(float(np.median(
        [by[t][k]['corr'] for k in ch])), 3) for t in by}
    rk = {'usbm': [], 'elast': [], 'visco': []}
    for ev in sorted({k[0] for k in ch}):
        kk = [k for k in ch if k[0] == ev]
        if len(kk) < 3:
            continue
        f = [by['elast'][k]['ppv_field'] for k in kk]
        rk['usbm'].append(ACV.spearman(f, [-by['elast'][k]['dist_m']
                                           for k in kk]))
        for t in ('elast', 'visco'):
            rk[t].append(ACV.spearman(f, [by[t][k]['syn_raw'] for k in kk]))
    out['ranking'] = {t: round(float(np.median(v)), 3) for t, v in rk.items()}
    out['ranking_n_eventos'] = len(rk['usbm'])
    w = sum(a > b for a, b in zip(rk['visco'], rk['elast']))
    out['ranking_visco_maior_elast'] = '%d/%d' % (w, len(rk['visco']))
    return out, errs, fl


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, charge = le()
    pub = json.load(open(os.path.join(E5, 'dataset_metrics.json')))
    completo, errs, fl = bloco(rows, charge)
    q4, q3 = pub['q4_ppv_loao'], pub['q3_ranking']
    ok = all(completo['fator_bd_' + k] == q4[k]['pooled_bd_factor']
             and completo['por_area_' + k] == q4[k]['por_area']
             for k in ('usbm', 'elast', 'visco'))
    ok = ok and all(abs(completo['ranking'][t] - q3['mediana_' + t]) < 1e-3
                    for t in ('usbm', 'elast', 'visco'))
    print('GATE:', 'OK' if ok else 'FAILED')
    if not ok:
        print(json.dumps(completo, indent=1))
        sys.exit(1)
    sem, _, _ = bloco(rows, charge, MULTI)
    res = dict(_doc=__doc__, portao_ok=ok, completo=completo,
               sem_F4_F8=sem)

    # 2. residuals of F4/F8 against the other events of area C
    res['residuos_area_C'] = {}
    for k in ('usbm', 'visco'):
        por_ev = {}
        for key, v in fl[k].items():
            if E0.AREA_OF_EV[key[0]] == 'N_2023':
                por_ev.setdefault(key[0], []).append(v[3])
        res['residuos_area_C'][k] = {
            e: dict(n=len(x), vies_mediano_dex=round(float(np.median(x)), 3),
                    erro_mediano_fator=round(float(
                        10 ** np.median(np.abs(x))), 2))
            for e, x in sorted(por_ev.items())}

    # 3. sufficiency
    pares = ACV.pares_do_tier(rows, 'elast', charge)
    res['n_por_area'] = {E0.AREA_SHORT[a]: dict(
        eventos=len({p['ev'] for p in pares if p['area'] == a}),
        pares=sum(1 for p in pares if p['area'] == a))
        for a in E0.AREAS}
    jk = {k: [] for k in ('usbm', 'elast', 'visco')}
    evs_bd = sorted({p['ev'] for p in pares if p['area'] in BD})
    for ev in evs_bd:
        b, _, _ = bloco(rows, charge, (ev,))
        for k in jk:
            jk[k].append((ev, b['fator_bd_' + k]))
    res['jackknife_evento'] = {k: dict(
        min=min(x[1] for x in v), max=max(x[1] for x in v),
        evento_min=min(v, key=lambda x: x[1])[0],
        evento_max=max(v, key=lambda x: x[1])[0]) for k, v in jk.items()}
    res['sinal_minimo'] = {n: min(w for w in range(n // 2, n + 1)
                                  if p_sinal(w, n) < 0.05)
                           for n in (9, 11, 13)}
    json.dump(res, open(os.path.join(OUT, 'dataset_sufficiency.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)
    for nome, b in (('COMPLETO', completo), ('WITHOUT F4/F8', sem)):
        print('%-10s %d pairs/%d ev | B-D usbm x%.2f elast x%.2f visco '
              'x%.2f | C: usbm %s visco %s' % (
                  nome, b['n_pares'], b['n_eventos'], b['fator_bd_usbm'],
                  b['fator_bd_elast'], b['fator_bd_visco'],
                  b['por_area_usbm'].get('C'), b['por_area_visco'].get('C')))
        print('           visco<elast %s' % b['visco_menor_elast'])
        print('           usbm<visco  %s' % b['usbm_menor_visco'])
        print('           corr %s | ranking %s (visco>elast %s)'
              % (b['corr_mediana'], b['ranking'],
                 b['ranking_visco_maior_elast']))
    print('residuals C:', json.dumps(res['residuos_area_C']))
    print('n per area:', res['n_por_area'])
    print('jackknife:', res['jackknife_evento'])
    print('minimum significant wins (p<0.05):', res['sinal_minimo'])


if __name__ == '__main__':
    main()
