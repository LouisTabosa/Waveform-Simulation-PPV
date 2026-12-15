#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robustness of the per-fold evaluation

Three checks on the predictors of 07.heldout_per_fold.py (variant
estrito_com_A): usbm, lei_dm, elast_escala, visco_escala, visco_pico and
hibrido.

  1. leave-one-event-out jackknife (14 events): the event leaves training
     and test in every fold; range of the pooled B-D factor per predictor
     and number of replicates that keep the order (usbm < visco_escala <
     elast_escala);
  2. without the two multi-hole events (2023_F4, 2023_F8): factors and
     comparisons per event (visco < elastic, usbm < visco, peak < usbm);
  3. broadband target: the field PPV of each pair (training and test) is
     replaced by the unfiltered vertical peak of the whole record
     (frequency_pairs.csv, column ppv_larga).

GATES (abort):
  G1 without exclusion and with the band target, estrito_com_A reproduces
     heldout_per_fold.json (six factors, |diff| <= 0.005);
  G2 broadband target, global calibration: usbm and visco_escala match
     band_sensitivity.json['loao_alvo']['l_V'] (|diff| <= 0.02);
  G3 consistency: the band peak of the whole segment is never smaller
     than that of the analysis window, which is part of it (absolute
     tolerance of 6e-4 mm/s, because the CSV keeps 3 decimals).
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
RP.need('visco')

import heldout_per_fold as L                                    # noqa

OUT = L.D7
MULTI = ('2023_F4', '2023_F8')
VAR = 'estrito_com_A'


def silencio():
    return contextlib.redirect_stdout(io.StringIO())


def prepara():
    ev_cfg = json.load(open(L.E5.EVJSON))
    carga = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    carga['2'] = L.E5.CHARGE_E2
    with silencio():
        pf, cob = L.coleta(carga)
        el_csv = L.le_csv('elast', carga)
    pf_el = {f: [dict(p, fold=f) for p in el_csv] for f in L.FOLDS}
    return pf, pf_el, cob


def filtra(pf, fora):
    return {f: [p for p in v if p['ev'] not in fora] for f, v in pf.items()}


def troca_alvo(pf, larga):
    return {f: [dict(p, ppv=larga[(p['ev'], p['st'])]) for p in v]
            for f, v in pf.items()}


def roda(pf, pf_el, cob, var=VAR):
    fat, flat = {}, {}
    for c, fab in L.CADEIAS.items():
        base = pf_el if c == 'elast_escala' else pf
        with silencio():
            errs, _ = L.loao_var(base, var, fab(), True, cob)
        fat[c] = L.resume(errs)['factor_bd']
        flat[c] = L.flat_bd(errs)
    return fat, flat


def comparacoes(flat):
    return dict(
        visco_vs_elast=L.sinal_eventos(flat['visco_escala'],
                                       flat['elast_escala']),
        usbm_vs_visco=L.sinal_eventos(flat['usbm'], flat['visco_escala']),
        pico_vs_usbm=L.sinal_eventos(flat['visco_pico'], flat['usbm']))


def main():
    pf, pf_el, cob = prepara()
    ref = json.load(open(os.path.join(OUT, 'heldout_per_fold.json')))
    ref_f = {c: v['factor_bd'] for c, v in
             ref['variantes'][VAR]['cadeias'].items()}

    # G1
    fat0, flat0 = roda(pf, pf_el, cob)
    pior = max(abs(fat0[c] - ref_f[c]) for c in L.CADEIAS)
    print('G1 estrito_com_A vs heldout_per_fold.json: worst |Δ| %.3f' % pior)
    if pior > 0.005:
        raise SystemExit('G1 failed')

    # broadband target
    larga, banda = {}, {}
    for r in csv.DictReader(open(os.path.join(OUT, 'frequency_pairs.csv'))):
        larga[(r['evkey'], r['station'])] = float(r['ppv_larga'])
        banda[(r['evkey'], r['station'])] = float(r['ppv_banda'])
    pior3 = min(banda[(p['ev'], p['st'])] - p['ppv']
                for v in pf.values() for p in v)
    print('G3 ppv_band - ppv_window, minimum: %.1e mm/s' % pior3)
    if pior3 < -6e-4:
        raise SystemExit('G3 failed')
    pfL, pf_elL = troca_alvo(pf, larga), troca_alvo(pf_el, larga)
    fat_pubL, _ = roda(pfL, pf_elL, cob, 'publicado')
    r47 = json.load(open(os.path.join(OUT, 'band_sensitivity.json')))
    r47 = r47['loao_alvo']['l_V']
    d2 = max(abs(fat_pubL['usbm'] - r47['usbm']['fator_bd']),
             abs(fat_pubL['visco_escala'] - r47['visco']['fator_bd']))
    print('G2 broadband, global: usbm %.2f (band_sensitivity %.2f), visco %.2f '
          '(r4_7 %.2f)' % (fat_pubL['usbm'], r47['usbm']['fator_bd'],
                           fat_pubL['visco_escala'],
                           r47['visco']['fator_bd']))
    if d2 > 0.02:
        raise SystemExit('G2 failed')
    fatL, flatL = roda(pfL, pf_elL, cob)

    # jackknife
    evs = sorted({p['ev'] for p in pf['pub']})
    jk = {}
    for ev in evs:
        f, _ = roda(filtra(pf, (ev,)), filtra(pf_el, (ev,)), cob)
        jk[ev] = f
        print('  without %-9s %s' % (ev, ' '.join('%s %.2f' % (c, f[c])
                                               for c in L.CADEIAS)))
    faixa = {c: [min(jk[e][c] for e in evs), max(jk[e][c] for e in evs)]
             for c in L.CADEIAS}
    ordem = dict(
        usbm_menor_que_visco=sum(jk[e]['usbm'] < jk[e]['visco_escala']
                                 for e in evs),
        visco_menor_que_elast=sum(jk[e]['visco_escala']
                                  < jk[e]['elast_escala'] for e in evs),
        n=len(evs))
    desvio = {c: round(max(abs(jk[e][c] / fat0[c] - 1) for e in evs), 3)
              for c in L.CADEIAS}

    # without multi-hole events
    fatM, flatM = roda(filtra(pf, MULTI), filtra(pf_el, MULTI), cob)

    out = dict(
        _doc=__doc__,
        portoes=dict(G1=round(pior, 4), G2=dict(
            usbm=fat_pubL['usbm'], visco=fat_pubL['visco_escala'],
            r4_7_usbm=r47['usbm']['fator_bd'],
            r4_7_visco=r47['visco']['fator_bd']), G3=pior3, ok=True),
        completo=fat0,
        comparacoes_completo=comparacoes(flat0),
        jackknife=dict(por_evento=jk, faixa=faixa,
                       desvio_rel_max=desvio, ordem=ordem),
        sem_multifuro=dict(fatores=fatM, comparacoes=comparacoes(flatM)),
        banda_larga=dict(estrito=fatL, publicado=fat_pubL,
                         comparacoes=comparacoes(flatL)))
    json.dump(out, open(os.path.join(OUT, 'robustness_per_fold.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)
    print('\njackknife range:', json.dumps(faixa))
    print('maximum relative deviation:', json.dumps(desvio))
    print('ordem:', ordem)
    print('without multi-hole events:', json.dumps(fatM))
    for k, v in out['sem_multifuro']['comparacoes'].items():
        print('   %s events %d/%d p=%s' % (k, v['eventos']['a_ganha'],
                                          v['eventos']['n_sem_empate'],
                                          v['eventos']['p']))
    print('broadband, per fold:', json.dumps(fatL))
    for k, v in out['banda_larga']['comparacoes'].items():
        print('   %s events %d/%d p=%s' % (k, v['eventos']['a_ganha'],
                                          v['eventos']['n_sem_empate'],
                                          v['eventos']['p']))
    print('✓ r4_estrito.json')


if __name__ == '__main__':
    main()
