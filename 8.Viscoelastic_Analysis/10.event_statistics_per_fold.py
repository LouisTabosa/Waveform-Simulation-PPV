#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paired comparisons with the event as the unit, calibration per fold

The comparisons of 09.event_statistics_global.py (same function: sign per
pair, sign and Wilcoxon per event, bootstrap by event and event x
station), with the errors per pair of the variant "estrito_com_A" of
07.heldout_per_fold.py, the main result of the article.

GATE: the variant "publicado" computed here must reproduce, pair by pair,
the wins/n of event_statistics_global.json in the shared comparisons.

Adds:
  - per fold x global calibration for each predictor;
  - held-out waveform correlation x elastic, 77 pairs.
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')
import event_statistics as R  # noqa: E402
from event_statistics_per_fold import OUT, flats_variantes  # noqa: E402


def main():
    fl, ho, corr_el, corr_pub, pub_csv = flats_variantes()
    serial = {}
    for r in __import__('csv').DictReader(open(R.CSV_E5)):
        serial[(r['evkey'], r['station'])] = r['serial']

    def pares_de(fa, fb, filtro=None):
        return [(k[0], serial[k], fa[k][0], fb[k][0])
                for k in sorted(set(fa) & set(fb))
                if filtro is None or filtro(fa[k])]

    far = lambda t: t[1] / np.sqrt(t[2]) >= 10.0           # noqa: E731
    near = lambda t: t[1] / np.sqrt(t[2]) < 10.0           # noqa: E731

    def bloco(f):
        return [
            ('LOAO PPV: visco < elast (B–D)',
             pares_de(f['visco_escala'], f['elast_escala'])),
            ('LOAO PPV: visco < elast, far',
             pares_de(f['visco_escala'], f['elast_escala'], far)),
            ('LOAO PPV: USBM < visco (B–D)',
             pares_de(f['usbm'], f['visco_escala'])),
            ('LOAO PPV: USBM < visco, near',
             pares_de(f['usbm'], f['visco_escala'], near)),
            ('LOAO PPV: USBM < visco, far',
             pares_de(f['usbm'], f['visco_escala'], far)),
            ('Hybrid: peak < scale',
             pares_de(f['visco_pico'], f['visco_escala'])),
            ('Hybrid: peak < USBM', pares_de(f['visco_pico'], f['usbm'])),
            ('Hybrid: peak < law d,m',
             pares_de(f['visco_pico'], f['lei_dm'])),
            ('Hybrid: learner < scale',
             pares_de(f['hibrido'], f['visco_escala'])),
            ('Hybrid: learner < USBM', pares_de(f['hibrido'], f['usbm'])),
            ('Hybrid: learner < peak',
             pares_de(f['hibrido'], f['visco_pico'])),
        ]

    # gate: the published variant reproduces event_statistics_global.json
    ref = json.load(open(os.path.join(OUT, 'event_statistics_global.json')))
    ok, portao = True, {}
    for nome, pares in bloco(fl['publicado']):
        if nome not in ref['comparacoes']:
            continue
        c = ref['comparacoes'][nome]
        d = np.array([p[3] - p[2] for p in pares])
        w, n = int((d[d != 0] > 0).sum()), int((d != 0).sum())
        bate = (w, n) == (c['a_ganha'], c['n_sem_empate'])
        portao[nome] = dict(aqui=[w, n], r1_8=[c['a_ganha'],
                                                c['n_sem_empate']], ok=bate)
        ok &= bate
        print('gate %-32s %2d/%-2d vs %2d/%-2d %s'
              % (nome, w, n, c['a_ganha'], c['n_sem_empate'],
                 'ok' if bate else '!! FAILED'))
    if not ok:
        sys.exit('GATE FAILED')

    res = dict(_doc=__doc__, n_boot=R.NBOOT, seed=R.SEED, portao=portao,
               fatores={v: {c: round(float(10 ** np.median(
                   [t[0] for t in fl[v][c].values()])), 3)
                   for c in fl[v]} for v in fl},
               comparacoes={})
    print('\n## per fold (estrito_com_A)')
    for nome, pares in bloco(fl['estrito_com_A']):
        res['comparacoes'][nome] = R.analisa(nome, pares, True, None, 'dex')
    print('\n## per fold x global')
    for c in ('visco_escala', 'visco_pico', 'hibrido'):
        nome = 'Per fold < global: %s' % c
        res['comparacoes'][nome] = R.analisa(
            nome, pares_de(fl['estrito_com_A'][c], fl['publicado'][c]),
            True, None, 'dex')
    print('\n## waveform (held-out, 77 pairs)')
    ks = sorted(set(ho) & set(corr_el))
    res['comparacoes']['corr V held-out: visco > elast'] = R.analisa(
        'corr V held-out: visco > elast',
        [(k[0], serial[k], ho[k]['corr'], corr_el[k]) for k in ks],
        False, None, 'corr')
    res['comparacoes']['corr V held-out: per fold > global'] = R.analisa(
        'corr V held-out: per fold > global',
        [(k[0], serial[k], ho[k]['corr'], corr_pub[k]) for k in ks],
        False, None, 'corr')
    json.dump(res, open(os.path.join(OUT, 'event_statistics_per_fold.json'), 'w'),
              indent=1, ensure_ascii=False)
    print('\n✓', os.path.join(OUT, 'event_statistics_per_fold.json'))


if __name__ == '__main__':
    main()
