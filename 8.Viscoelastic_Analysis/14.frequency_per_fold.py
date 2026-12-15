#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frequency predictions with the physics calibrated per fold

The same as 13.frequency.py (same gate) but, for the held-out area K, the
viscoelastic synthetic of TEST and TRAINING comes from the sem_K run
(RESULTS/runs/<event>__fold_sem_K), including the pairs of area A in the
training. Sensitivity: 'estrito_A_BD' uses the BD run for A. Evaluated on
B-D.
"""
import json
import os
import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')
import frequency as R
from heldout_per_fold import dat_de
ACV = R.ACV
ORIG = ACV.fontes_do_evento


def coleta_fold(fold, fonte_A=None):
    def fontes(ev):
        el, vi, geo = ORIG(ev)
        return el, dat_de(ev, (fonte_A or fold) if ev == '2' else fold), geo
    ACV.fontes_do_evento = fontes
    try:
        return R.coleta()
    finally:
        ACV.fontes_do_evento = ORIG


def main():
    pub = R.coleta()
    d = max(abs(x['fc_visco'] - x['_pub_visco'][1]) for x in pub)
    if d > 0.006:
        raise SystemExit('gate failed: %g' % d)
    lin = {k: coleta_fold('sem_' + k) for k in 'BCD'}
    lin_bd = {k: coleta_fold('sem_' + k, 'BD') for k in 'BCD'}
    cfg = json.load(open(ACV.EVJSON))['events']
    carga = {k: v.get('charge_kg') for k, v in cfg.items()}
    carga['2'] = ACV.CHARGE_E2
    res = dict(_doc=__doc__, portao_max_dfc=d)
    for chave in ('fc', 'fzc'):
        alvo = {(x['evkey'], x['station']): x for x in pub
                if x['area'] != 'A'}
        for rot, fonte in (('publicado', {k: pub for k in 'BCD'}),
                           ('estrito', lin), ('estrito_A_BD', lin_bd)):
            prev = {n: {} for n in ('B0', 'B1', 'B2', 'F', 'Fc')}
            for a in 'BCD':
                q = R.loao_freq(fonte[a], chave, carga)
                for n in prev:
                    prev[n].update({k: v for k, v in q[n].items()
                                    if k in alvo and alvo[k]['area'] == a})
            err = {n: {k: abs(np.log10(v / alvo[k][chave + '_campo']))
                       for k, v in prev[n].items() if np.isfinite(v)
                       and np.isfinite(alvo[k][chave + '_campo'])}
                   for n in prev}
            bl = dict(
                fator={n: round(float(10 ** np.median(list(e.values()))), 3)
                       for n, e in err.items()},
                n={n: len(e) for n, e in err.items()},
                classe={n: round(float(np.mean([
                    R.classe(prev[n][k]) == R.classe(alvo[k][chave + '_campo'])
                    for k in err[n]])), 3) for n in err},
                por_area_F={a: round(float(10 ** np.median(
                    [e for k, e in err['F'].items()
                     if alvo[k]['area'] == a])), 3) for a in 'BCD'},
                comparacoes={})
            for a, b in (('F', 'B0'), ('F', 'B1'), ('F', 'B2'),
                         ('Fc', 'B0'), ('Fc', 'B1'), ('Fc', 'B2')):
                ks = sorted(set(err[a]) & set(err[b]))
                bl['comparacoes'][a + '<' + b] = R.analisa(
                    '%s %s: %s < %s' % (chave, rot, a, b),
                    [(k[0], alvo[k]['serial'], err[a][k], err[b][k])
                     for k in ks], True, None, 'dex')
            res['%s_%s' % (chave, rot)] = bl
            print('##', chave, rot, bl['fator'], 'classe', bl['classe'],
                  'F per area', bl['por_area_F'], bl['n'])
            for c, v in bl['comparacoes'].items():
                print('   ', c, json.dumps(v, default=float)[:420])
    json.dump(res, open(os.path.join(R.OUT, 'frequency_per_fold.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    main()
