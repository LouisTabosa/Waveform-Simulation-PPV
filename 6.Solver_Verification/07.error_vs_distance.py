#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verification error as a function of distance

The receivers of the benchmarks reach ~300 m and the phase error grows
with distance. Reads the traces of benchmark_errors.json (nothing is
recomputed) and summarises, for the cases with a traction-free surface at
G = 9.3, 23 and 47 (dx 5, 2 and 1 m), the median phase error |pm| and peak
error |ratio - 1| per distance range (0-100, 100-200, 200-320 m).

GATE: the median per run, over all ranges, reproduces the pm_med and
pico_med of benchmark_errors.json.
"""
import json
import os

import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

D = RP.VERIF_DATA
FAIXAS = ((0.0, 100.0), (100.0, 200.0), (200.0, 320.0))
CASOS = ('lamb', 'lamb_fundo', 'incl', 'camada')
TAGS = ('vm1', 'visco_vm1')
GS = (9.3, 23.3, 46.6)   # 46.6: dx 1 m


def main():
    runs = json.load(open(os.path.join(D, 'benchmark_errors.json')))
    out = dict(faixas_m=[list(f) for f in FAIXAS], corridas=[],
               dist_max_m=0.0)
    for r in runs:
        if r.get('caso') not in CASOS or r.get('tag') not in TAGS:
            continue
        if round(r['G'], 1) not in GS or not r.get('tracos'):
            continue
        tr = r['tracos']
        out['dist_max_m'] = max(out['dist_max_m'],
                                max(t['dist_m'] for t in tr))
        pm = np.array([abs(t['pm']) for t in tr])
        pk = np.array([abs(t['razao_pico'] - 1) for t in tr])
        # GATE: same medians as benchmark_errors.json
        assert abs(np.median(pm) - r['pm_med']) < 1e-12, r['run']
        assert abs(np.median(pk) - r['pico_med']) < 1e-12, r['run']
        fx = []
        for lo, hi in FAIXAS:
            s = [t for t in tr if lo < t['dist_m'] <= hi]
            fx.append(None if not s else dict(
                n=len(s),
                pm=round(float(np.median([abs(t['pm']) for t in s])), 3),
                pico_pct=round(100 * float(np.median(
                    [abs(t['razao_pico'] - 1) for t in s])), 1)))
        out['corridas'].append(dict(run=r['run'], caso=r['caso'],
                                    tag=r['tag'], G=round(r['G'], 1),
                                    faixas=fx))
    resumo = {}
    for g in GS:
        rs = [c for c in out['corridas'] if c['G'] == g]
        resumo['%g' % g] = [dict(
            faixa=list(FAIXAS[i]),
            n_corridas=sum(1 for c in rs if c['faixas'][i]),
            pm=[min(c['faixas'][i]['pm'] for c in rs if c['faixas'][i]),
                max(c['faixas'][i]['pm'] for c in rs if c['faixas'][i])],
            pico_pct=[min(c['faixas'][i]['pico_pct'] for c in rs
                          if c['faixas'][i]),
                      max(c['faixas'][i]['pico_pct'] for c in rs
                          if c['faixas'][i])])
            for i in range(len(FAIXAS))
            if any(c['faixas'][i] for c in rs)]
    out['resumo_por_G'] = resumo
    json.dump(out, open(os.path.join(D, 'error_vs_distance.json'), 'w'),
              indent=1)
    for g, v in resumo.items():
        for b in v:
            print('G=%-5s %3.0f-%3.0f m  runs %d  |pm| %.2f-%.2f  '
                  'peak %.1f-%.1f %%' % (g, b['faixa'][0], b['faixa'][1],
                                         b['n_corridas'], b['pm'][0],
                                         b['pm'][1], b['pico_pct'][0],
                                         b['pico_pct'][1]))
    print('✓ gate ok -> error_vs_distance.json')


if __name__ == '__main__':
    main()
