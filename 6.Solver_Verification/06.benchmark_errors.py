#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
errors of the solver against the reference solutions

For each run with dat_<tag>.rsf and a reference refs/<run>.npz:
  - FD (km per unit of wavelet, dt=0.1 ms) -> m on a 0.5-ms grid
    (low-pass before decimation);
  - both signals in the band of the article (2-40 Hz);
  - components in the frame of the problem: vertical (or normal to the
    slope) and radial; in the whole space, z and x;
  - metrics per receiver and component (where the reference has at least
    10 % of the peak of the receiver): single-valued envelope (EM) and
    phase (PM) misfits of Kristekova et al., lag of the cross-correlation,
    zero-lag correlation and peak ratio FD/reference.
Summary per run: G (points per minimum lambda_S at 40 Hz), medians and
maxima of |EM|, |PM| and |peak ratio - 1|.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('bench')
import benchmark_lib as B  # noqa: E402
from benchmark_errors import VARIANTE, analisa, exporta_exemplo  # noqa: E402


def main():
    res = []
    for nome in sorted(os.listdir(B.RUNS)):
        run = os.path.join(B.RUNS, nome)
        if not os.path.exists(os.path.join(B.REFS, nome + '.npz')):
            continue
        for tag in VARIANTE:
            # 04.run_benchmarks.py only writes the .json at the end of the run
            if os.path.exists(os.path.join(run, 'dat_%s.json' % tag)):
                res.append(analisa(nome, tag))
    os.makedirs(B.DADOS, exist_ok=True)
    with open(os.path.join(B.DADOS, 'benchmark_errors.json'), 'w') as f:
        json.dump(res, f, indent=1)
    exporta_exemplo(res)
    print('%-16s %-10s %5s | %6s %6s | %6s %6s | %6s %6s | %6s | %s'
          % ('corrida', 'tag', 'G', 'EMmed', 'EMmax', 'PMmed', 'PMmax',
             'pico', 'picmx', 'corr', 'traces (out)'))
    for r in res:
        if not r['n_tracos']:
            print('%-16s %-10s %5.1f | no trace in the window (%d out)'
                  % (r['run'], r['tag'], r['G'], len(r['fora_da_janela'])))
            continue
        print('%-16s %-10s %5.1f | %6.3f %6.3f | %6.3f %6.3f | %6.3f %6.3f'
              ' | %6.3f | %d (%d)'
              % (r['run'], r['tag'], r['G'], r['em_med'], r['em_max'],
                 r['pm_med'], r['pm_max'], r['pico_med'], r['pico_max'],
                 r['corr_min'], r['n_tracos'], len(r['fora_da_janela'])))


if __name__ == '__main__':
    main()
