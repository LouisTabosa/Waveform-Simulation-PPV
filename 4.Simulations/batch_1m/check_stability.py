#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_stability.py <rec_model.rsf> [window_dt_s]

Checks the receiver seismogram of a sfewefd3d_vac run:
  1. NaN/Inf in any sample -> FAIL;
  2. late growth (8th-order operator instability shows up as
     exponential growth at the END of the record): computes max|amp| per 0.25 s window; FAILS if the
     last window contains the global maximum AND exceeds 20x the median
     of the previous windows (post-arrival, energy only decays —
     Q=infinite, but geometric spreading + sponge).

Writes stability.json next to the file. Exits with code 0 (OK) / 1.
rec layout: n1=receivers, n2=3 comps, n3=time (d3=dt).
"""
import sys, os, re, json

import numpy as np

WIN_S = 0.25
GROWTH_MAX = 20.0


def read_rec(path):
    txt = open(path).read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    n1, n2, n3 = int(g('n1')), int(g('n2')), int(g('n3'))
    dt = g('d3')
    binp = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binp):
        binp = os.path.join(os.path.dirname(os.path.abspath(path)), binp)
    arr = np.fromfile(binp, dtype=np.float32)
    assert arr.size == n1 * n2 * n3, 'size %d != %d' % (arr.size,
                                                         n1 * n2 * n3)
    return arr.reshape(n3, n2, n1), dt


def main():
    path = sys.argv[1]
    arr, dt = read_rec(path)
    nt = arr.shape[0]

    finito = bool(np.isfinite(arr).all())
    wlen = max(1, int(WIN_S / dt))
    nwin = nt // wlen
    wmax = np.array([np.abs(arr[i * wlen:(i + 1) * wlen]).max()
                     for i in range(nwin)])
    imax = int(np.argmax(wmax))
    med_prev = float(np.median(wmax[:-1])) if nwin > 1 else float(wmax[0])
    cresce = bool(imax == nwin - 1 and med_prev > 0 and
                  wmax[-1] / med_prev > GROWTH_MAX)

    ok = finito and not cresce
    rel = dict(ok=ok, finito=finito, crescimento_tardio=cresce,
               nt=nt, dt=dt, win_s=WIN_S,
               max_por_janela=[float('%.4g' % v) for v in wmax],
               janela_do_maximo=imax, n_janelas=nwin)
    out = os.path.join(os.path.dirname(os.path.abspath(path)),
                       'stability.json')
    with open(out, 'w') as f:
        json.dump(rel, f, indent=2)
    print('stability: %s (finite=%s, late_growth=%s, '
          'max in window %d/%d)' % ('OK' if ok else 'FAIL', finito,
                                    cresce, imax + 1, nwin))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
