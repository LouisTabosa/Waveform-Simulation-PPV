#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
23.surface_imprint.py — spectral imprint of clamped air
============================================================================

Question: how much of the measured dt*/dd (field vs synthetic
with clamped air) is an artifact of the surface scheme? Measures t*_SR
between elast_vm0 (clamped) and elast_vm1 (traction-free) along the
F8 dense line (132 rec):
  t*_scheme(r) = tstar_sr(ref=vm1, obs=vm0)  [>0: clamped air more
  "attenuated" than the true surface]
and the SLOPE of t*_scheme with distance along the line — only the
slope would contaminate the dt*/dd (4.37e-2 ms/m in the field).

Output: RESULTS/data/surface_imprint.json
Usage: 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/23.surface_imprint.py"
============================================================================
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')

from reference_event import read_rsf                    # noqa: E402
from loao_chain import band_filter         # noqa: E402
from qshift import tstar_sr                           # noqa: E402

DT = 1e-4
SLOPE_CAMPO_MS_M = 4.374873854177427e-2   # dt*/dd global (ms/m)


def main():
    run = os.path.join(RP.VISCO_RUNS, '2023_F8')
    par3 = json.load(open(os.path.join(run, 'par3d.json')))
    sx, sy = par3['fonte']['x_m'], par3['fonte']['y_m']
    d0 = read_rsf(os.path.join(run, 'dat_elast_vm0.rsf'))
    d1 = read_rsf(os.path.join(run, 'dat_elast_vm1.rsf'))
    fs = 1.0 / DT
    ts, dist = [], []
    for i in range(d0.shape[2]):
        v0 = band_filter(-np.gradient(d0[:, 0, i], DT), fs)
        v1 = band_filter(-np.gradient(d1[:, 0, i], DT), fs)
        t = tstar_sr(v1, v0, fs)        # ref = true surface
        if t is None:
            continue
        r = par3['receptores'][i]
        ts.append(1e3 * t)
        dist.append(float(np.hypot(r['x_m'] - sx, r['y_m'] - sy)))
    ts, dist = np.array(ts), np.array(dist)
    m = dist > 0
    slope, inter = np.polyfit(dist[m], ts[m], 1)   # ms/m
    out = dict(n=int(m.sum()),
               tstar_scheme_med_ms=round(float(np.median(ts[m])), 2),
               tstar_scheme_iqr_ms=[round(float(q), 2) for q in
                                    np.percentile(ts[m], [25, 75])],
               slope_ms_m=round(float(slope), 4),
               slope_campo_ms_m=SLOPE_CAMPO_MS_M,
               fracao_da_lei=round(float(slope / SLOPE_CAMPO_MS_M),
                                   3))
    print('scheme imprint (n=%d): t* med %.2f ms (IQR %s), '
          'slope %.4f ms/m = %.1f%% of the field law'
          % (out['n'], out['tstar_scheme_med_ms'],
             out['tstar_scheme_iqr_ms'], out['slope_ms_m'],
             100 * out['fracao_da_lei']))
    os.makedirs(RP.PILOT_DATA, exist_ok=True)
    pj = os.path.join(RP.PILOT_DATA, 'surface_imprint.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
