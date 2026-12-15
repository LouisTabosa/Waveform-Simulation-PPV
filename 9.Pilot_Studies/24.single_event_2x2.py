#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
24.single_event_2x2.py — attribution of the far-field gain in area D
============================================================================

Three corners of the F5 2×2 (visco_vm0 is not used): field vs
  e0 = elast_vm0 (paper's rec_model)  |  e1 = elast_vm1 (traction-free surface)
  v1 = visco_vm1
Standard chain (V, 2-40 band): corr per station + Spearman of PPV.
Answers: is the ×6.7 far-field gain in F5 due to the SURFACE or to
ATTENUATION?

Output: RESULTS/data/f5_corner.json
Usage: 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/24.single_event_2x2.py"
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

from loao_chain import band_filter          # noqa: E402
from stf_transfer import load_field, corr_frozen       # noqa: E402
from reference_event import read_rsf, on_field           # noqa: E402

LOTE = RP.BASELINE_1M
EVJSON = RP.EVENTS_JSON
DT = 1e-4


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    run = os.path.join(RP.VISCO_RUNS, '2023_F5')
    par3 = json.load(open(os.path.join(run, 'par3d.json')))
    campo = load_field('2023_F5', json.load(open(EVJSON)))
    dats = dict(
        e0=read_rsf(os.path.join(LOTE, '2023_F5', 'rec_model.rsf')),
        e1=read_rsf(os.path.join(run, 'dat_elast_vm1.rsf')),
        v1=read_rsf(os.path.join(run, 'dat_visco_vm1.rsf')))
    fs = 1.0 / DT
    t3 = np.arange(15001) * DT

    def vee(dat, i):
        return band_filter(-np.gradient(dat[:, 0, i], DT), fs)

    rows, ppv_f = [], []
    ppv = {k: [] for k in dats}
    for j, r in enumerate(par3['receptores']):
        fd = next((f for f in campo.values()
                   if abs(r['x_m'] - f['xm']) < 1.0
                   and abs(r['y_m'] - f['ym']) < 1.0), None)
        if fd is None:
            continue
        row = dict(dist_m=round(r.get('dist3d_m', -1), 1))
        ppv_f.append(float(np.abs(fd['V']).max()))
        for k, dat in dats.items():
            v = vee(dat, j)
            xf, xs, fs2 = on_field(v, t3, fd)
            row['corr_' + k] = round(corr_frozen(xf, xs, fs2), 3)
            ppv[k].append(float(np.abs(v).max()))
        rows.append(row)
    out = dict(estacoes=rows,
               corr_med={k: round(float(np.median(
                   [r['corr_' + k] for r in rows])), 3) for k in dats},
               spearman={k: round(spearman(ppv_f, ppv[k]), 3)
                         for k in dats},
               far=max(rows, key=lambda r: r['dist_m']))
    print('F5 (n=%d): corr med e0/e1/v1 = %(e0)s/%(e1)s/%(v1)s'
          % dict(out['corr_med'], **{'': len(rows)})
          if False else
          'F5 (n=%d): corr med e0=%.3f e1=%.3f v1=%.3f | Spearman '
          'e0=%.3f e1=%.3f v1=%.3f | far(%.0f m) corr %.3f/%.3f/%.3f'
          % (len(rows), out['corr_med']['e0'], out['corr_med']['e1'],
             out['corr_med']['v1'], out['spearman']['e0'],
             out['spearman']['e1'], out['spearman']['v1'],
             out['far']['dist_m'], out['far']['corr_e0'],
             out['far']['corr_e1'], out['far']['corr_v1']))
    os.makedirs(RP.PILOT_DATA, exist_ok=True)
    with open(os.path.join(RP.PILOT_DATA, 'single_event_2x2.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ f5_corner.json')


if __name__ == '__main__':
    main()
