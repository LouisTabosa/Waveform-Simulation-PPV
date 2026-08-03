#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
verify_delivered_tstar.py — Stage 5: does the solver deliver the
attenuation it was calibrated with?
============================================================================

The reference tier gets its attenuation from a single scalar, alpha,
anchored to the field's measured dt*/dd slope. But a standard linear
solid with ONE relaxation mechanism has a Q(f) that is exact only at
the reference frequency F0 and rises away from it, meaning less
attenuation off-centre. Inside the estimator's band the slope the
solver actually delivers could therefore fall short of the nominal
one. This script measures whether it does.

Three measurements, no new simulation:

  T (theory)  the delivered/nominal ratio the spectral-ratio estimator
              should return given the SLS Q(f) shape, over the
              estimator band;
  A (clean)   the dense receiver line of the anchor event: t* by
              spectral ratio between the clamped elastic and clamped
              viscoelastic twins, receiver by receiver. Both share the
              SAME surface, so only attenuation differs; the slope of
              t* against distance is the delivered slope;
  B (corpus)  the field-matched pairs: t* between the paper's elastic
              reference and the viscoelastic tier. This one also
              carries the free-surface change, so it is the confounded
              version of the same measurement, reported for all pairs
              and for the far subset the calibration used.

Reading: a delivered slope close to the nominal one closes the loop;
a slope near two thirds of it would confirm the SLS shortfall.

Output: RESULTS/stage5/data/delivered_tstar.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/verify_delivered_tstar.py"
============================================================================
"""
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, VE)
sys.path.insert(0, SCRIPT_DIR)
from stage0_futterman_loao import read_rsf, AREA_OF_EV  # noqa: E402
from analyze_corpus_visco import (                      # noqa: E402
    fontes_do_evento, EVENTOS, CHARGE_E2)
from multires_analysis import velocity_3c                # noqa: E402
from qshift import tstar_sr, BAND                       # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
CAL = json.load(open(os.path.join(VE, 'RESULTS', 'stage1', 'data',
                                  'calibrate_alpha.json')))
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
DT = 1e-4
FS = 1.0 / DT
# unit L04 (the cap rock): carries 100% of the far paths
Q_CAP = CAL['Qs']['L04']


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    return float(b), float(y.mean() - b * x.mean())


def teoria(F0, Q0, band=BAND):
    """delivered/nominal slope ratio of the spectral-ratio estimator
    over a one-mechanism SLS."""
    tso = 1.0 / (2 * np.pi * F0)
    r = (Q0 + 1.0) / (Q0 - 1.0)
    te = r * tso
    f = np.linspace(band[0], band[1], 401)
    w = 2 * np.pi * f
    Qf = (1.0 + w ** 2 * te * tso) / (w * (te - tso))
    # ln-ratio per unit of constant t*: -pi f Q0/Q(f); the estimator
    # fits a straight line in f
    b_ent, _ = ols(f, -np.pi * f * Q0 / Qf)
    b_nom, _ = ols(f, -np.pi * f * np.ones_like(f))
    return float(b_ent / b_nom), {'%g' % ff: round(float(np.interp(
        ff, f, Qf)), 1) for ff in (4, 8, 12.3, 20, 30, 40)}


def linha_densa_f8():
    """t* per receiver on the dense line: the clamped pair (attenuation
    alone) and the free-surface pair (both branches under the true
    surface)."""
    run = os.path.join(E3, 'runs', '2023_F8')
    par3 = json.load(open(os.path.join(run, 'par3d.json')))
    recs = par3['receptores']
    src = par3['fonte']
    for r in recs:
        if 'dist3d_m' not in r:
            r['dist3d_m'] = float(np.sqrt(
                (r['x_m'] - src['x_m']) ** 2
                + (r['y_m'] - src['y_m']) ** 2
                + (r['z_m'] - src['z_m']) ** 2))
    out = {}
    for tag, a, b in (('vm0', 'dat_elast_vm0', 'dat_visco_vm0'),
                      ('vm1', 'dat_elast_vm1', 'dat_visco_vm1')):
        ra, _ = read_rsf(os.path.join(run, a + '.rsf'))
        rb, _ = read_rsf(os.path.join(run, b + '.rsf'))
        ds, ts = [], []
        for j, r in enumerate(recs):
            va = velocity_3c(ra, DT, j)
            vb = velocity_3c(rb, DT, j)
            t = tstar_sr(va[0], vb[0], FS)
            if t is not None:
                ds.append(r['dist3d_m'])
                ts.append(t)
        ds, ts = np.array(ds), np.array(ts)
        slope, inter = ols(ds, ts)
        m = ds >= 200.0                      # far part of the line
        slope_far, _ = ols(ds[m], ts[m])
        out[tag] = dict(n=len(ds), slope=float('%.3g' % slope),
                        slope_far_ge200=float('%.3g' % slope_far),
                        intercept_ms=round(1000 * inter, 1),
                        d_min=round(float(ds.min()), 0),
                        d_max=round(float(ds.max()), 0))
    return out


def corpus():
    """t* between the reference elastic run and the viscoelastic
    tier, on the field-matched pairs."""
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2
    ds, ts, far = [], [], []
    for ev in EVENTOS:
        p_el, p_vi, geo = fontes_do_evento(ev)
        re_, _ = read_rsf(p_el)
        rv_, _ = read_rsf(p_vi)
        for r in geo['receivers']:
            j = r['idx']
            t = tstar_sr(velocity_3c(re_, DT, j)[0],
                         velocity_3c(rv_, DT, j)[0], FS)
            if t is None:
                continue
            d = r['dist3d_m']
            ds.append(d)
            ts.append(t)
            far.append(AREA_OF_EV[ev] != 'E2_2106'
                       and d / np.sqrt(charge[ev]) >= 10.0)
    ds, ts, far = np.array(ds), np.array(ts), np.array(far)
    slope, inter = ols(ds, ts)
    slope_f, _ = ols(ds[far], ts[far])
    return dict(n=len(ds), slope=float('%.3g' % slope),
                slope_far_bd=float('%.3g' % slope_f),
                n_far_bd=int(far.sum()),
                intercept_ms=round(1000 * inter, 1))


def main():
    alvo = CAL['ancora']['slope_global']
    F0 = 1.0 / (2 * np.pi * json.load(open(os.path.join(
        E3, 'runs', '2023_F8', 'par3d.json')))['tauo_s'])
    razao_t, qf = teoria(F0, Q_CAP)
    print('target (field): dt*/dd = %.3g s/m  |  F0=%.1f Hz  '
          'Q(F0)=%.1f' % (alvo, F0, Q_CAP))
    print('T) one-mechanism SLS theory: Q(f) = %s' % qf)
    print('  expected delivered/nominal ratio in band %s: %.2f  '
          '(=> slope esperado %.3g s/m)'
          % (str(BAND), razao_t, razao_t * alvo))
    print('\nA) dense line (attenuation alone, same surface):')
    f8 = linha_densa_f8()
    for tag, r in f8.items():
        print('  %s: n=%d (%.0f-%.0f m) slope=%.3g s/m | far>=200m '
              '%.3g | intercepto %.1f ms'
              % (tag, r['n'], r['d_min'], r['d_max'], r['slope'],
                 r['slope_far_ge200'], r['intercept_ms']))
    print('\nB) corpus pairs (also carries the free-surface change):')
    co = corpus()
    print('  n=%d slope=%.3g s/m | far B-D (n=%d) %.3g | intercept '
          '%.1f ms' % (co['n'], co['slope'], co['n_far_bd'],
                       co['slope_far_bd'], co['intercept_ms']))
    ent = f8['vm0']['slope_far_ge200']
    print('\nVERDICT: delivered(clean, far)/target = %.2f  '
          '(theory predicted %.2f)' % (ent / alvo, razao_t))
    out = dict(_comment='The dt*/dd slope the one-mechanism SLS tier '
                        'actually delivers, measured with the SAME '
                        'estimator used for the calibration, on '
                        'existing synthetics.',
               alvo_campo_s_per_m=float('%.4g' % alvo),
               F0_hz=round(F0, 2), Q_F0=Q_CAP,
               teoria=dict(razao_entregue_nominal=round(razao_t, 3),
                           Qf=qf),
               f8_linha_densa=f8, corpus=co,
               razao_medida_alvo=round(ent / alvo, 3))
    pj = os.path.join(E5, 'data', 'delivered_tstar.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
