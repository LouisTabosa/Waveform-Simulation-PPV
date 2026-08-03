#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
phase_dependent_cef.py — Stage 2: 2.5D correction with PER-PHASE c_ef vs a
single c_ef
============================================================================

Re-evaluates V4 (elastic section vm0 vs the paper's 3D rec_model, 6
stations) with two variants of the line→point correction:

  single : c_ef = r/t_envelope_peak (as in the original V4);
  phases : P window with c_P = r/t_P (clamped ray, ∫ds/vp) and the rest
          (S/Rayleigh) with the envelope's c_ef; split at (t_P+t_S)/2.

Metrics identical to V4 (aligned corr ±100 ms, envelope corr, scale
residual with far-field global scale).

Outputs: RESULTS/stage2/data/phase_dependent_cef.json (+ prints)
Usage: 0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage2/phase_dependent_cef.py"
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, SCRIPT_DIR)
from correct25d import (corrige_25d, corrige_25d_fases,      # noqa: E402
                        c_ef_envelope)
from validate_stage2 import read_dat, band_filter              # noqa: E402

SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
RES_REMOTO = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
DT = 1e-4


def read_grid(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    return np.fromfile(binf, dtype='<f4').reshape(g('2'), g('1'))


def alinha_corr(a, b, max_lag_s=0.10):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    nb = int(max_lag_s / DT)
    cc = np.correlate(a, b, 'full')
    lag = int(np.argmax(cc[n - 1 - nb:n + nb])) - nb
    bs = np.zeros(n)
    if lag >= 0:
        bs[lag:] = b[:n - lag]
    else:
        bs[:n + lag] = b[-lag:]
    return float(np.corrcoef(a, bs)[0, 1]), lag * DT


def main():
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data', 'section_selection.json')))['escolha']
    d2 = read_dat(os.path.join(SEC, 'dat_elast.rsf'))
    rec3 = read_dat(os.path.join(RES_REMOTO, par['evento'],
                                 'rec_model.rsf'))
    geo = json.load(open(os.path.join(RES_REMOTO, par['evento'],
                                      'geometry_effective.json')))
    sxy = np.array([geo['source']['x_m'], geo['source']['y_m']])
    fs = 1.0 / DT
    nt = d2.shape[0]
    s0 = par['s_range_m'][0]
    xsrc, zsrc = par['fonte']['x_grid_m'], par['fonte']['z_grid_m']
    oz = par['oz_m']

    vpg = read_grid(os.path.join(SEC, 'vp.rsf'))
    vsg = read_grid(os.path.join(SEC, 'vs.rsf'))
    idg = read_grid(os.path.join(SEC, 'id.rsf'))
    ktopo = np.array([np.nonzero(np.round(idg[j]) > 0)[0][0]
                      if (np.round(idg[j]) > 0).any() else 0
                      for j in range(idg.shape[0])])

    def tempos_ray(xr, zr):
        d = float(np.hypot(xr - xsrc, zr - zsrc))
        nseg = max(2, int(2 * d))
        tt = np.linspace(0.0, 1.0, nseg)
        jj = np.clip(np.round(xsrc + tt * (xr - xsrc)).astype(int),
                     0, vpg.shape[0] - 1)
        kk = np.clip(np.round(zsrc + tt * (zr - zsrc) - oz).astype(int),
                     0, vpg.shape[1] - 1)
        kk = np.maximum(kk, ktopo[jj] + 1)
        kk = np.clip(kk, 0, vpg.shape[1] - 1)
        vp, vs = vpg[jj, kk], vsg[jj, kk]
        m = vp > 0
        seg = d / nseg
        return (float(np.sum(seg / vp[m])), float(np.sum(seg / vs[m])), d)

    casos = []
    for i, e in enumerate(sel['estacoes']):
        r = e['dist3d_m']
        v2 = -np.gradient(d2[:nt, 0, i], DT)
        tP, tS, d_ray = tempos_ray(e['along_m'] - s0, e['z_secao_m'])
        cenv = c_ef_envelope(v2, DT, r)
        cP = d_ray / tP
        v25u = band_filter(corrige_25d(v2, DT, r, cenv), fs)
        v25f = band_filter(corrige_25d_fases(
            v2, DT, r, cP, cenv, 0.5 * (tP + tS)), fs)
        k = e['idx']
        vz = np.gradient(rec3[:, 0, k], DT)
        v3 = band_filter(-vz, fs)
        ccu, _ = alinha_corr(v3, v25u)
        ccf, _ = alinha_corr(v3, v25f)
        su = float(np.abs(v3).max() / np.abs(v25u).max())
        sf = float(np.abs(v3).max() / np.abs(v25f).max())
        casos.append(dict(estacao=e['nome'], r=r, c_P=round(cP, 0),
                          c_env=round(cenv, 0),
                          t_split_s=round(0.5 * (tP + tS), 3),
                          corr_unica=round(ccu, 3),
                          corr_fases=round(ccf, 3),
                          escala_unica=su, escala_fases=sf,
                          near_field=bool(r < 100)))
    farf = [c for c in casos if not c['near_field']]
    for nome in ('unica', 'fases'):
        esc = float(np.median([c['escala_' + nome] for c in farf]))
        for c in casos:
            c['residuo_' + nome] = round(c['escala_' + nome] / esc, 3)
    for c in casos:
        c['escala_unica'] = round(c['escala_unica'], 4)
        c['escala_fases'] = round(c['escala_fases'], 4)
        print('%s r=%3.0f%s cP=%4.0f cEnv=%4.0f | corr %5.2f -> %5.2f | '
              'res %.2f -> %.2f'
              % (c['estacao'], c['r'], '*NF' if c['near_field'] else '  ',
                 c['c_P'], c['c_env'], c['corr_unica'], c['corr_fases'],
                 c['residuo_unica'], c['residuo_fases']))

    def spread(nome):
        rr = [c['residuo_' + nome] for c in farf]
        return float(np.max(rr) / np.min(rr))
    res = dict(casos=casos,
               far_corr_med_unica=round(float(np.median(
                   [c['corr_unica'] for c in farf])), 3),
               far_corr_med_fases=round(float(np.median(
                   [c['corr_fases'] for c in farf])), 3),
               far_spread_res_unica=round(spread('unica'), 2),
               far_spread_res_fases=round(spread('fases'), 2))
    print('far-field: corr med %.3f -> %.3f | spread residual ×%.2f -> ×%.2f'
          % (res['far_corr_med_unica'], res['far_corr_med_fases'],
             res['far_spread_res_unica'], res['far_spread_res_fases']))
    with open(os.path.join(OUT_DADOS, 'phase_dependent_cef.json'), 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ phase_dependent_cef.json')


if __name__ == '__main__':
    main()
