#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 9.Pilot_Studies/11.q_sr_vs_cfs.py (Q via spectral ratio (SR) vs
frequency shift).

The method is documented in that script.
"""
import csv
import json
import os
import re
import sys

import numpy as np
import repo_paths as RP

from qshift import (tstar_sr, tstar_cfs_match,               # noqa: E402
                    tstar_cfs_gauss, selftest)

SEC = RP.SECTION_F8
SEC05 = os.path.join(RP.PILOT_RESULTS, 'section_F8_dx05')
OUT_DADOS = RP.PILOT_DATA
OUT_FIGS = RP.PILOT_FIGS
os.makedirs(OUT_FIGS, exist_ok=True)
QEFJ = os.path.join(RP.ELASTIC_DATA, 'qef_filter.json')
METR = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
CALJ = os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')
EVJSON = RP.EVENTS_JSON
V_REF = 2500.0
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}
MET = ('sr', 'cfs', 'gauss')


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    n3 = int((re.findall(r'\bn3=(\d+)', txt) or ['1'])[-1])
    d3m = re.findall(r'\bd3=([-\d.eE+]+)', txt)
    d3 = float(d3m[-1]) if d3m else 0.0
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(n3, g('2'),
                                                  g('1')), d3


def ms2(v):
    """s -> ms rounded (None-safe)."""
    return round(1e3 * float(v), 2) if v is not None else None


def env(x):
    """|hilbert| via FFT (pure numpy, as in correct25d)."""
    nf = int(2 ** np.ceil(np.log2(2 * len(x))))
    X = np.fft.fft(x, nf)
    h = np.zeros(nf)
    h[0] = 1.0
    h[1:nf // 2] = 2.0
    h[nf // 2] = 1.0
    return np.abs(np.fft.ifft(X * h)[:len(x)])


def janela_grupo(ve, dt, antes=0.15, depois=0.35, rampa=0.05):
    """Cosine-ramp window centered on the peak of the ELASTIC trace's
    envelope (dominant S/Rayleigh group); the SAME window is applied to
    both twins. `antes` covers the visco's early arrival (~25 ms,
    see 07.validate_solver_2d.py); `depois` covers the dispersive tail."""
    n = len(ve)
    t = np.arange(n) * dt
    tpk = float(np.argmax(env(ve))) * dt
    ramp = lambda u: 0.5 * (1.0 - np.cos(np.pi * np.clip(u, 0.0, 1.0)))
    return (ramp((t - (tpk - antes - rampa)) / rampa) *
            ramp(((tpk + depois + rampa) - t) / rampa))


# =====================================================================
# Part A — FD twins of the section
# =====================================================================
def frente_gemeos(leis_qef):
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        OUT_DADOS, 'section_selection.json')))['escolha']
    s0 = par['s_range_m'][0]
    oz = par['oz_m']
    xsrc, zsrc = par['fonte']['x_grid_m'], par['fonte']['z_grid_m']
    alfa = par['alfa']
    qs_of = {i: alfa * v for i, v in LITO_VS.items()}
    vsg = read_rsf(os.path.join(SEC, 'vs.rsf'))[0][0]
    idg = read_rsf(os.path.join(SEC, 'id.rsf'))[0][0]
    ktopo = np.array([np.nonzero(np.round(idg[j]) > 0)[0][0]
                      if (np.round(idg[j]) > 0).any() else 0
                      for j in range(idg.shape[0])])

    # straight ray clamped below the topo (ratio_vs_futterman convention)
    def tstar_ray(xr, zr):
        d = float(np.hypot(xr - xsrc, zr - zsrc))
        nseg = max(2, int(2 * d))
        tt = np.linspace(0.0, 1.0, nseg)
        jj = np.clip(np.round(xsrc + tt * (xr - xsrc)).astype(int),
                     0, vsg.shape[0] - 1)
        kk = np.clip(np.round(zsrc + tt * (zr - zsrc) - oz).astype(int),
                     0, vsg.shape[1] - 1)
        kk = np.maximum(kk, ktopo[jj] + 1)
        kk = np.clip(kk, 0, vsg.shape[1] - 1)
        ids = np.round(idg[jj, kk]).astype(int)
        vs = vsg[jj, kk]
        qs = np.vectorize(lambda i: qs_of.get(i, qs_of[3]))(ids)
        m = vs > 0
        seg = d / nseg
        return float(np.sum(seg / (vs[m] * qs[m]))), d

    recs = par['receptores']
    dens = [(i, m) for i, m in enumerate(recs)
            if m['tipo'] == 'densa' and m['along_m'] >= 25]

    refs = dict(s_m=[], d_m=[], tstar_ray_ms=[], tstar_lei_ms=[])
    for _, m in dens:
        ts, d = tstar_ray(m['along_m'] - s0, m['z_secao_m'])
        lei = max(0.0, leis_qef['kappa_s'] + leis_qef['dtstar_dd'] * d)
        refs['s_m'].append(m['along_m'])
        refs['d_m'].append(round(d, 1))
        refs['tstar_ray_ms'].append(round(1e3 * ts, 2))
        refs['tstar_lei_ms'].append(round(1e3 * lei, 2))

    configs = dict(
        vm1=(SEC, 'dat_elast_v1.rsf', 'dat_visco_v1.rsf'),
        vm0=(SEC, 'dat_elast.rsf', 'dat_visco.rsf'),
        dx05=(SEC05, 'dat_elast_v1.rsf', 'dat_visco_v1.rsf'))
    curvas, dats = {}, {}
    for cfg, (base, fe, fv) in configs.items():
        de, dt = read_rsf(os.path.join(base, fe))
        dv, _ = read_rsf(os.path.join(base, fv))
        fs = 1.0 / dt
        dats[cfg] = (de, dv, dt, fs)
        cur = {k: [] for k in MET}
        for i, _ in dens:
            ve = -np.gradient(de[:, 0, i], dt)
            vv = -np.gradient(dv[:, 0, i], dt)
            w = janela_grupo(ve, dt)
            ve, vv = ve * w, vv * w
            cur['sr'].append(ms2(tstar_sr(ve, vv, fs, window=False)))
            cur['cfs'].append(ms2(tstar_cfs_match(ve, vv, fs,
                                                  window=False)))
            cur['gauss'].append(ms2(tstar_cfs_gauss(ve, vv, fs,
                                                    window=False)))
        curvas[cfg] = cur

    # medians and comparisons (arrays aligned on `dens`)
    def arr(cfg, k):
        return np.array([np.nan if v is None else v
                         for v in curvas[cfg][k]])

    ray = np.array(refs['tstar_ray_ms'])
    med = {}
    for cfg in configs:
        a_sr, a_cfs, a_g = arr(cfg, 'sr'), arr(cfg, 'cfs'), arr(cfg,
                                                                'gauss')
        m = (np.isfinite(a_sr) & np.isfinite(a_cfs) & (a_sr > 0) &
             (a_cfs > 0))
        med[cfg] = dict(
            n=int(m.sum()),
            sr_ms=round(float(np.nanmedian(a_sr)), 2),
            cfs_ms=round(float(np.nanmedian(a_cfs)), 2),
            gauss_ms=round(float(np.nanmedian(a_g)), 2),
            razao_cfs_sr=round(float(np.median(a_cfs[m] / a_sr[m])), 3),
            dex_cfs_vs_sr=round(float(np.median(
                np.log10(a_cfs[m] / a_sr[m]))), 3),
            dex_sr_vs_ray=round(float(np.nanmedian(
                np.log10(a_sr[m] / ray[m]))), 3),
            dex_cfs_vs_ray=round(float(np.nanmedian(
                np.log10(a_cfs[m] / ray[m]))), 3))
    m5 = (np.isfinite(arr('vm1', 'sr')) & (arr('vm1', 'sr') > 0) &
          np.isfinite(arr('dx05', 'sr')) & (arr('dx05', 'sr') > 0))
    med['dx05_vs_vm1_med_abs_dex_sr'] = round(float(np.nanmedian(np.abs(
        np.log10(arr('dx05', 'sr')[m5] / arr('vm1', 'sr')[m5])))), 3)

    # t*(d) laws on the dense line (s>=100 m: outside the source/near-
    # field zone) — comparison AT THE LAW LEVEL, like Part B; the law
    # of t*_ray itself is the ground truth of the medium model
    d_arr = np.array(refs['d_m'])
    s_arr = np.array(refs['s_m'])
    msel = s_arr >= 100.0
    leis_gem = dict(ray=lei_fit(d_arr[msel], 1e-3 * ray[msel]))
    for cfg in configs:
        leis_gem[cfg] = {}
        for k in MET:
            a = arr(cfg, k)
            mm = msel & np.isfinite(a)
            leis_gem[cfg][k] = lei_fit(d_arr[mm], 1e-3 * a[mm])

    # stations (vm1 and vm0)
    est = []
    for i, e in enumerate(sel['estacoes']):
        ts, d = tstar_ray(e['along_m'] - s0, e['z_secao_m'])
        lei = max(0.0, leis_qef['kappa_s'] + leis_qef['dtstar_dd'] * d)
        row = dict(estacao=e['nome'], d_m=round(d, 1),
                   near_field=bool(d < 100),
                   tstar_ray_ms=round(1e3 * ts, 2),
                   tstar_lei_ms=round(1e3 * lei, 2))
        for cfg in ('vm1', 'vm0'):
            de, dv, dt, fs = dats[cfg]
            ve = -np.gradient(de[:, 0, i], dt)
            vv = -np.gradient(dv[:, 0, i], dt)
            w = janela_grupo(ve, dt)
            ve, vv = ve * w, vv * w
            for k, f in (('sr', tstar_sr), ('cfs', tstar_cfs_match),
                         ('gauss', tstar_cfs_gauss)):
                row['%s_%s_ms' % (k, cfg)] = ms2(f(ve, vv, fs,
                                                   window=False))
        est.append(row)
        print('%s d=%3.0f%s | ray=%5.1f law=%5.1f | vm1: SR=%5.1f '
              'CFS=%5.1f Gauss=%5.1f ms'
              % (row['estacao'], d, '*NF' if row['near_field'] else '  ',
                 row['tstar_ray_ms'], row['tstar_lei_ms'],
                 row['sr_vm1_ms'], row['cfs_vm1_ms'],
                 row['gauss_vm1_ms']))
    return dict(refs=refs, curvas=curvas, medianas=med, leis=leis_gem,
                estacoes=est)


# =====================================================================
# Part B — field x synthetic-1m pairs (paper's Q_ef law)
# =====================================================================
def lei_fit(dd, tt):
    c1, c0 = np.polyfit(dd, tt, 1)
    Q = 1.0 / (c1 * V_REF) if c1 > 0 else None
    return dict(kappa_s=round(float(c0), 5), dtstar_dd=float(c1),
                Q_ef=round(float(Q), 1) if Q else None, n=len(dd))


def frente_campo(qef):
    from stf_transfer import AREAS, load_field, syn_V_on_field
    ev_cfg = json.load(open(EVJSON))
    dist_of = {}
    for r in csv.DictReader(open(METR)):
        if r['comp'] == 'V' and r['config'] == '1m':
            dist_of[(r['evkey'], r['serial'])] = float(r['dist_m'])
    sr_prev = {(p['ev'], p['rec']): p['tstar'] for p in qef['pares']}

    pares = []
    for area, (events, _) in AREAS.items():
        for ev in events:
            field = load_field(ev, ev_cfg)
            for serial in field:
                try:
                    xf, xs, fs = syn_V_on_field(ev, serial, field)
                except StopIteration:
                    continue
                ts_sr = tstar_sr(xs, xf, fs)      # ref=synth., obs=field
                if ts_sr is None:
                    continue
                d = dist_of.get((ev, serial))
                if d is None:
                    continue
                pares.append(dict(
                    area=area, ev=ev, rec=serial, dist=d,
                    sr_ms=ms2(ts_sr),
                    cfs_ms=ms2(tstar_cfs_match(xs, xf, fs)),
                    gauss_ms=ms2(tstar_cfs_gauss(xs, xf, fs)),
                    sr_prev_ms=ms2(sr_prev.get((ev, serial)))))
    dch = [abs(p['sr_ms'] - p['sr_prev_ms']) for p in pares
           if p['sr_prev_ms'] is not None]
    sanity = round(float(np.median(dch)), 3) if dch else None
    print('field: %d pairs; sanity |t*_SR - qef_filter| median = %s ms '
          '(n=%d)' % (len(pares), sanity, len(dch)))

    leis = {}
    for met in MET:
        leis[met] = {}
        for scope in list(AREAS) + ['GLOBAL']:
            sub = [(p['dist'], 1e-3 * p[met + '_ms']) for p in pares
                   if p[met + '_ms'] is not None and
                   (scope == 'GLOBAL' or p['area'] == scope)]
            if len(sub) < 4:
                continue
            dd, tt = np.array(sub).T
            leis[met][scope] = lei_fit(dd, tt)
        g = leis[met]['GLOBAL']
        print('  GLOBAL law %-5s: kappa=%5.1f ms, dt*/dd=%.2e s/m '
              '-> Q_ef=%s (n=%d)'
              % (met, 1e3 * g['kappa_s'], g['dtstar_dd'],
                 g['Q_ef'], g['n']))

    # alfa sensitivity (REPORTED, nothing recalibrated):
    # alfa = S_por_m/slope  =>  alfa_met = alfa_SR * slope_SR/slope_met
    cal = json.load(open(CALJ))
    anc = cal['ancora']
    sens = dict(alfa_sr=anc['alfa'], slope_sr=anc['slope_global'],
                Qs_sr=cal['Qs'])
    for met in ('cfs', 'gauss'):
        sl = leis[met]['GLOBAL']['dtstar_dd']
        if sl > 0:
            fator = anc['slope_global'] / sl
            sens['alfa_' + met] = round(anc['alfa'] * fator, 6)
            sens['Qs_' + met] = {k: round(v * fator, 1)
                                 for k, v in cal['Qs'].items()}
            sens['fator_' + met] = round(fator, 3)
    return dict(n=len(pares), sanity_med_abs_dsr_ms=sanity, leis=leis,
                sens_alfa=sens, pares=pares)
