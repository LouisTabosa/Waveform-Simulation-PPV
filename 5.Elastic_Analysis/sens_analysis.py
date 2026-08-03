#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sens_analysis — post-processing of the sensitivity runs:
B1 Vs±10% and B2 isotropic source, all 1 m,
signature shot, Ricker f0fit (10.05 Hz), same geometry.

B1 (kernels 2_vs090 / 2_vs110 vs 2_f0fit):
  (a) re-deconvolved STF (ε=1e-2, 3 nearby stations, windowed stack,
      same chain as wl_sens_stf.py) → corr with the nominal kernel's STF;
  (b) field×synthetic V corr per station (7) → median per run;
  (c) t* per pair (spectral ratio 4-30 Hz, 1 Hz smoothing, same recipe
      as qef_filter.py) → fit t*(d)=κ+d/(v_ref·Q) → event 2 Q_ef per
      run (v_ref=2500 m/s);
  (d) field/synthetic PPV amplitude factor (V), median relative to the
      nominal run.
B2 (2_iso vs 2_f0fit vs field):
  component ratios R/V and T/V (PPV, 2-40 Hz band), medians across the
  7 stations; field from segments_signature/ (Long≈R, Tran≈T).

Output: RESULTS/data/sens_analysis.json (consumed by the manuscript
pipeline, not distributed). Deterministic.
Usage: ../0.Environment/run_madagascar.sh "python3 .../sens_analysis.py"
"""
import json
import os

import numpy as np

import wl_sens_stf as wl

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
RUNS = ['f0fit', 'vs090', 'vs110']
BAND_FIT = (4.0, 30.0)
SMOOTH_HZ = 1.0
V_REF = 2500.0


def carrega_run(tag):
    wl.F0FIT['dir'] = os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants', '2_ricker20_%s' % tag)
    return wl.carrega()


def tstar_of_pair(xf, xs, fs):
    n = int(2 ** np.ceil(np.log2(len(xf))))
    F = np.abs(np.fft.rfft(xf * np.hanning(len(xf)), n))
    S = np.abs(np.fft.rfft(xs * np.hanning(len(xs)), n))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    df = fr[1] - fr[0]
    k = max(1, int(round(SMOOTH_HZ / df)))
    F = np.convolve(F, np.ones(k) / k, 'same')
    S = np.convolve(S, np.ones(k) / k, 'same')
    m = (fr >= BAND_FIT[0]) & (fr <= BAND_FIT[1]) & \
        (S > 0.05 * S.max()) & (F > 0)
    if m.sum() < 10:
        return None
    b, a = np.polyfit(fr[m], np.log(F[m] / S[m]), 1)
    return float(-b / np.pi)


def dists(tag):
    geo = json.load(open(os.path.join(
        SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants',
        '2_ricker20_%s' % tag, 'geometry_effective.json')))
    return geo


def main():
    out = {}
    field, _ = carrega_run('f0fit')

    # ---------------- B1: STF, corr, t*/Qef, amplitude ----------------
    syn = {}
    for tag in RUNS:
        _, syn[tag] = carrega_run(tag)
    stf = {tag: wl.stf_stack(field, syn[tag], wl.REF_W)[1] for tag in RUNS}
    out['stf_corr_vs_base'] = {
        tag: round(wl.xcorr_max(stf[tag], stf['f0fit']), 3)
        for tag in ('vs090', 'vs110')}

    geo = dists('f0fit')
    dist_by_serial = {}
    for r in geo['receivers']:
        serial = next(s for s, fd in field.items()
                      if abs(fd['m']['xlsx_geo']['xm'] - r['x_m']) < 1.0
                      and abs(fd['m']['xlsx_geo']['ym'] - r['y_m']) < 1.0)
        dist_by_serial[serial] = r['dist3d_m']

    corrs, qefs, amps = {}, {}, {}
    for tag in RUNS:
        cc, ts, aa = [], [], []
        for serial, fd in field.items():
            xf, xs = fd['V'], syn[tag][serial]
            cc.append(wl.xcorr_max(xf, xs))
            t = tstar_of_pair(xf, xs, fd['fs'])
            if t is not None:
                ts.append((dist_by_serial[serial], t))
            aa.append(np.abs(xf).max() / np.abs(xs).max())
        corrs[tag] = round(float(np.median(cc)), 3)
        d = np.array([p[0] for p in ts])
        t = np.array([p[1] for p in ts])
        slope, kap = np.polyfit(d, t, 1)
        qefs[tag] = dict(qef=round(1.0 / (V_REF * slope), 2),
                         kappa_ms=round(1e3 * kap, 2), n=len(ts))
        amps[tag] = float(np.median(aa))
    out['corr_med'] = corrs
    out['qef_e2'] = qefs
    out['amp_ratio_vs_base'] = {
        tag: round(amps[tag] / amps['f0fit'], 3)
        for tag in ('vs090', 'vs110')}
    print('B1 — Vs±10% (event 2, nominal kernel = f0fit):')
    print('  corr STF stack vs base:', out['stf_corr_vs_base'])
    print('  median field×syn corr:', corrs)
    print('  Qef_E2 per run:', {t: qefs[t]['qef'] for t in RUNS},
          ' kappa_ms:', {t: qefs[t]['kappa_ms'] for t in RUNS})
    print('  amplitude factor rel. to base:', out['amp_ratio_vs_base'])

    # ---------------- B2: R/T/V components (iso vs σzz vs field) -----
    def syn_components(tag):
        """PPV 2-40 Hz band per V,R,T component per station."""
        rdir = os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants',
                            '2_ricker20_%s' % tag)
        geo = json.load(open(os.path.join(rdir,
                                          'geometry_effective.json')))
        data, (n1, n2, n3) = wl.read_rsf(
            os.path.join(rdir, 'rec_model.rsf'))
        rec3 = data.reshape(n3, n2, n1)
        sx = geo['source']['x_m']
        sy = geo['source']['y_m']
        fs = 1.0 / wl.DT_SIM
        outc = {}
        for r in geo['receivers']:
            dx, dy = r['x_m'] - sx, r['y_m'] - sy
            h = np.hypot(dx, dy)
            cph, sph = dx / h, dy / h
            vz = wl.band_filter(-np.gradient(rec3[:, 0, r['idx']],
                                             wl.DT_SIM), fs)
            vx = wl.band_filter(np.gradient(rec3[:, 1, r['idx']],
                                            wl.DT_SIM), fs)
            vy = wl.band_filter(np.gradient(rec3[:, 2, r['idx']],
                                            wl.DT_SIM), fs)
            vr = vx * cph + vy * sph
            vt = -vx * sph + vy * cph
            outc[r['idx']] = dict(V=np.abs(vz).max(),
                                  R=np.abs(vr).max(),
                                  T=np.abs(vt).max())
        return outc

    comp = {tag: syn_components(tag) for tag in ('f0fit', 'iso')}
    fld = {}
    segdir = wl.SEGDIR
    for rec, m in {m['rec']: m for m in json.load(
            open(os.path.join(segdir, 'index.json')))
            if m['blast'] == 'Signature'}.items():
        d = np.genfromtxt(os.path.join(segdir, '%s_Signature.csv' % rec),
                          delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        fld[rec] = {k: float(np.abs(wl.band_filter(
            d[c] - d[c].mean(), fs)).max())
            for k, c in (('V', 'Vert_mmps'), ('R', 'Long_mmps'),
                         ('T', 'Tran_mmps'))}
    rv = {'field': [v['R'] / v['V'] for v in fld.values()]}
    tv = {'field': [v['T'] / v['V'] for v in fld.values()]}
    for tag in ('f0fit', 'iso'):
        rv[tag] = [v['R'] / v['V'] for v in comp[tag].values()]
        tv[tag] = [v['T'] / v['V'] for v in comp[tag].values()]
    out['rv_med'] = {k: round(float(np.median(v)), 2)
                     for k, v in rv.items()}
    out['tv_med'] = {k: round(float(np.median(v)), 2)
                     for k, v in tv.items()}
    print('B2 — component ratios (median, 7 stations):')
    print('  R/V:', out['rv_med'])
    print('  T/V:', out['tv_med'])

    with open(os.path.join(DADOS, 'sens_analysis.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('✓ RESULTS/data/sens_analysis.json')


if __name__ == '__main__':
    main()
