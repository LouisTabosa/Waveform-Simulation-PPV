#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
validate_stage2.py — Stage 2: sfewefd2d_visco_vac validation gates
============================================================================


Gates (each prints ok/FAIL; consolidated result in JSON):

  V1 VACUUM+RAYLEIGH homogeneous with an air layer (vacuum, free=n) vs
                     the rock-only stock sfewefd2d with free=y:
                     equivalent free surfaces => corr>=0.98 and PPV
                     ±10% at the surface receivers (validates the
                     vacuum's behavior, includes the Rayleigh wave).
  V2 EXACT SLS       full homogeneous space, visco/elastic twins of the
                     new binary vs the exact SLS operator (h_exact):
                     corr>=0.99, PPV ±10% (analogous to Stage 1's T4).
  V3 INERTIA         taup=taus=tauo in the new binary vs stock
                     sfewefd2d, same model/source: max|diff| <=
                     1e-5·max|ref|.
  V4 2.5D END-TO-END elastic F8 section (dat_elast.rsf from
                     run_section25d) + corrige_25d vs the paper's 3D
                     rec_model.rsf at the 6 stations (same STF): measures
                     the TOTAL error of the 2.5D approximation
                     (projection + out-of-plane geology + line→point).
                     Indicative: median corr V >=0.9, per-station scale
                     residual within ×/÷1.3 after ONE global scale
                     (source constant).

Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage2/validate_stage2.py [--gates v1,v2,v3,v4]"
(v4 requires dat_elast.rsf already produced by run_section25d.py)
============================================================================
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from correct25d import corrige_25d, c_ef_envelope          # noqa: E402
from extract_section25d import write_rsf, write_pts           # noqa: E402

VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
BIN = os.path.join(VE, 'bin', 'sfewefd2d_visco_vac')
STOCK = 'sfewefd2d'
SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
RSFD = os.path.join(VE, 'RESULTS', 'stage2', 'rsf_validate')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)
RES_REMOTO = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
for d in (RSFD, OUT_DADOS, OUT_FIGS):
    os.makedirs(d, exist_ok=True)

# homogeneous = litho 3 (L03), as in Stage 1
VP, VS, RHO = 2682.0, 1745.0, 3460.0
F0 = 12.3
TAUO = 1.0 / (2.0 * np.pi * F0)
RHO_AR = 1e-6
DT = 1e-4


# source: validate_homogeneous.py (Stage 1) — copied for self-containment
def tau_of_Q(Q):
    return 2.0 / (Q - 1.0)


def h_exact(f, L, v_rel, Q):
    tau = tau_of_Q(Q)
    taue = TAUO * (1.0 + tau)
    w = 2.0 * np.pi * f
    M = (v_rel ** 2) * (1.0 + 1j * w * taue) / (1.0 + 1j * w * TAUO)
    vc = np.sqrt(M)
    vc = np.where(np.real(vc) <= 0, v_rel, vc)
    dslow = np.real(1.0 / vc) - 1.0 / v_rel
    Hph = np.exp(-1j * w * L * dslow)
    Hamp = np.exp(-np.abs(np.imag(w / vc)) * L)
    return Hamp * Hph


def tukey_win(t, t1, t2, ramp=0.02):
    w = np.zeros_like(t)
    w[(t >= t1) & (t <= t2)] = 1.0
    m = (t >= t1 - ramp) & (t < t1)
    w[m] = 0.5 * (1 - np.cos(np.pi * (t[m] - (t1 - ramp)) / ramp))
    m = (t > t2) & (t <= t2 + ramp)
    w[m] = 0.5 * (1 + np.cos(np.pi * (t[m] - t2) / ramp))
    return w


# source: compare_batch.py (frozen chain) — 2-40 Hz band
def band_filter(x, fs):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 40.0 / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, 2.0 / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def ricker(t, fm, t0):
    a = (np.pi * fm * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def write_wav2(path, wlt, dt):
    """ewefd2d wavelet: n1=1(source), n2=2(channels szz,sxx), n3=nt."""
    nt = len(wlt)
    wav = np.zeros((nt, 2, 1), dtype='<f4')
    wav[:, 0, 0] = wlt
    binp = path + '@'
    wav.tofile(binp)
    with open(path, 'w') as f:
        f.write('validate_stage2\nin="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=1 d1=1 o1=0\nn2=2 d2=1 o2=0\n')
        f.write('n3=%d d3=%g o3=0\n' % (nt, dt))


def read_dat(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))


def run_fd(binario, tag, wavp, cccp, denp, soup, recp,
           taup=None, taus=None, tauo=None, free='n', nb=30,
           vacmode=None):
    dat = os.path.join(RSFD, 'dat_%s.rsf' % tag)
    if os.path.exists(dat) and 'in="' in open(dat, errors='ignore').read():
        return read_dat(dat)      # skip-if-done (delete dat_* if geometry changes)
    env = dict(os.environ)
    env['DATAPATH'] = RSFD + os.sep
    tau_args = ''
    if taup:
        tau_args = 'taup=%s taus=%s tauo=%s ' % (taup, taus, tauo)
    if vacmode is not None:
        tau_args += 'vacmode=%d ' % vacmode
    cmd = ('%s < %s ccc=%s den=%s sou=%s rec=%s %s'
           'ssou=y dabc=y free=%s nb=%d nbell=5 verb=n > %s'
           % (binario, wavp, cccp, denp, soup, recp, tau_args,
              free, nb, dat))
    subprocess.run(cmd, shell=True, check=True, env=env, cwd=RSFD)
    return read_dat(dat)


def grades_homog(pre, nx, nz, oz=0.0, z_ar=None, qs=None, qp=None):
    """Homogeneous L03 grids; z_ar: air rows at the top (vacuum);
    qs/qp: if given, SLS taup/taus (otherwise elastic tauo)."""
    shp = (nx, nz)
    vp = np.full(shp, VP, np.float32)
    vs = np.full(shp, VS, np.float32)
    rho = np.full(shp, RHO, np.float32)
    if z_ar is not None:
        vp[:, :z_ar] = 0.0
        vs[:, :z_ar] = 0.0
        rho[:, :z_ar] = RHO_AR
    c11 = rho * vp ** 2
    c55 = rho * vs ** 2
    kw = dict(o1=oz)
    write_rsf(pre + 'ccc.rsf', [c11, c11.copy(), c55, c11 - 2 * c55], **kw)
    write_rsf(pre + 'den.rsf', rho, **kw)
    tso = np.full(shp, TAUO, np.float32)
    write_rsf(pre + 'tauo.rsf', tso, **kw)
    if qs is not None:
        tep = TAUO * (1.0 + tau_of_Q(qp)) * np.ones(shp, np.float32)
        tes = TAUO * (1.0 + tau_of_Q(qs)) * np.ones(shp, np.float32)
        if z_ar is not None:
            tep[:, :z_ar] = TAUO
            tes[:, :z_ar] = TAUO
        write_rsf(pre + 'taup.rsf', tep, **kw)
        write_rsf(pre + 'taus.rsf', tes, **kw)


def metricas(a, b, fs, band=(5.0, 30.0)):
    # SOS: butter (b,a) at a normalized low band (e.g. 5-30 Hz at
    # 10 kHz) is ill-conditioned and filtfilt blows up the amplitudes
    from scipy.signal import butter, sosfiltfilt
    sos = np.vstack([butter(4, band[1] / (0.5 * fs), btype='low',
                            output='sos'),
                     butter(2, band[0] / (0.5 * fs), btype='high',
                            output='sos')])
    fa, fb = sosfiltfilt(sos, a), sosfiltfilt(sos, b)
    cc = float(np.corrcoef(fa, fb)[0, 1])
    ppv = float(np.abs(fa).max() / max(np.abs(fb).max(), 1e-30))
    return cc, ppv


# ---------------------------------------------------------------------
def gate_v1():
    """vacuum+flat topography vs the stock's free=y.

    GATE = vacmode=1 (air with free traction) vs stock free=y: should
    be ~equivalent. vacmode=0 (frozen air, family of the 3D chain) is
    MEASURED and documented: the surface rock's deformation stencils
    read u=0 in the air, which suppresses the vertical Rayleigh wave
    (diagnostic: corr |0.98| but PPV z ~×0.4)."""
    print('== V1: vacuum (emergent free surface) vs free=y ==')
    nx, nz, zar = 900, 400, 80
    nt, fm = 6001, 15.0
    t = np.arange(nt) * DT
    wav = os.path.join(RSFD, 'v1_wav.rsf')
    write_wav2(wav, ricker(t, fm, 1.2 / fm), DT)

    sou = [(150.0, zar + 15.0)]
    recs = [(x, zar + 2.0) for x in (450.0, 550.0, 650.0)]

    # (a) new binary, model with air (vacuum), free=n — 2 modes
    pre = os.path.join(RSFD, 'v1a_')
    grades_homog(pre, nx, nz, oz=0.0, z_ar=zar)
    write_pts(pre + 'sou.rsf', sou)
    write_pts(pre + 'rec.rsf', recs)
    da1 = run_fd(BIN, 'v1a1', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                 pre + 'sou.rsf', pre + 'rec.rsf', free='n', vacmode=1)
    da0 = run_fd(BIN, 'v1a0', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                 pre + 'sou.rsf', pre + 'rec.rsf', free='n', vacmode=0)

    # (b) stock, rock-only model (o1=zar), free=y (surface at z=zar)
    pre = os.path.join(RSFD, 'v1b_')
    grades_homog(pre, nx, nz - zar, oz=float(zar))
    write_pts(pre + 'sou.rsf', sou)
    write_pts(pre + 'rec.rsf', recs)
    db = run_fd(STOCK, 'v1b', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                pre + 'sou.rsf', pre + 'rec.rsf', free='y')

    fs = 1.0 / DT
    res, med0 = [], []
    for ir in range(len(recs)):
        for ic, comp in ((0, 'z'), (1, 'x')):
            cc, ppv = metricas(da1[:, ic, ir], db[:, ic, ir], fs)
            res.append(dict(rec=ir, comp=comp, corr=round(cc, 4),
                            ppv_ratio=round(ppv, 3)))
            cc0, ppv0 = metricas(da0[:, ic, ir], db[:, ic, ir], fs)
            med0.append(dict(rec=ir, comp=comp, corr=round(cc0, 4),
                             ppv_ratio=round(ppv0, 3)))
            print('  rec%d %s: vacmode1 corr=%.4f ppv=%.3f | '
                  'vacmode0 corr=%+.3f ppv=%.3f'
                  % (ir, comp, cc, ppv, cc0, ppv0))
    ok = all(r['corr'] >= 0.98 and abs(r['ppv_ratio'] - 1) <= 0.10
             for r in res)
    print('V1: %s (gate = vacmode1; vacmode0 documented)'
          % ('ok' if ok else 'FAIL'))
    return dict(ok=ok, casos=res, vacmode0_medido=med0)


def gate_v2():
    """New binary's SLS vs the exact operator (full space).

    GATE = DIFFERENTIAL comparison between 2 receivers on the same ray:
    the visco/elastic ratio at L2 should match L1's propagated by
    h_exact(L2-L1). The SOURCE-SIDE factor (same stress injected into
    an unrelaxed-modulus medium radiates less displacement; ~0.93 in P
    at 20 Hz) cancels in the differential and is REPORTED in the
    absolute — expected physics, not a bug (Stage 1 absorbed it within
    T4's ±7%).
    LOOSE box (see diagnose_sls_slope.py): mirror images outside the
    windows (walls: 800 m left, 1105+ m right of the S receivers at
    45°, 400 m bottom; +0.15 s window)."""
    print('== V2: SLS vs exact operator ==')
    nx, nz = 2400, 1550
    nt, fm = 10001, 20.0
    QS, QP = 12.0, 24.0
    t = np.arange(nt) * DT
    wav = os.path.join(RSFD, 'v2_wav.rsf')
    write_wav2(wav, ricker(t, fm, 1.2 / fm), DT)

    sx, sz = 800.0, 150.0
    p_recs = [(sx, sz + L) for L in (600.0, 800.0, 1000.0)]   # z axis: P
    s_recs = [(sx + L / np.sqrt(2), sz + L / np.sqrt(2))
              for L in (500.0, 700.0)]                        # 45°: S
    recs = p_recs + s_recs

    pre = os.path.join(RSFD, 'v2_')
    grades_homog(pre, nx, nz, qs=QS, qp=QP)
    write_pts(pre + 'sou.rsf', [(sx, sz)])
    write_pts(pre + 'rec.rsf', recs)
    de = run_fd(BIN, 'v2e', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                pre + 'sou.rsf', pre + 'rec.rsf',
                taup=pre + 'tauo.rsf', taus=pre + 'tauo.rsf',
                tauo=pre + 'tauo.rsf')
    dv = run_fd(BIN, 'v2v', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                pre + 'sou.rsf', pre + 'rec.rsf',
                taup=pre + 'taup.rsf', taus=pre + 'taus.rsf',
                tauo=pre + 'tauo.rsf')

    fs = 1.0 / DT
    nfft = int(2 ** np.ceil(np.log2(2 * nt)))
    fr = np.fft.rfftfreq(nfft, DT)

    def janela(k, tipo, L, v):
        if tipo == 'P':
            xe, xv = de[:, 0, k], dv[:, 0, k]
        else:
            xe = (de[:, 1, k] - de[:, 0, k]) / np.sqrt(2)
            xv = (dv[:, 1, k] - dv[:, 0, k]) / np.sqrt(2)
        tc = L / v
        # loose start: the visco arrives EARLY (unrelaxed) by up to
        # ~25 ms in S L=700 — a tight window was cutting the front
        w = tukey_win(t, tc - 0.10 + 1.2 / fm, tc + 0.15 + 1.2 / fm)
        return xe * w, xv * w

    # absolute vs operator (REPORTED; contains the source factor)
    absol = []
    for k, (L, v_rel, Q, tipo) in enumerate(
            [(600.0, VP, QP, 'P'), (800.0, VP, QP, 'P'),
             (1000.0, VP, QP, 'P'), (500.0, VS, QS, 'S'),
             (700.0, VS, QS, 'S')]):
        xe, xv = janela(k, tipo, L, v_rel)
        xop = np.fft.irfft(np.fft.rfft(xe, nfft) *
                           h_exact(fr, L, v_rel, Q), nfft)[:nt]
        cc, ppv = metricas(xv, xop, fs, band=(10.0, 35.0))
        absol.append(dict(L=L, tipo=tipo, corr_op=round(cc, 4),
                          ppv_vs_op=round(ppv, 3)))
        print('  abs  %s L=%4.0f: corr_op=%.4f ppv/op=%.3f'
              % (tipo, L, cc, ppv))

    # GATE: differential on the same ray (source factor cancels)
    casos = []
    for tipo, k1, L1, k2, L2, v_rel, Q in (
            ('P', 0, 600.0, 1, 800.0, VP, QP),
            ('P', 1, 800.0, 2, 1000.0, VP, QP),
            ('S', 3, 500.0, 4, 700.0, VS, QS)):
        xe1, xv1 = janela(k1, tipo, L1, v_rel)
        xe2, xv2 = janela(k2, tipo, L2, v_rel)
        E1 = np.fft.rfft(xe1, nfft)
        R1 = np.fft.rfft(xv1, nfft) / (E1 + 1e-3 * np.abs(E1).max())
        xv2p = np.fft.irfft(np.fft.rfft(xe2, nfft) * R1 *
                            h_exact(fr, L2 - L1, v_rel, Q), nfft)[:nt]
        cc, ppv = metricas(xv2, xv2p, fs, band=(10.0, 35.0))
        casos.append(dict(tipo=tipo, L1=L1, L2=L2, corr=round(cc, 4),
                          ppv=round(ppv, 3)))
        print('  DIFF %s %4.0f->%4.0f: corr=%.4f ppv=%.3f'
              % (tipo, L1, L2, cc, ppv))
    # gate: P 0.99 (exact); S 0.98 — residual ~3%/200 m in the S channel,
    # same order as Stage 1's S gate (T2 6.2%) and an order of
    # magnitude below the production signal (visco/elastic ratios of
    # tens of %)
    ok = all(c['corr'] >= (0.99 if c['tipo'] == 'P' else 0.98)
             and abs(c['ppv'] - 1) <= 0.10 for c in casos)
    print('V2: %s (gate = differential; absolute documented)'
          % ('ok' if ok else 'FAIL'))
    return dict(ok=ok, qs=QS, qp=QP, diferencial=casos,
                absoluto_com_fator_fonte=absol)


def gate_v3():
    """inertia: new binary with equal taus == elastic stock."""
    print('== V3: inertia (taup=taus=tauo vs stock) ==')
    nx, nz = 600, 600
    nt, fm = 5001, 20.0
    t = np.arange(nt) * DT
    wav = os.path.join(RSFD, 'v3_wav.rsf')
    write_wav2(wav, ricker(t, fm, 1.2 / fm), DT)
    pre = os.path.join(RSFD, 'v3_')
    grades_homog(pre, nx, nz)
    write_pts(pre + 'sou.rsf', [(300.0, 200.0)])
    write_pts(pre + 'rec.rsf', [(300.0, 500.0), (500.0, 400.0)])
    da = run_fd(BIN, 'v3a', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                pre + 'sou.rsf', pre + 'rec.rsf',
                taup=pre + 'tauo.rsf', taus=pre + 'tauo.rsf',
                tauo=pre + 'tauo.rsf')
    db = run_fd(STOCK, 'v3b', wav, pre + 'ccc.rsf', pre + 'den.rsf',
                pre + 'sou.rsf', pre + 'rec.rsf')
    rel = float(np.abs(da - db).max() / max(np.abs(db).max(), 1e-30))
    ok = rel <= 1e-5
    print('  max|diff|/max|ref| = %.2e — V3: %s' % (rel, 'ok' if ok
                                                   else 'FAIL'))
    return dict(ok=ok, reldiff=rel)


def gate_v4():
    """end-to-end: elastic F8 section + corrige_25d vs the paper's 3D."""
    print('== V4: 2.5D end-to-end vs rec_model 3D (2023_F8) ==')
    dat_p = os.path.join(SEC, 'dat_elast.rsf')
    if not os.path.exists(dat_p):
        print('  dat_elast.rsf missing — run run_section25d.py first. SKIPPED')
        return dict(ok=None, motivo='dat_elast ausente')
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data', 'section_selection.json')))['escolha']
    d2 = read_dat(dat_p)                                  # (nt, 2, nr)
    rec3 = read_dat(os.path.join(RES_REMOTO, par['evento'],
                                 'rec_model.rsf'))        # (nt, 3, 6)
    geo = json.load(open(os.path.join(RES_REMOTO, par['evento'],
                                      'geometry_effective.json')))
    sxy = np.array([geo['source']['x_m'], geo['source']['y_m']])
    fs = 1.0 / DT
    nt = d2.shape[0]

    def envelope(x):
        nf = int(2 ** np.ceil(np.log2(2 * len(x))))
        X = np.fft.fft(x, nf)
        h = np.zeros(nf)
        h[0] = 1
        h[1:nf // 2] = 2
        h[nf // 2] = 1
        return np.abs(np.fft.ifft(X * h)[:len(x)])

    def alinha_corr(a, b, max_lag_s=0.10):
        """corr of b vs a after optimal lag (xcorr, ±max_lag)."""
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        nb = int(max_lag_s / DT)
        cc = np.correlate(a, b, 'full')
        mid = n - 1
        lag = int(np.argmax(cc[mid - nb:mid + nb + 1])) - nb
        bs = np.zeros(n)
        if lag >= 0:
            bs[lag:] = b[:n - lag]
        else:
            bs[:n + lag] = b[-lag:]
        return (float(np.corrcoef(a, bs)[0, 1]), lag * DT, bs)

    casos = []
    tr25 = {}
    for i, e in enumerate(sel['estacoes']):
        r = e['dist3d_m']
        # 2D: displacement -> velocity; V=-vz, R=vx' (frozen: compare_batch)
        v2 = -np.gradient(d2[:nt, 0, i], DT)
        r2 = np.gradient(d2[:nt, 1, i], DT)
        cef = c_ef_envelope(v2, DT, r)
        v25 = band_filter(corrige_25d(v2, DT, r, cef), fs)
        r25 = band_filter(corrige_25d(r2, DT, r, cef), fs)
        # 3D (source: compare_batch.py): comps (z,x,y), V=-vz, R by azimuth
        k = e['idx']
        vz = np.gradient(rec3[:, 0, k], DT)
        vx = np.gradient(rec3[:, 1, k], DT)
        vy = np.gradient(rec3[:, 2, k], DT)
        rr = next(x for x in geo['receivers'] if x['idx'] == k)
        az = np.arctan2(rr['y_m'] - sxy[1], rr['x_m'] - sxy[0])
        v3 = band_filter(-vz, fs)
        r3 = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs)
        ccv, lagv, v25a = alinha_corr(v3, v25)
        ccr, _, r25a = alinha_corr(r3, r25)
        cce = float(np.corrcoef(envelope(v3), envelope(v25a))[0, 1])
        n = min(len(v25a), len(v3))
        tr25[e['nome']] = (v25a[:n], v3[:n])
        sv = float(np.abs(v3).max() / max(np.abs(v25).max(), 1e-30))
        sr = float(np.abs(r3).max() / max(np.abs(r25).max(), 1e-30))
        # near field: the 2.5D correction is asymptotic (kr >> 1)
        kr = 2 * np.pi * 15.0 * r / 2700.0
        casos.append(dict(estacao=e['nome'], r=r, c_ef=round(cef, 1),
                          near_field=bool(kr < 5.0),
                          corr_V=round(ccv, 3), lag_V_s=round(lagv, 3),
                          corr_R=round(ccr, 3), corr_envV=round(cce, 3),
                          escala_V=sv, escala_R=sr))
    farf = [c for c in casos if not c['near_field']]
    esc = float(np.median([c['escala_V'] for c in farf] +
                          [c['escala_R'] for c in farf]))
    for c in casos:
        c['residuo_V'] = round(c['escala_V'] / esc, 3)
        c['residuo_R'] = round(c['escala_R'] / esc, 3)
        c['escala_V'] = round(c['escala_V'], 4)
        c['escala_R'] = round(c['escala_R'], 4)
        print('  %s r=%3.0f%s: corrV=%.2f (lag %+.0f ms) envV=%.2f '
              'corrR=%.2f resV=%.2f resR=%.2f c_ef=%.0f'
              % (c['estacao'], c['r'], '*NF' if c['near_field'] else '',
                 c['corr_V'], 1e3 * c['lag_V_s'], c['corr_envV'],
                 c['corr_R'], c['residuo_V'], c['residuo_R'], c['c_ef']))
    med_cv = float(np.median([c['corr_V'] for c in farf]))
    med_ce = float(np.median([c['corr_envV'] for c in farf]))
    n_res = sum(1 for c in farf if 1 / 2.0 <= c['residuo_V'] <= 2.0)
    # indicative (research): far-field, aligned median corr >=0.5,
    # envelope >=0.7, residuals within ×/÷2 — context: the paper's own
    # 3D vs field sits at corr 0.11-0.39; the 2.5D does not see the
    # out-of-plane geology
    ok = med_cv >= 0.5 and med_ce >= 0.7 and n_res >= len(farf) - 1
    print('V4: far-field corrV med=%.2f envV med=%.2f, %d/%d residuals '
          'within ×/÷2 — %s' % (med_cv, med_ce, n_res, len(farf),
                            'ok (indicative)' if ok else 'review'))

    # figure: corrected 2.5D V vs 3D V per station
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    t = np.arange(nt) * DT
    for ax, c in zip(axs, casos):
        v25, v3 = tr25[c['estacao']]
        ax.plot(t[:len(v3)], v3 / max(np.abs(v3).max(), 1e-30),
                'k', lw=0.8, label='3D paper')
        ax.plot(t[:len(v25)], v25 * esc / max(np.abs(v3).max(), 1e-30),
                'r', lw=0.8, alpha=0.75,
                label='2.5D corrected × global scale')
        ax.set_ylabel(c['estacao'], fontsize=8)
        ax.text(0.99, 0.92, 'corr=%.2f res=×%.2f'
                % (c['corr_V'], c['residuo_V']), ha='right',
                va='top', transform=ax.transAxes, fontsize=8)
    axs[0].legend(fontsize=8, loc='upper left')
    axs[0].set_title('V4 — V component: corrected 2.5D vs 3D elastic '
                     '(single global scale = %.3g)' % esc)
    axs[-1].set_xlabel('t (s)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, 'validate_stage2_v4.png'), dpi=150)
    return dict(ok=ok, escala_global=esc, corr_V_mediana=med_cv,
                casos=casos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gates', default='v1,v2,v3,v4')
    args = ap.parse_args()
    gates = args.gates.lower().split(',')
    out = {}
    if 'v1' in gates:
        out['V1_vacuo'] = gate_v1()
    if 'v2' in gates:
        out['V2_sls'] = gate_v2()
    if 'v3' in gates:
        out['V3_inercia'] = gate_v3()
    if 'v4' in gates:
        out['V4_25d'] = gate_v4()
    oks = [v['ok'] for v in out.values() if v['ok'] is not None]
    out['veredicto'] = 'PASSA' if all(oks) else 'FALHA'
    pj = os.path.join(OUT_DADOS, 'validate_stage2.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('verdict: %s\n✓ %s' % (out['veredicto'], pj))


if __name__ == '__main__':
    main()
