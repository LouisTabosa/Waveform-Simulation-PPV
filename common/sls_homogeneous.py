#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 9.Pilot_Studies/01.validate_homogeneous.py (gate of the
2-D viscoelastic pilot).

The method is documented in that script.
"""
import json
import os
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import repo_paths as RP

BIN = os.path.join(RP.SOLVER_BIN, 'sfviscoe2drec')
RSFD = os.path.join(RP.PILOT_RESULTS, 'rsf_homogeneous')
os.makedirs(RP.PILOT_DATA, exist_ok=True)
os.makedirs(RP.PILOT_FIGS, exist_ok=True)
os.makedirs(RSFD, exist_ok=True)

# homogeneous medium = L03 (dominant lithology, 45.7% of the volume)
VP, VS, RHO = 2682.0, 1745.0, 3460.0
QS = 13.1                      # alfa*Vs with anchored alfa (calibrate_alpha)
QP = 2.0 * QS
F0 = 12.3                      # Hz — median measured fc (fc_field B–D)
TAUO = 1.0 / (2.0 * np.pi * F0)
DT, NT = 1e-4, 10001
FM = 20.0                      # higher-band validation: moves away from
NB = 30                        # the near field (lambda_P=134 m at 20 Hz)
BAND = (10.0, 35.0)


def tau_of_Q(Q):
    return 2.0 / (Q - 1.0)


def write_rsf2d(path, arr_xz, d1=1.0, d2=1.0):
    """arr_xz: shape (nx, nz); axis1(fast)=z, axis2=x (FD convention)."""
    nx, nz = arr_xz.shape
    binp = path + '@'
    arr_xz.astype('<f4').tofile(binp)
    with open(path, 'w') as f:
        f.write('validate_homogeneous\n')
        f.write('in="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=%d d1=%g o1=0\n' % (nz, d1))
        f.write('n2=%d d2=%g o2=0\n' % (nx, d2))


def read_rsf(path):
    import re
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    data = np.fromfile(binf, dtype='<f4')
    return data.reshape(g('2'), g('1'))       # (nr, nt)


def run_fd(tag, nx, nz, taup_v, taus_v, tauo_v, sx, sz, rxs, rzs,
           srcmode):
    """homogeneous grids + run; returns (Vz, Vx) shape (nr, nt)."""
    ones = np.ones((nx, nz), np.float32)
    pre = os.path.join(RSFD, tag + '_')
    write_rsf2d(pre + 'vp.rsf', VP * ones)
    write_rsf2d(pre + 'vs.rsf', VS * ones)
    write_rsf2d(pre + 'rho.rsf', RHO * ones)
    write_rsf2d(pre + 'taup.rsf', taup_v * ones)
    write_rsf2d(pre + 'taus.rsf', taus_v * ones)
    write_rsf2d(pre + 'tauo.rsf', tauo_v * ones)
    env = dict(os.environ)
    env['DATAPATH'] = RSFD + os.sep
    cmd = ('%s < %svp.rsf vs=%svs.rsf rho=%srho.rsf taup=%staup.rsf '
           'taus=%staus.rsf tauo=%stauo.rsf nb=%d nt=%d dt=%g fm=%g '
           'srcmode=%d sx=%d sz=%d nr=%d rx=%s rz=%s verb=n '
           '> %sVz.rsf wavx=%sVx.rsf'
           % (BIN, pre, pre, pre, pre, pre, pre, NB, NT, DT, FM,
              srcmode, sx, sz, len(rxs),
              ','.join(map(str, rxs)), ','.join(map(str, rzs)),
              pre, pre))
    subprocess.run(cmd, shell=True, check=True, env=env)
    return read_rsf(pre + 'Vz.rsf'), read_rsf(pre + 'Vx.rsf')


def sls_ratio_theory(f, L, v_rel, Q):
    """theoretical |visco/elastic ratio|: exp(-alpha(w)·L), exact SLS."""
    tau = tau_of_Q(Q)
    taue = TAUO * (1.0 + tau)
    w = 2.0 * np.pi * f
    M = (v_rel ** 2) * (1.0 + 1j * w * taue) / (1.0 + 1j * w * TAUO)
    vc = np.sqrt(M)
    alpha = np.abs(np.imag(w / vc))
    return np.exp(-alpha * L)


def h_exact(f, L, v_rel, Q):
    """exact SLS path operator (mag+phase) relative to the elastic."""
    tau = tau_of_Q(Q)
    taue = TAUO * (1.0 + tau)
    w = 2.0 * np.pi * f
    M = (v_rel ** 2) * (1.0 + 1j * w * taue) / (1.0 + 1j * w * TAUO)
    vc = np.sqrt(M)
    vc = np.where(np.real(vc) <= 0, v_rel, vc)
    dslow = np.real(1.0 / vc) - 1.0 / v_rel      # <0: visco is faster
    Hph = np.exp(-1j * w * L * dslow)            # convention e^{-i2pi f t}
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


def tstar_fit(xe, xv, fs, band=BAND):
    """slope of ln|Xv/Xe| in [band] -> t* (same recipe as the paper)."""
    n = 4 * int(2 ** np.ceil(np.log2(len(xe))))
    E = np.abs(np.fft.rfft(xe, n))
    V = np.abs(np.fft.rfft(xv, n))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    m = (fr >= band[0]) & (fr <= band[1]) & (E > 0.05 * E.max())
    b, a = np.polyfit(fr[m], np.log(V[m] / E[m] + 1e-30), 1)
    return -b / np.pi, fr[m], np.log(V[m] / E[m])


# source: 5.Elastic_Analysis/07.qef_filter.py — causal minimum-phase Futterman
def futterman_min_phase(nfft, fs, tstar):
    f_full = np.fft.fftfreq(nfft, 1.0 / fs)
    lnA = -np.pi * np.abs(f_full) * tstar
    cep = np.fft.ifft(lnA).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def apply_filter(x, fs, tstar):
    n = int(2 ** np.ceil(np.log2(len(x) * 2)))
    Fm = futterman_min_phase(n, fs, tstar)
    return np.fft.irfft(np.fft.rfft(x, n) * Fm)[:len(x)]
