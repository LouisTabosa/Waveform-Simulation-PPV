#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Why the measured t* slope of the P wave falls short of the nominal
one: three candidate causes, tested on the homogeneous validation cube.

Hypotheses: (a) sponge reflections inside the analysis window (tested
with a looser box); (b) sensitivity of the slope fit to the SLS Q(f)
saturation away from F0 (tested by sub-band); (c) exact equivalence
visco == elastic * H_SLS(f) including phase (path linearity).
Prints its findings; writes no file.
Usage: 0.Environment/run_madagascar.sh "python3 9.Pilot_Studies/02.diagnose_sls_slope.py"
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')

import sls_homogeneous as vh          # noqa: E402


def h_exact(f, L, v_rel, Q):
    """exact SLS path operator (mag+phase) RELATIVE to the elastic."""
    tau = vh.tau_of_Q(Q)
    taue = vh.TAUO * (1.0 + tau)
    w = 2.0 * np.pi * f
    M = (v_rel ** 2) * (1.0 + 1j * w * taue) / (1.0 + 1j * w * vh.TAUO)
    vc = np.sqrt(M)
    vc = np.where(np.real(vc) <= 0, v_rel, vc)
    # rfft/e^{-iwt} convention: delay t0 -> exp(+i w t0); decay as
    # exp(-alpha L) with alpha = |Im(w/vc)|
    dslow = 1.0 / vc - 1.0 / v_rel
    Hph = np.exp(1j * w * L * np.real(dslow))
    Hamp = np.exp(-np.abs(np.imag(w / vc)) * L)
    return Hamp * Hph


def main():
    fs = 1.0 / vh.DT
    t = np.arange(vh.NT) * vh.DT
    t0 = 1.0 / vh.FM
    tau_p = vh.tau_of_Q(vh.QP)
    taup_v = vh.TAUO * (1.0 + tau_p)
    taus_v = vh.TAUO * (1.0 + vh.tau_of_Q(vh.QS))

    nx, nz = 1300, 1100
    sx, sz = 150, 550
    offs = [600, 800, 1000]
    rxs = [sx + o for o in offs]
    rzs = [sz] * 3
    print('loose box: %dx%d, source (%d,%d)' % (nx, nz, sx, sz))
    vz_v, vx_v = vh.run_fd('diag_visco', nx, nz, taup_v, taus_v,
                           vh.TAUO, sx, sz, rxs, rzs, srcmode=1)
    vz_e, vx_e = vh.run_fd('diag_elast', nx, nz, vh.TAUO, vh.TAUO,
                           vh.TAUO, sx, sz, rxs, rzs, srcmode=1)

    for i, L in enumerate(offs):
        ta = t0 + L / vh.VP
        w = vh.tukey_win(t, ta - 0.05, ta + 0.25)
        xe, xv = w * vx_e[i], w * vx_v[i]
        for band in ((10.0, 35.0), (10.0, 20.0), (25.0, 35.0)):
            ts_med, frm, _ = vh.tstar_fit(xe, xv, fs, band=band)
            rth = vh.sls_ratio_theory(frm, L, vh.VP, vh.QP)
            ts_th = -np.polyfit(frm, np.log(rth), 1)[0] / np.pi
            print('L=%4dm band %4.0f-%4.0f: t* meas %6.2f ms vs th '
                  '%6.2f ms (ratio %.3f)'
                  % (L, band[0], band[1], 1e3 * ts_med, 1e3 * ts_th,
                     ts_med / ts_th))
        # exact operator applied to the elastic: does it reproduce visco?
        n = int(2 ** np.ceil(np.log2(len(xe) * 2)))
        fr = np.fft.rfftfreq(n, 1.0 / fs)
        H = h_exact(fr, L, vh.VP, vh.QP)
        xp = np.fft.irfft(np.fft.rfft(xe, n) * H)[:len(xe)]
        ppv_fd = np.max(np.abs(xv)) / np.max(np.abs(xe))
        ppv_op = np.max(np.abs(xp)) / np.max(np.abs(xe))
        cc = float(np.dot(xv, xp)
                   / (np.linalg.norm(xv) * np.linalg.norm(xp) + 1e-30))
        print('L=%4dm exact operator: PPV fd %.3f vs op %.3f '
              '(ratio %.3f) | corr(visco, elast*H) = %.4f'
              % (L, ppv_fd, ppv_op, ppv_fd / ppv_op, cc))


if __name__ == '__main__':
    main()
