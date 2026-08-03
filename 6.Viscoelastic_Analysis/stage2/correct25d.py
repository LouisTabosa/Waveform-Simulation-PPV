#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
correct25d.py — Stage 2: 2.5D correction (2D line-source -> 3D
point-source)
============================================================================

The 2D FD propagates a LINE-SOURCE (cylindrical spreading ~1/sqrt(r)); the
field and the paper's 3D have a POINT-SOURCE (~1/r). The far-field
asymptotic correction is the ratio of the Green's functions:

    G3D/G2D = sqrt( w / (2*pi*c*r) ) * e^{+i*pi/4}   (e^{-iwt} convention
                                                      of numpy.fft; sign
                                                      fixed by the
                                                      selftest below)

i.e. sqrt(w) filter (half-derivative, +45° phase) + 1/sqrt(c*r) scaling.
The DEPENDENCE on w and r is the physical content; a global CONSTANT
factor (line vs point source dimensionality) remains free and is fit
once over the stations — the consistency of this factor across stations
is what the V4 gate evaluates.

c_ef: effective velocity of the dominant phase; standard estimator
c_ef = r / t_envelope_peak (self-contained, per trace).

Selftest (pure numpy, NO simulation): synthesizes the exact
homogeneous-space 2D Green's function in time, 1/(2*pi*sqrt(t^2-(r/c)^2)),
applies the correction and compares against the exact 3D pulse
w(t-r/c)/(4*pi*r) — corr and amplitude.

    python3 6.Viscoelastic_Analysis/stage2/correct25d.py   # runs the selftest
============================================================================
"""
import numpy as np


def corrige_25d(tr, dt, r, c_ef):
    """2D trace (line) -> 3D equivalent (point), up to the global source
    constant. Filter sqrt(w)*e^{-i pi/4} * 1/sqrt(2 pi c r)."""
    n = len(tr)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    U = np.fft.rfft(tr, nfft)
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, dt)
    H = np.sqrt(w / (2.0 * np.pi * c_ef * r)) * np.exp(+1j * np.pi / 4.0)
    H[0] = 0.0
    return np.fft.irfft(U * H, nfft)[:n]


def corrige_25d_fases(tr, dt, r, c_p, c_late, t_split, ramp=0.05):
    """Correction by PHASE: early window (P) with c_p, remainder
    (S/Rayleigh) with c_late; cosine ramp of `ramp` s centered at
    t_split. The two corrected parts are summed (the filter is linear)."""
    n = len(tr)
    t = np.arange(n) * dt
    w = np.ones(n)
    m = (t >= t_split - ramp / 2) & (t <= t_split + ramp / 2)
    w[m] = 0.5 * (1 + np.cos(np.pi * (t[m] - (t_split - ramp / 2)) / ramp))
    w[t > t_split + ramp / 2] = 0.0
    return (corrige_25d(tr * w, dt, r, c_p) +
            corrige_25d(tr * (1 - w), dt, r, c_late))


def c_ef_envelope(tr, dt, r):
    """c_ef = r / t_peak of the envelope (|hilbert| via FFT, no scipy)."""
    n = len(tr)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    X = np.fft.fft(tr, nfft)
    h = np.zeros(nfft)
    h[0] = 1.0
    h[1:nfft // 2] = 2.0
    h[nfft // 2] = 1.0
    env = np.abs(np.fft.ifft(X * h)[:n])
    tpk = np.argmax(env) * dt
    return r / max(tpk, dt)


# ---------------------------------------------------------------------
# selftest: exact 2D Green's function -> correction -> compare with
# exact 3D Green's function
# ---------------------------------------------------------------------
def _ricker(t, fm, t0):
    a = (np.pi * fm * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _green2d_conv(wlt, dt, r, c):
    """(G2D * w)(t): per-cell integral of the singular kernel
    1/(2*pi*sqrt(tau*(tau+2a))), tau=t-r/c, a=r/c (100x sub-sampling)."""
    n = len(wlt)
    a = r / c
    tau_edges = np.arange(n + 1) * dt
    g = np.zeros(n)
    _trapz = getattr(np, 'trapezoid', None) or np.trapz  # numpy 1.x/2.x
    for k in range(n):
        tt = np.linspace(tau_edges[k], tau_edges[k + 1], 101)[1:]
        g[k] = _trapz(1.0 / (2.0 * np.pi * np.sqrt(tt * (tt + 2 * a))),
                      tt) / dt
    x = np.convolve(g, wlt)[:n] * dt
    ishift = int(round(a / dt))
    out = np.zeros(n)
    out[ishift:] = x[:n - ishift]
    return out


def selftest():
    """Reference result: corr 0.9999-1.0000,
    amp_spec 0.982-0.986 (deficit ~1.7% = asymptotic residual O(1/8kr)
    + singular cell of the 2D kernel — within the 5% gate)."""
    dt, n, fm = 1e-4, 2 ** 14, 15.0
    t = np.arange(n) * dt
    wlt = _ricker(t, fm, 0.15)
    print('selftest corrige_25d (e^{-iwt} convention, +pi/4 phase):')
    ok = True
    for r in (300.0, 600.0):
        for c in (2500.0, 3348.0):
            x2d = _green2d_conv(wlt, dt, r, c)
            x25 = corrige_25d(x2d, dt, r, c)
            x3d = np.zeros(n)
            ishift = int(round(r / c / dt))
            x3d[ishift:] = wlt[:n - ishift] / (4.0 * np.pi * r)
            m = slice(0, int((r / c + 0.5) / dt))
            cc = np.corrcoef(x25[m], x3d[m])[0, 1]
            F25 = np.abs(np.fft.rfft(x25[m]))
            F3d = np.abs(np.fft.rfft(x3d[m]))
            fr = np.fft.rfftfreq(len(x25[m]), dt)
            b = (fr >= 8.0) & (fr <= 25.0)
            amp = float(np.median(F25[b] / F3d[b]))
            flag = 'ok' if (cc > 0.99 and abs(amp - 1) < 0.05) else 'FAIL'
            ok &= flag == 'ok'
            print('  r=%4.0f c=%4.0f: corr=%.4f amp_spec=%.4f  %s'
                  % (r, c, cc, amp, flag))
    print('selftest: %s' % ('PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    import sys
    sys.exit(0 if selftest() else 1)
