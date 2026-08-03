#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
qshift.py — Stage 2: t* estimators — spectral ratio (SR) vs frequency
            shift (CFS, Quan & Harris 1997) + selftest
============================================================================

Common model (constant-Q in the band): A_obs(f) = k · A_ref(f) · e^{−π f t*},
k = free flat scale (none of the estimators depend on it).

  tstar_sr        : slope of ln(A_obs/A_ref) vs f; FAITHFUL clone of the
                    tstar_of_pair conventions (5.Elastic_Analysis/
                    qef_filter.py): Hanning, pow-2 pad, ~1 Hz smoothing,
                    4-30 Hz band, bins with A_ref > 5% of max and
                    A_obs>0, degree-1 polyfit, t* = −b/π.
                    (tstar_of_pair(xf, xs) ≡ tstar_sr(xref=xs, xobs=xf).)
  tstar_cfs_gauss : closed form of Quan & Harris (1997), AMPLITUDE
                    spectrum: t* = (fc_ref − fc_obs)/(π σ²_ref) —
                    exact only if A_ref is gaussian in the band.
  tstar_cfs_match : numerical variant with NO shape assumption: bisection
                    on t* until fc_band(A_ref·e^{−π f t*}) = fc_obs, with
                    the SAME mask (band + reference's water) on both
                    ends; fc is strictly decreasing in t*
                    (dfc/dt* = −π·var < 0), so the root is unique.

The masks/centroids ALWAYS use the 4-30 Hz band with the reference's
water level — the legacy centroid() (power, 1-60 Hz) is left untouched.

Selftest (pure numpy, NO simulation): Ricker (fm=15 Hz) and
gaussian-spectrum (f0=15, σ=5 Hz) wavelets attenuated by the exact
e^{−π f t*} (pure amplitude; phase is irrelevant to the three
estimators) with t* = 5/15/30 ms. Reference result:
  - the HANNING window (convention inherited from tstar_of_pair)
    introduces a small, t*-constant multiplicative bias: −2.8% (Ricker)
    to −5.5% (gaussian), depending on the pulse position in the window;
    WITHOUT the window SR recovers the exact t* (≤0.1%) — the bias comes
    from the shared spectral preparation, not from the estimators;
  - SR and CFS-match agree with each other within ≤1% in all cases (it
    is this agreement under identical preparation that the method
    comparison uses as the yardstick);
  - CFS-Gauss: ≈matches on the gaussian; t*-dependent bias on the Ricker
    (−4/−6/−11% for 5/15/30 ms — non-gaussian shape), printed and
    recorded in the analysis JSON.

    python3 6.Viscoelastic_Analysis/stage2/qshift.py   # runs the selftest
============================================================================
"""
import numpy as np

BAND = (4.0, 30.0)
WATER = 0.05
SMOOTH_HZ = 1.0


def _amp(x, fs, nfft, window=True):
    """|rfft| with Hanning + ~1 Hz smoothing (qef_filter conventions).
    window=False only in the selftest (proof that the bias is from the
    window)."""
    w = np.hanning(len(x)) if window else 1.0
    A = np.abs(np.fft.rfft(x * w, nfft))
    fr = np.fft.rfftfreq(nfft, 1.0 / fs)
    df = fr[1] - fr[0]
    k = max(1, int(round(SMOOTH_HZ / df)))
    return fr, np.convolve(A, np.ones(k) / k, mode='same')


def _prep(xref, xobs, fs, band, water, window=True):
    """Pair spectra on the common mask (band + reference's water)."""
    n = max(len(xref), len(xobs))
    nfft = int(2 ** np.ceil(np.log2(n)))
    fr, Ar = _amp(xref, fs, nfft, window)
    _, Ao = _amp(xobs, fs, nfft, window)
    m = ((fr >= band[0]) & (fr <= band[1]) &
         (Ar > water * Ar.max()) & (Ao > 0))
    return fr[m], Ar[m], Ao[m]


def _fc(fr, A):
    s = A.sum() + 1e-30
    fc = float((fr * A).sum() / s)
    sig2 = float((((fr - fc) ** 2) * A).sum() / s)
    return fc, sig2


def fc_sigma(x, fs, band=BAND, water=WATER):
    """(fc, σ²) of a trace's AMPLITUDE spectrum in the band (water over
    its own spectrum) — diagnostic."""
    nfft = int(2 ** np.ceil(np.log2(len(x))))
    fr, A = _amp(x, fs, nfft)
    m = (fr >= band[0]) & (fr <= band[1]) & (A > water * A.max())
    if m.sum() < 4:
        return None, None
    return _fc(fr[m], A[m])


def tstar_sr(xref, xobs, fs, band=BAND, water=WATER, window=True):
    """t* (s) via spectral ratio; >0 = obs more attenuated than ref."""
    fr, Ar, Ao = _prep(xref, xobs, fs, band, water, window)
    if len(fr) < 10:
        return None
    b, _ = np.polyfit(fr, np.log(Ao / Ar), 1)
    return float(-b / np.pi)


def tstar_cfs_gauss(xref, xobs, fs, band=BAND, water=WATER,
                    window=True):
    """t* (s) via centroid shift, closed-form gaussian (Q&H 1997)."""
    fr, Ar, Ao = _prep(xref, xobs, fs, band, water, window)
    if len(fr) < 10:
        return None
    fcr, s2 = _fc(fr, Ar)
    fco, _ = _fc(fr, Ao)
    if s2 <= 0:
        return None
    return float((fcr - fco) / (np.pi * s2))


def tstar_cfs_match(xref, xobs, fs, band=BAND, water=WATER,
                    window=True, lo=-0.1, hi=0.4, tol=1e-6):
    """t* (s) via centroid shift, numerical matching (no shape
    assumption): solves fc(A_ref·e^{−π f t*}) = fc(A_obs) by bisection."""
    fr, Ar, Ao = _prep(xref, xobs, fs, band, water, window)
    if len(fr) < 10:
        return None
    fco = _fc(fr, Ao)[0]

    def fc_of(ts):
        return _fc(fr, Ar * np.exp(-np.pi * fr * ts))[0]

    if not (fc_of(hi) <= fco <= fc_of(lo)):
        return None                       # outside the physical bracket
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if fc_of(mid) > fco:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------------
# selftest: exact e^{−π f t*} attenuation over known wavelets
# ---------------------------------------------------------------------
def _ricker(t, fm, t0):
    a = (np.pi * fm * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _gauss_wavelet(n, dt, f0, sig, t0):
    fr = np.fft.rfftfreq(n, dt)
    A = np.exp(-(fr - f0) ** 2 / (2.0 * sig ** 2))
    return np.fft.irfft(A * np.exp(-2j * np.pi * fr * t0), n)


def _atenua(x, dt, ts):
    fr = np.fft.rfftfreq(len(x), dt)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-np.pi * fr * ts), len(x))


def selftest(verbose=True):
    """Gates: (i) window-less SR EXACT (≤0.5%) — proves the bias is
    from Hanning; (ii) SR and CFS-match ≤7% of the true t* WITH the
    Hanning convention (window bias documented, constant in t*);
    (iii) |match/SR − 1| ≤ 2% (the method comparison's yardstick);
    (iv) |gauss/match − 1| ≤ 4% on the gaussian wavelet (compares
    against match under the SAME preparation — isolates the shape
    hypothesis from the shared window bias); on the Ricker it only
    documents."""
    dt, n = 1e-4, 2 ** 13
    t = np.arange(n) * dt
    fs = 1.0 / dt
    wavs = {'ricker': _ricker(t, 15.0, 0.2),
            'gauss': _gauss_wavelet(n, dt, 15.0, 5.0, 0.2)}
    rows, ok = [], True
    if verbose:
        print('selftest qshift (band %.0f-%.0f Hz, water %.0f%%, '
              'Hanning as in qef_filter):' % (BAND[0], BAND[1],
                                                100 * WATER))
    for wname, x in wavs.items():
        for ts_ms in (5.0, 15.0, 30.0):
            ts = 1e-3 * ts_ms
            xo = _atenua(x, dt, ts)
            est = dict(sr=tstar_sr(x, xo, fs),
                       cfs=tstar_cfs_match(x, xo, fs),
                       gauss=tstar_cfs_gauss(x, xo, fs),
                       sr_nw=tstar_sr(x, xo, fs, window=False))
            row = dict(wavelet=wname, tstar_ms=ts_ms)
            for k, v in est.items():
                row[k + '_ms'] = round(1e3 * v, 3) if v is not None else None
                row[k + '_err'] = (round(float(v / ts - 1.0), 4)
                                   if v is not None else None)
            gates = [
                ('sr_nw', row['sr_nw_err'] is not None and
                 abs(row['sr_nw_err']) <= 0.005),
                ('sr', row['sr_err'] is not None and
                 abs(row['sr_err']) <= 0.07),
                ('cfs', row['cfs_err'] is not None and
                 abs(row['cfs_err']) <= 0.07),
                ('mutuo', None not in (est['sr'], est['cfs']) and
                 abs(est['cfs'] / est['sr'] - 1.0) <= 0.02)]
            if wname == 'gauss':
                gates.append(('gauss', None not in (est['gauss'],
                                                    est['cfs']) and
                              abs(est['gauss'] / est['cfs'] - 1.0)
                              <= 0.04))
            for _, g in gates:
                ok &= bool(g)
            row['gates'] = {k: bool(g) for k, g in gates}
            rows.append(row)
            if verbose:
                print('  %-6s t*=%4.0f ms: SR=%6.2f match=%6.2f '
                      'gauss=%6.2f | no-window=%6.2f ms  [%s]'
                      % (wname, ts_ms, row['sr_ms'], row['cfs_ms'],
                         row['gauss_ms'], row['sr_nw_ms'],
                         ' '.join('%s:%s' % (k, 'ok' if g else 'FAIL')
                                  for k, g in gates)))
    if verbose:
        bias = [r['gauss_err'] for r in rows if r['wavelet'] == 'ricker']
        print('  window bias (SR, constant in t*): ricker ~%.1f%%, '
              'gauss ~%.1f%%'
              % (100 * np.mean([r['sr_err'] for r in rows
                                if r['wavelet'] == 'ricker']),
                 100 * np.mean([r['sr_err'] for r in rows
                                if r['wavelet'] == 'gauss'])))
        print('  CFS-Gauss bias on the Ricker (non-gaussian): %s'
              % ', '.join('%+.0f%%' % (100 * b) for b in bias))
        print('selftest: %s' % ('PASS' if ok else 'FAIL'))
    return dict(ok=bool(ok), rows=rows)


if __name__ == '__main__':
    import sys
    sys.exit(0 if selftest()['ok'] else 1)
