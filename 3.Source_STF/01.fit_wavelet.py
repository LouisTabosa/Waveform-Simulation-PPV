#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
FIT OF THE WAVELET f0 TO THE SIGNATURE SHOT SPECTRUM (=E2)
============================================================================

Fits the peak frequency f0 of a Ricker wavelet (and, for shape discussion, a
Berlage wavelet) to the VELOCITY spectrum observed at the signature shot
(single hole, 153 kg) at the 3 nearest stations (49-75 m).

Modeled chain (identical to the simulations' post-processing):
  Ricker STF (displacement) -> time derivative -> zero-phase 4th-order
  40 Hz low-pass Butterworth. The field data receives the SAME filter
  before the spectrum.

Fit: f0 sweep minimizing SSQ between normalized spectra (2-60 Hz).
Berlage: b(t) = H(t) t^n e^(-alpha t) cos(2 pi f t + phi), phi=-pi/2,
fit of (f, n, alpha) via least_squares on the spectrum.

Outputs: RESULTS/data/wavelet_fit.json, RESULTS/figs/fit_wavelet.png
Run in the container, from inside 3.Source_STF/:
  RUN_DIR=$PWD 0.Environment/run_madagascar.sh 'python3 01.fit_wavelet.py'
============================================================================
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

SEGDIR = RP.SEGMENTS_SIGNATURE
OUT_DADOS = RP.STF
OUT_FIGS = os.path.join(RP.STF, 'figs')
# (figs live under RESULTS/figs next to this stage's JSON outputs)
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

# stations near the Signature shot (=E2) and receiver index in E2's events.json
NEAR = [('UM10456', 'R02', 48.6), ('UM10459', 'R05', 61.5), ('UM10460', 'R06', 75.2)]

FBAND = (2.0, 60.0)          # fit band (Hz)
LP_HZ, LP_ORD = 40.0, 4      # standard post-processing
COMPS = {'T': 'Tran_mmps', 'V': 'Vert_mmps', 'L': 'Long_mmps'}


def lp40(x, fs):
    b, a = butter(LP_ORD, LP_HZ / (0.5 * fs), btype='low')
    return filtfilt(b, a, x)


def amp_spectrum(x, fs, fgrid):
    """Amplitude spectrum (Hanning) interpolated onto fgrid, normalized."""
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    A = np.interp(fgrid, fr, X)
    return A / A.max()


# ─── synthetic velocity spectra (full chain, numerical) ────────────────────
DT, NT = 1e-4, 20000         # 2 s at 10 kHz (same dt as the simulation)
TS = np.arange(NT) * DT
FS_SYN = 1.0 / DT


def ricker(t, f0, t0):
    tau = t - t0
    return (1 - 2 * (np.pi * f0 * tau) ** 2) * np.exp(-(np.pi * f0 * tau) ** 2)


def berlage(t, f, n, alpha, t0, phi=-np.pi / 2):
    tau = np.clip(t - t0, 0, None)
    w = tau ** n * np.exp(-alpha * tau) * np.cos(2 * np.pi * f * tau + phi)
    return w / (np.max(np.abs(w)) + 1e-30)


def chain_spectrum(stf, fgrid):
    """STF (displacement) -> filtered velocity -> normalized spectrum."""
    vel = lp40(np.gradient(stf, DT), FS_SYN)
    return amp_spectrum(vel, FS_SYN, fgrid)


# ─── load field spectra ─────────────────────────────────────────────────────
fgrid = np.arange(FBAND[0], FBAND[1] + 0.25, 0.25)
obs = {}
for rec, alias, dist in NEAR:
    d = np.genfromtxt(os.path.join(SEGDIR, f'{rec}_Signature.csv'),
                      delimiter=',', names=True)
    fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
    obs[rec] = {c: amp_spectrum(lp40(d[col] - np.mean(d[col]), fs), fs, fgrid)
                for c, col in COMPS.items()}
mean_V = np.mean([obs[rec]['V'] for rec, _, _ in NEAR], axis=0)
mean_V /= mean_V.max()

# ─── Ricker fit: f0 sweep ───────────────────────────────────────────────────
f0_scan = np.arange(4.0, 30.0 + 0.05, 0.05)


def fit_ricker(target):
    best = (None, np.inf)
    for f0 in f0_scan:
        model = chain_spectrum(ricker(TS, f0, 0.5), fgrid)
        ssq = float(np.sum((model - target) ** 2))
        if ssq < best[1]:
            best = (float(f0), ssq)
    return best


results = {'per_station': {}, 'band_hz': list(FBAND)}
print('=== Ricker fit per station/component (f0 in Hz) ===')
for rec, alias, dist in NEAR:
    results['per_station'][rec] = {'alias': alias, 'dist_m': dist}
    for c in COMPS:
        f0, ssq = fit_ricker(obs[rec][c])
        results['per_station'][rec][f'f0_{c}'] = f0
        print(f'  {rec} ({alias}, {dist:.0f} m) comp {c}: f0 = {f0:.2f}')

f0_mean, ssq_mean = fit_ricker(mean_V)
f0_Vs = [results['per_station'][rec]['f0_V'] for rec, _, _ in NEAR]
results.update(
    f0_ricker_mean_vertical=f0_mean,
    f0_ricker_stations_V=f0_Vs,
    f0_ricker_spread_V=[float(min(f0_Vs)), float(max(f0_Vs))],
    ssq_mean=ssq_mean,
    ssq_ricker20=float(np.sum((chain_spectrum(ricker(TS, 20.0, 0.5), fgrid)
                               - mean_V) ** 2)),
)
print(f'\nf0 (mean vertical spectrum, 3 stations): {f0_mean:.2f} Hz')
print(f'  per station (V): {[round(v, 2) for v in f0_Vs]}')
print(f'  SSQ f0_fit = {ssq_mean:.3f}  vs  SSQ Ricker 20 Hz = '
      f'{results["ssq_ricker20"]:.3f}')

# ─── Berlage fit (f, n, alpha) on the mean vertical spectrum ────────────────
def berlage_resid(p):
    f, n, alpha = p
    return chain_spectrum(berlage(TS, f, n, alpha, 0.5), fgrid) - mean_V

lsq = least_squares(berlage_resid, x0=[f0_mean, 2.0, 30.0],
                    bounds=([4, 1.0, 5.0], [30, 4.0, 120.0]))
fB, nB, aB = [float(v) for v in lsq.x]
results.update(berlage=dict(f_hz=fB, n=nB, alpha=aB, phi='-pi/2',
                            ssq=float(np.sum(lsq.fun ** 2))))
print(f'\nBerlage (mean V spectrum): f={fB:.2f} Hz, n={nB:.2f}, '
      f'alpha={aB:.1f} 1/s, SSQ={results["berlage"]["ssq"]:.3f}')

with open(os.path.join(OUT_DADOS, 'wavelet_fit.json'), 'w') as f:
    json.dump(results, f, indent=2)

# ─── figure ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

ax = axes[0]
for rec, alias, dist in NEAR:
    ax.plot(fgrid, obs[rec]['V'], lw=1.0, alpha=0.55,
            label=f'{alias} (R = {dist:.0f} m), field vertical')
ax.plot(fgrid, mean_V, 'k', lw=2.2, label='Mean of 3 stations')
ax.plot(fgrid, chain_spectrum(ricker(TS, 20.0, 0.5), fgrid), 'r--', lw=1.8,
        label='Ricker 20 Hz (generic) → chain')
ax.plot(fgrid, chain_spectrum(ricker(TS, f0_mean, 0.5), fgrid), 'b-', lw=1.8,
        label=f'Ricker {f0_mean:.1f} Hz (fitted) → chain')
ax.plot(fgrid, chain_spectrum(berlage(TS, fB, nB, aB, 0.5), fgrid), 'g-.',
        lw=1.6, label=f'Berlage fit (f={fB:.1f} Hz, n={nB:.1f}, α={aB:.0f}/s)')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Normalized velocity amplitude spectrum')
ax.set_title('(a) Signature shot (single 153 kg hole): observed vs. modeled spectra')
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

ax = axes[1]
tw = np.arange(0, 0.4, DT)
for stf, sty, lab in ((ricker(tw, 20.0, 0.12), 'r--', 'Ricker 20 Hz (generic)'),
                      (ricker(tw, f0_mean, 0.12), 'b-',
                       f'Ricker {f0_mean:.1f} Hz (fitted)'),
                      (berlage(tw, fB, nB, aB, 0.02), 'g-.', 'Berlage fit')):
    v = lp40(np.gradient(stf, DT), FS_SYN)
    ax.plot(tw * 1000, v / np.max(np.abs(v)), sty, lw=1.7, label=lab)
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Normalized particle velocity')
ax.set_title('(b) Source pulses after the processing chain (d/dt + LP 40 Hz)')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_FIGS, 'fit_wavelet.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'\nFigure: {out}\nJSON:   {os.path.join(OUT_DADOS, "wavelet_fit.json")}')
