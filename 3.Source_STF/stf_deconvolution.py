#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
EMPIRICAL STF BY DECONVOLUTION + BERLAGE WAVELET FOR INJECTION
============================================================================

The FD simulation is LINEAR in the source: V_syn = G_v * W_inj. Hence the
effective per-station Green's function comes straight out of the synthetic
itself, and the empirical STF is

    S_emp(f) = D(f) · W_inj(f) · conj(V_syn(f)) / (|V_syn(f)|² + ε)

with water level ε and 2-40 Hz band (1.5-2.5 and 38-42 Hz cosine ramps).
D = field data.

Anti-overfitting design: the STF is estimated ONLY on the vertical
component of the 3 near stations (R02/R05/R06) and then validated on the
7 stations × 3 components — R00/R01/R03/R04 and the horizontals are
held-out.

Outputs:
  2_stf/wav_stf.rsf(@)          Empirical STF (n1=10001, d1=1e-4)
  2_berlage/wav_berlage.rsf(@)  Berlage from the fit (wavelet_fit.json)
  RESULTS/figs/stf_deconvolution.png              QC (individual STFs, stack, spectra)
  RESULTS/data/stf_deconvolution.json            consistency, linear corr prediction

Run in the container, from inside 3.Source_STF/:
  RUN_DIR=$PWD 0.Environment/run_madagascar.sh 'python3 stf_deconvolution.py'
============================================================================
"""
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEGDIR = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'segments_signature')
OUT_DADOS = os.path.join(SCRIPT_DIR, 'RESULTS')
OUT_FIGS = os.path.join(SCRIPT_DIR, 'RESULTS', 'figs')

RUNS = {
    'f0fit': dict(dir=os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants', '2_f0fit'),
                  f0=10.05, kt=1194),
    '20hz': dict(dir=os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants', '2_ricker20'),
                 f0=20.0, kt=600),
}
NEAR3 = ['UM10456', 'UM10459', 'UM10460']      # fit stations (in-sample)
DT_SIM, NT_SIM = 1e-4, 10001
LP_HZ, HP_HZ = 40.0, 2.0
NFFT = 16384
WATER = 1e-2            # water level (fraction of max |V|²)
BAND = (1.5, 2.5, 38.0, 42.0)   # cosine ramps
PK_T = 0.20             # position of the STF peak on the injection grid (s)


def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def band_mask(fr):
    m = np.zeros_like(fr)
    a, b, c, d = BAND
    m[(fr >= b) & (fr <= c)] = 1.0
    r = (fr > a) & (fr < b)
    m[r] = 0.5 * (1 - np.cos(np.pi * (fr[r] - a) / (b - a)))
    r = (fr > c) & (fr < d)
    m[r] = 0.5 * (1 + np.cos(np.pi * (fr[r] - c) / (d - c)))
    return m


def ricker(t, f0, t0):
    tau = t - t0
    return (1 - 2 * (np.pi * f0 * tau) ** 2) * np.exp(-(np.pi * f0 * tau) ** 2)


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype=np.float32), (g('1'), g('2'), g('3'))


def write_rsf_1d(path, data, d1):
    """Writes 1D wavelet as a header+binary pair (n2=n3=1 for the SConstruct)."""
    binf = path + '@'
    np.asarray(data, dtype=np.float32).tofile(binf)
    with open(path, 'w') as f:
        f.write('in="%s"\n' % os.path.abspath(binf))
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=%d\nd1=%g\no1=0\nlabel1="Time"\nunit1="s"\n' % (len(data), d1))
        f.write('n2=1\nd2=1\no2=0\nn3=1\nd3=1\no3=0\n')


# ─── field data (7 stations) and synthetics (V, at field time base) ────────
with open(os.path.join(SEGDIR, 'index.json')) as f:
    INDEX = {m['rec']: m for m in json.load(f) if m['blast'] == 'Signature'}

field = {}
for rec, m in INDEX.items():
    d = np.genfromtxt(os.path.join(SEGDIR, f'{rec}_Signature.csv'),
                      delimiter=',', names=True)
    fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
    field[rec] = dict(fs=fs, t=d['Time_s'], m=m,
                      V=band_filter(d['Vert_mmps'] - np.mean(d['Vert_mmps']), fs))

syn = {}
GEO = None
for label, cfg in RUNS.items():
    with open(os.path.join(cfg['dir'], 'geometry_effective.json')) as f:
        geo = json.load(f)
    GEO = geo
    data, (n1, n2, n3) = read_rsf(os.path.join(cfg['dir'], 'rec_model.rsf'))
    rec3 = data.reshape(n3, n2, n1)            # (nt, comp, rec)
    t_sim = np.arange(n3) * DT_SIM
    syn[label] = {}
    for r in geo['receivers']:
        serial = next(s for s, fd in field.items()
                      if abs(fd['m']['xlsx_geo']['xm'] - r['x_m']) < 1.0
                      and abs(fd['m']['xlsx_geo']['ym'] - r['y_m']) < 1.0)
        vz_up = -np.gradient(rec3[:, 0, r['idx']], DT_SIM)
        fd = field[serial]
        v = np.interp(fd['t'], t_sim, band_filter(vz_up, 1.0 / DT_SIM),
                      left=0.0, right=0.0)
        syn[label][serial] = dict(V=v, dist=r['dist3d_m'], idx=r['idx'])

# ─── deconvolution per near station x run ──────────────────────────────────
stfs = {}
for label, cfg in RUNS.items():
    for rec in NEAR3:
        fd = field[rec]
        fs = fd['fs']
        fr = np.fft.rfftfreq(NFFT, 1.0 / fs)
        mask = band_mask(fr)
        w_inj = ricker(fd['t'], cfg['f0'], cfg['kt'] * DT_SIM)
        D = np.fft.rfft(fd['V'], NFFT)
        V = np.fft.rfft(syn[label][rec]['V'], NFFT)
        W = np.fft.rfft(w_inj, NFFT)
        P = np.abs(V) ** 2
        X = D * np.conj(V) / (P + WATER * P.max()) * W * mask
        s = np.fft.irfft(X, NFFT)[:len(fd['t'])]
        stfs[(label, rec)] = s / np.max(np.abs(s))

# consistency between runs (same G, different wavelets → same STF)
cons = {}
for rec in NEAR3:
    a, b = stfs[('f0fit', rec)], stfs[('20hz', rec)]
    xc = np.correlate(a - a.mean(), b - b.mean(), 'full')
    cons[rec] = round(float(np.max(np.abs(xc))
                            / (np.linalg.norm(a) * np.linalg.norm(b))), 3)
print('f0fit x 20hz STF consistency per station:', cons)

# ─── stack (3 stations, f0fit run) ──────────────────────────────────────────
fs_f = field[NEAR3[0]]['fs']
ref = stfs[('f0fit', NEAR3[0])]
aligned = [ref]
for rec in NEAR3[1:]:
    s = stfs[('f0fit', rec)]
    xc = np.correlate(ref, s, 'full')
    k = int(np.argmax(np.abs(xc))) - (len(s) - 1)
    pol = np.sign(xc[k + len(s) - 1])
    s2 = pol * np.roll(s, k)
    if k > 0:
        s2[:k] = 0.0
    elif k < 0:
        s2[k:] = 0.0
    aligned.append(s2)
stack = np.mean(aligned, axis=0)

# Tukey window around the envelope peak and repositioning on the FD grid
env = np.abs(hilbert(stack))
ipk = int(np.argmax(env))
i0 = max(0, ipk - int(0.25 * fs_f))
i1 = min(len(stack), ipk + int(0.75 * fs_f))
seg = stack[i0:i1] * tukey(i1 - i0, 0.3)
t_seg = (np.arange(i0, i1) - ipk) / fs_f          # 0 = peak
t_fd = np.arange(NT_SIM) * DT_SIM
stf_fd = np.interp(t_fd, t_seg + PK_T, seg, left=0.0, right=0.0)
stf_fd /= np.max(np.abs(stf_fd))

# ─── Berlage from the fit ───────────────────────────────────────────────────
with open(os.path.join(OUT_DADOS, 'wavelet_fit.json')) as f:
    wfit = json.load(f)
fB, nB, aB = wfit['berlage']['f_hz'], wfit['berlage']['n'], wfit['berlage']['alpha']
tau = np.clip(t_fd - 0.05, 0, None)
berl = tau ** nB * np.exp(-aB * tau) * np.cos(2 * np.pi * fB * tau - np.pi / 2)
berl /= np.max(np.abs(berl))

RUNS_E2 = os.path.join(SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants')
os.makedirs(os.path.join(RUNS_E2, '2_stf'), exist_ok=True)
os.makedirs(os.path.join(RUNS_E2, '2_berlage'), exist_ok=True)
write_rsf_1d(os.path.join(RUNS_E2, '2_stf', 'wav_stf.rsf'),
             stf_fd, DT_SIM)
write_rsf_1d(os.path.join(RUNS_E2, '2_berlage', 'wav_berlage.rsf'),
             berl, DT_SIM)
print('✓ wavelets written (2_stf/wav_stf.rsf, '
      '2_berlage/wav_berlage.rsf)')

# ─── LINEAR prediction of correlations (check before simulating) ───────────
# re-run the FD with wavelet c(t) ≡ filter the f0fit synthetic by C/W (in-band)
pred = {}
w_ref_fd = ricker(t_fd, RUNS['f0fit']['f0'], RUNS['f0fit']['kt'] * DT_SIM)
for cand_name, cand in (('stf', stf_fd), ('berlage', berl)):
    pred[cand_name] = {}
    for rec, fd in field.items():
        fs = fd['fs']
        fr = np.fft.rfftfreq(NFFT, 1.0 / fs)
        mask = band_mask(fr)
        # wavelets on the field grid
        c_f = np.interp(fd['t'], t_fd, cand, left=0.0, right=0.0)
        w_f = np.interp(fd['t'], t_fd, w_ref_fd, left=0.0, right=0.0)
        C = np.fft.rfft(c_f, NFFT)
        W = np.fft.rfft(w_f, NFFT)
        Pw = np.abs(W) ** 2
        V = np.fft.rfft(syn['f0fit'][rec]['V'], NFFT)
        v_pred = np.fft.irfft(V * C * np.conj(W) / (Pw + WATER * Pw.max())
                              * mask, NFFT)[:len(fd['t'])]
        xf = fd['V']
        xc = np.correlate(xf - xf.mean(), v_pred - v_pred.mean(), 'full')
        corr = float(np.max(np.abs(xc))
                     / (np.linalg.norm(xf) * np.linalg.norm(v_pred) + 1e-30))
        pred[cand_name][rec] = round(corr, 3)

print('\n=== Linear correlation prediction (V, best lag) ===')
print('station | dist (m) | in-sample? | stf | berlage')
for rec in sorted(field, key=lambda r: syn['f0fit'][r]['dist']):
    print(f"{rec} | {syn['f0fit'][rec]['dist']:.0f} | "
          f"{'yes' if rec in NEAR3 else 'held-out'} | "
          f"{pred['stf'][rec]:.2f} | {pred['berlage'][rec]:.2f}")

with open(os.path.join(OUT_DADOS, 'stf_deconvolution.json'), 'w') as f:
    json.dump(dict(consistency_f0fit_20hz=cons, water_level=WATER,
                   band_hz=BAND, near_stations=NEAR3, pk_t_s=PK_T,
                   berlage=wfit['berlage'], pred_corr_V=pred), f, indent=2)

# ─── QC figure ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
ax = axes[0]
tt = field[NEAR3[0]]['t']
for (label, rec), s in stfs.items():
    if label != 'f0fit':
        continue
    ax.plot(tt[:len(s)], s, lw=0.8, alpha=0.6, label=f'{rec} (f0fit)')
ax.plot(tt[:len(stack)], stack, 'k', lw=1.8, label='Stack (3 stations)')
ax.set_xlim(max(0, tt[ipk] - 0.5), tt[ipk] + 1.0)
ax.set_xlabel('Time (s)')
ax.set_title('(a) Deconvolved STFs (vertical, near stations)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(t_fd, stf_fd, 'k', lw=1.5, label='Empirical STF (injection grid)')
ax.plot(t_fd, berl, 'g-.', lw=1.5, label=f'Berlage (f={fB:.1f}, n={nB:.1f}, α={aB:.0f}/s)')
ax.plot(t_fd, ricker(t_fd, 10.05, 0.1194), 'b:', lw=1.2, label='Ricker 10.05 Hz')
ax.set_xlim(0, 0.9)
ax.set_xlabel('Time (s)')
ax.set_title('(b) Injection wavelets (normalized)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
fgrid = np.arange(2.0, 60.0, 0.25)


def chain_spec(stf):
    b, a = butter(4, LP_HZ / (0.5 / DT_SIM), btype='low')
    vel = filtfilt(b, a, np.gradient(stf, DT_SIM))
    A = np.abs(np.fft.rfft(vel * np.hanning(len(vel))))
    fr2 = np.fft.rfftfreq(len(vel), DT_SIM)
    A = np.interp(fgrid, fr2, A)
    return A / A.max()


obsV = []
for rec in NEAR3:
    fd = field[rec]
    A = np.abs(np.fft.rfft(fd['V'] * np.hanning(len(fd['V']))))
    fr2 = np.fft.rfftfreq(len(fd['V']), 1.0 / fd['fs'])
    obsV.append(np.interp(fgrid, fr2, A) / np.interp(fgrid, fr2, A).max())
mean_obs = np.mean(obsV, axis=0)
ax.plot(fgrid, mean_obs / mean_obs.max(), 'k', lw=2.0, label='Field mean (V, 3 near)')
ax.plot(fgrid, chain_spec(stf_fd), 'r-', lw=1.5, label='Empirical STF → chain')
ax.plot(fgrid, chain_spec(berl), 'g-.', lw=1.5, label='Berlage → chain')
ax.plot(fgrid, chain_spec(ricker(t_fd, 10.05, 0.1194)), 'b:', lw=1.2,
        label='Ricker 10.05 → chain')
ax.set_xlabel('Frequency (Hz)')
ax.set_title('(c) Velocity spectra')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_FIGS, 'stf_deconvolution.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'\n✓ {out}')
