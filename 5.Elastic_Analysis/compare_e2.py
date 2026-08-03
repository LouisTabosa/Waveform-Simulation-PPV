#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
SYNTHETIC x FIELD COMPARISON FOR EVENT 2 (signature shot)
============================================================================

Compares the E2 simulations (rec_model.rsf) with the field segment of the
signature shot at each of the 7 stations, for 1+ runs (e.g., generic 20 Hz
Ricker and f0-fitted Ricker).

Chain (identical on both sides, 2-40 Hz band):
  synthetic: u -> v = du/dt -> LP 40 Hz (order 4, filtfilt) -> HP 2 Hz
             -> resampled onto the field's time base (4096 Hz);
             V = -vz (model z points down), R/T via rotation of the
             source->station azimuth.
  field:     demean -> LP 40 Hz -> HP 2 Hz. L/T polarity of the seismograph
             resolved empirically (sign of the best correlation; reported).

Per-station alignment: cross-correlation of the envelopes (3C sum).
Absolute-amplitude-free metrics (optimal per-trace scale, reported):
correlation, post-scale NRMS, peak/centroid freq, energy fractions per
band; global: Spearman rank correlation of vertical PPV, moveout residual.

Usage (container, from inside 5.Elastic_Analysis/):
  RUN_DIR=$PWD ../0.Environment/run_madagascar.sh \
    'python3 compare_e2.py 20hz=2_ricker20 f0fit=2_f0fit'
  (paths are resolved under 4.Simulations/RESULTS/signature_variants/)
============================================================================
"""
import csv
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEGDIR = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'segments_signature')
OUT_DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
OUT_FIGS = os.path.join(SCRIPT_DIR, 'RESULTS', 'figs')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

LP_HZ, HP_HZ = 40.0, 2.0
BANDS = [(0, 10), (10, 20), (20, 30), (30, 40)]
RUN_STYLE = {0: ('tab:red', '--'), 1: ('tab:blue', '-'),
             2: ('tab:green', '-.'), 3: ('tab:purple', ':')}


def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def read_rsf(path):
    # RSF headers accumulate history: the LAST occurrence of each key always wins
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d1 = float(re.findall(r'\bd1=([-\d.eE+]+)', txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    data = np.fromfile(binf, dtype=np.float32)
    return data, (g('1'), g('2'), g('3')), d1


def spec_metrics(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1.0) & (fr <= 60.0)
    P, F = X[m], fr[m]
    fpk = float(F[np.argmax(P)])
    fc = float(np.sum(F * P) / np.sum(P))
    tot = np.sum(P)
    fracs = [float(np.sum(P[(F >= a) & (F < b)]) / tot) for a, b in BANDS]
    return fpk, fc, fracs


# ─── field: segments_signature from the Signature blast + station<->receiver mapping ──
with open(os.path.join(SEGDIR, 'index.json')) as f:
    INDEX = json.load(f)
FIELD = {}   # rec_serial -> dict
for m in INDEX:
    if m['blast'] != 'Signature':
        continue
    d = np.genfromtxt(os.path.join(SEGDIR, f"{m['rec']}_Signature.csv"),
                      delimiter=',', names=True)
    fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
    FIELD[m['rec']] = dict(
        meta=m, fs=fs, t=d['Time_s'],
        V=band_filter(d['Vert_mmps'] - np.mean(d['Vert_mmps']), fs),
        Lg=band_filter(d['Long_mmps'] - np.mean(d['Long_mmps']), fs),
        Tr=band_filter(d['Tran_mmps'] - np.mean(d['Tran_mmps']), fs),
        xm=m['xlsx_geo']['xm'], ym=m['xlsx_geo']['ym'])
print(f'Field: {len(FIELD)} stations with Signature segment')

# ─── synthetic runs ─────────────────────────────────────────────────────────
runs = []
for arg in sys.argv[1:]:
    label, path = arg.split('=', 1)
    runs.append((label, os.path.abspath(os.path.join(
        SCRIPT_DIR, '..', '4.Simulations', 'RESULTS', 'signature_variants', path))))
assert runs, 'usage: compare_e2.py label=run_dir [label2=dir2 ...]'

SYN = {}     # label -> {rec_serial: {V,R,T (on the field's time base), lag}}
GEO = None
for label, rdir in runs:
    with open(os.path.join(rdir, 'geometry_effective.json')) as f:
        geo = json.load(f)
    GEO = geo
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    data, (n1, n2, n3), d1 = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
    nrec, ncomp, nt = n1, n2, n3
    rec = data.reshape(nt, ncomp, nrec)
    dt = d1 if 0 < d1 < 0.01 else 1e-4
    fs_syn = 1.0 / dt
    t_syn = np.arange(nt) * dt
    SYN[label] = {}
    if np.isnan(rec).any():
        i_nan = int(np.argmax(np.isnan(rec).any(axis=(1, 2))))
        print(f"WARNING: '{label}' has NaN starting at t={i_nan*dt:.3f} s "
              f"(numerical instability) — RUN EXCLUDED from comparison.")
        continue
    for r in geo['receivers']:
        # match receiver to field station by coordinate (1 m tolerance)
        serial = next((s for s, fdat in FIELD.items()
                       if abs(fdat['xm'] - r['x_m']) < 1.0
                       and abs(fdat['ym'] - r['y_m']) < 1.0), None)
        if serial is None:
            continue
        k = r['idx']
        vz = np.gradient(rec[:, 0, k], dt)
        vx = np.gradient(rec[:, 1, k], dt)
        vy = np.gradient(rec[:, 2, k], dt)
        az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
        V = band_filter(-vz, fs_syn)                            # z points down
        R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
        T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
        fdat = FIELD[serial]
        tf = fdat['t']
        interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
        SYN[label][serial] = dict(V=interp(V), R=interp(R), T=interp(T),
                                  idx=k, dist=r['dist3d_m'])
    print(f"Run '{label}': {len(SYN[label])} receivers matched "
          f"({rdir})")

# invalid runs (NaN) are dropped from the list for all downstream steps
runs = [(l, d) for l, d in runs if SYN.get(l)]
assert runs, 'no valid run remained'

# ─── alignment + metrics ─────────────────────────────────────────────────────
def envelope3(a, b, c):
    return np.abs(hilbert(a)) + np.abs(hilbert(b)) + np.abs(hilbert(c))


rows = []
ALIGNED = {}   # (label, serial) -> dict with aligned traces for figures
for label, _ in runs:
    for serial, s in sorted(SYN[label].items(), key=lambda kv: kv[1]['dist']):
        f = FIELD[serial]
        fs = f['fs']
        env_f = envelope3(f['V'], f['Lg'], f['Tr'])
        env_s = envelope3(s['V'], s['R'], s['T'])
        xc = np.correlate(env_f - env_f.mean(), env_s - env_s.mean(), 'full')
        # physically possible lag (synthetic enters WITHIN the field window;
        # field onset ~0.4 s into the window, synthetic kt 60-120 ms):
        lags_all = np.arange(len(xc)) - (len(env_s) - 1)
        ok = (lags_all >= 0) & (lags_all <= int(0.8 * fs))
        lag = int(lags_all[ok][np.argmax(xc[ok])])       # samples: syn -> field
        lag_s = lag / fs

        def shift(x):
            y = np.zeros_like(x)
            if lag >= 0:
                y[lag:] = x[:len(x) - lag]
            else:
                y[:lag] = x[-lag:]
            return y

        pairs = {'V': (f['V'], shift(s['V'])),
                 'R': (f['Lg'], shift(s['R'])),
                 'T': (f['Tr'], shift(s['T']))}
        # metrics only where the synthetic has support (1.0 s shifted by lag);
        # outside that the synthetic is zero-padding and would depress corr/scale.
        tf = f['t']
        mwin = (tf >= lag_s) & (tf <= lag_s + 1.0)
        ALIGNED[(label, serial)] = dict(pairs=pairs, lag_s=lag_s, mwin=mwin,
                                        dist=s['dist'], idx=s['idx'])
        for comp, (xf_full, xs_full) in pairs.items():
            xf, xs = xf_full[mwin], xs_full[mwin]
            if np.max(np.abs(xs)) == 0:
                continue
            # per-COMPONENT lag refinement (±60 ms around the station lag):
            # narrow-band signals suffer cycle-skipping with a single 3C
            # lag; the refinement measures shape similarity without penalizing half-phase.
            nref = int(0.06 * fs)
            xc2 = np.correlate(xf, xs, 'full')
            mid = len(xs) - 1
            sl = slice(mid - nref, mid + nref + 1)
            k_rel = int(np.argmax(np.abs(xc2[sl]))) - nref
            xs = np.roll(xs, k_rel)
            if k_rel > 0:
                xs[:k_rel] = 0.0
            elif k_rel < 0:
                xs[k_rel:] = 0.0
            num = float(np.dot(xf, xs))
            corr = num / (np.linalg.norm(xf) * np.linalg.norm(xs) + 1e-30)
            pol = 1 if corr >= 0 else -1
            xs = xs * pol
            corr = abs(corr)
            a = float(np.dot(xf, xs) / (np.dot(xs, xs) + 1e-30))
            nrms = float(np.linalg.norm(xf - a * xs) / (np.linalg.norm(xf) + 1e-30))
            ef = np.abs(hilbert(xf))
            es = np.abs(hilbert(xs))
            env_corr = float(np.dot(ef - ef.mean(), es - es.mean())
                             / (np.linalg.norm(ef - ef.mean())
                                * np.linalg.norm(es - es.mean()) + 1e-30))
            fpk_f, fc_f, fr_f = spec_metrics(xf, fs)
            fpk_s, fc_s, fr_s = spec_metrics(xs, fs)
            rows.append(dict(
                run=label, station=f"R{s['idx']:02d}", serial=serial,
                dist_m=s['dist'], comp=comp, lag_s=round(lag_s, 4),
                dlag_ms=round(1000.0 * k_rel / fs, 1),
                polarity=pol, corr=round(corr, 3),
                env_corr=round(env_corr, 3), nrms=round(nrms, 3),
                scale=f'{a:.3e}',
                fpk_field=round(fpk_f, 2), fpk_syn=round(fpk_s, 2),
                fc_field=round(fc_f, 2), fc_syn=round(fc_s, 2),
                ppv_field=round(float(np.max(np.abs(xf))), 3),
                **{f'e{b0}_{b1}_field': round(v, 3)
                   for (b0, b1), v in zip(BANDS, fr_f)},
                **{f'e{b0}_{b1}_syn': round(v, 3)
                   for (b0, b1), v in zip(BANDS, fr_s)}))

csv_path = os.path.join(OUT_DADOS, 'metrics_e2.csv')
with open(csv_path, 'w', newline='') as fcsv:
    w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ─── global summary ──────────────────────────────────────────────────────────
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


summary = {}
print('\n=== SUMMARY PER RUN ===')
for label, _ in runs:
    sub = [r for r in rows if r['run'] == label]
    med = {c: float(np.median([r['corr'] for r in sub if r['comp'] == c]))
           for c in 'VRT'}
    med_env = {c: float(np.median([r['env_corr'] for r in sub if r['comp'] == c]))
               for c in 'VRT'}
    serials = sorted(SYN[label], key=lambda ss: SYN[label][ss]['dist'])
    ppv_f = [max(np.abs(FIELD[ss]['V'])) for ss in serials]
    ppv_s = [max(np.abs(SYN[label][ss]['V'])) for ss in serials]
    rho = spearman(ppv_f, ppv_s)
    lags = [ALIGNED[(label, ss)]['lag_s'] for ss in serials]
    mres = [round(l - float(np.median(lags)), 3) for l in lags]
    summary[label] = dict(median_corr=med, median_env_corr=med_env,
                          spearman_ppv_V=round(rho, 3),
                          lag_s=dict(zip(serials, [round(l, 3) for l in lags])),
                          moveout_residual_s=dict(zip(serials, mres)))
    print(f"[{label}] median corr V/R/T = {med['V']:.2f}/{med['R']:.2f}/"
          f"{med['T']:.2f} | env_corr V/R/T = {med_env['V']:.2f}/"
          f"{med_env['R']:.2f}/{med_env['T']:.2f} | Spearman PPV_V = {rho:.2f} | "
          f"moveout residual (s) = {mres}")

with open(os.path.join(OUT_DADOS, 'summary_e2.json'), 'w') as f:
    json.dump(summary, f, indent=2)

# ─── figures: overlay per component (field x runs) ─────────────────────────
serials_all = sorted(FIELD, key=lambda ss: SYN[runs[0][0]][ss]['dist'])
for comp, cname in (('V', 'Vertical'), ('R', 'Radial (Long)'),
                    ('T', 'Transverse (Tran)')):
    fig, axes = plt.subplots(len(serials_all), 1,
                             figsize=(13, 2.1 * len(serials_all)),
                             sharex=True)
    for ax, serial in zip(np.atleast_1d(axes), serials_all):
        first = ALIGNED[(runs[0][0], serial)]
        tf = FIELD[serial]['t']
        xf = first['pairs'][comp][0]
        ax.plot(tf, xf, 'k', lw=0.9, label='Field')
        for i, (label, _) in enumerate(runs):
            al = ALIGNED[(label, serial)]
            xs = al['pairs'][comp][1]
            row = next((r for r in rows if r['run'] == label
                        and r['serial'] == serial and r['comp'] == comp), None)
            if row is None:
                continue
            colr, ls = RUN_STYLE.get(i, ('tab:green', ':'))
            fs_st = FIELD[serial]['fs']
            kre = int(round(row['dlag_ms'] / 1000.0 * fs_st))
            xs_plot = np.roll(xs, kre)
            if kre > 0:
                xs_plot[:kre] = 0.0
            elif kre < 0:
                xs_plot[kre:] = 0.0
            ax.plot(tf, float(row['scale']) * row['polarity'] * xs_plot,
                    color=colr, ls=ls, lw=0.9,
                    label=f"{label} (r={row['corr']:.2f})")
        ax.set_ylabel('mm/s')
        ax.set_title(f"R{first['idx']:02d} — dist {first['dist']:.0f} m",
                     fontsize=9, loc='left')
        ax.legend(fontsize=7, loc='upper right', ncol=len(runs) + 1)
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[-1].set_xlabel('Time (s)')
    fig.suptitle(f'Event 2 (signature shot) — {cname} particle velocity: '
                 'field vs. synthetic (optimal scale per trace)', y=0.995)
    plt.tight_layout()
    out = os.path.join(OUT_FIGS, f'compare_e2_{comp}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✓ {out}')

print(f'\n✓ {csv_path}\n✓ {os.path.join(OUT_DADOS, "summary_e2.json")}')
