#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
stf_transfer.py — transferability of the E2 STF across areas
============================================================================

Article question: does the empirical STF from the signature shot (E2,
22/06) transfer to the other areas, or does each area need its own STF?

Method (validated in R3 — FD linearity at the source):
  1. in each area, pick ONE estimation pair (event x nearest station,
     best SNR) and deconvolve the CORRECTIVE FILTER G(f) =
     D·conj(S)/(|S|²+wl·max) between the 1 m synthetic (with the E2 STF)
     and the field, in the 1.5-42 Hz band (cosine ramps; wl=1e-2 — R3
     recipe); G ≈ delta ⇔ the E2 STF is already adequate for the area;
  2. LINEAR PREDICTION: applies G to the synthetics of the OTHER
     stations/events of the area (out-of-sample) without re-simulating,
     and measures the correlation gain vs. the original synthetic (frozen
     chain: envelope lag [0;0.8 s], ±60 ms refinement, empirical
     polarity, support window).

Out-of-sample gain ≈ 0 -> the E2 STF transfers (a positive parsimony
result); high gain -> a per-area STF pays off (and local G is the recipe).

Output: RESULTS/data/stf_transfer.json + table on the console.
Usage: ../0.Environment/run_madagascar.sh "python3 .../stf_transfer.py"
============================================================================
"""
import json, os, re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
RES = os.path.join(REPO, '4.Simulations', 'RESULTS', 'baseline_1m')
SEG_E2 = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
SEG_LOTE = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_batch')
EVJSON = os.path.join(REPO, '1.Data', 'RESULTS', 'events.json')
OUT = os.path.join(SCRIPT_DIR, 'RESULTS', 'data', 'stf_transfer.json')

LP_HZ, HP_HZ = 40.0, 2.0
WL = 1e-2
BAND = (1.5, 2.5, 38.0, 42.0)          # cosine ramps

# area -> (events, estimation pair (event, station))
AREAS = {
    'E2_2106':  (['2'], ('2', 'UM10456')),
    'W_1911':   (['1911_F%02d' % k for k in range(5, 11)],
                 ('1911_F06', 'UM10457')),
    'N_2023':   (['2023_F1', '2023_F2', '2023_F3', '2023_F4', '2023_F8'],
                 ('2023_F1', 'BE20521')),
    'S_2023':   (['2023_F5', '2023_F6'], ('2023_F5', 'BE20521')),
}


def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d3 = float(re.findall(r'\bd3=([-\d.eE+]+)', txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype=np.float32)
    dt = d3 if 0 < d3 < 0.01 else 1e-4
    return arr.reshape(g('3'), g('2'), g('1')), dt


def load_field(ev, ev_cfg):
    out = {}
    if ev == '2':
        idx = json.load(open(os.path.join(SEG_E2, 'index.json')))
        for m in idx:
            if m['blast'] != 'Signature':
                continue
            d = np.genfromtxt(os.path.join(SEG_E2,
                                           '%s_Signature.csv' % m['rec']),
                              delimiter=',', names=True)
            fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
            out[m['rec']] = dict(fs=fs, t=d['Time_s'],
                                 V=band_filter(d['Vert_mmps']
                                               - d['Vert_mmps'].mean(), fs),
                                 xm=m['xlsx_geo']['xm'],
                                 ym=m['xlsx_geo']['ym'])
        return out
    idx = json.load(open(os.path.join(SEG_LOTE, 'index.json')))['segmentos']
    evd = ev_cfg['events'][ev]
    for m in idx:
        if m['evkey'] != ev:
            continue
        d = np.genfromtxt(os.path.join(SEG_LOTE, m['csv']),
                          delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        xm, ym = evd['receivers_xy_m'][m['rec_idx']]
        out[m['rec']] = dict(fs=fs, t=d['Time_s'],
                             V=band_filter(d['Vert_mmps']
                                           - d['Vert_mmps'].mean(), fs),
                             xm=xm, ym=ym)
    return out


def syn_V_on_field(ev, serial, field):
    """Synthetic V (1 m) aligned to the field's time base + window."""
    rdir = os.path.join(RES, ev)
    geo = json.load(open(os.path.join(rdir, 'geometry_effective.json')))
    rec, dt = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
    fd = field[serial]
    r = next(r for r in geo['receivers']
             if abs(r['x_m'] - fd['xm']) < 1.0
             and abs(r['y_m'] - fd['ym']) < 1.0)
    fs_syn = 1.0 / dt
    t_syn = np.arange(rec.shape[0]) * dt
    vz = np.gradient(rec[:, 0, r['idx']], dt)
    V = band_filter(-vz, fs_syn)
    sV = np.interp(fd['t'], t_syn, V, left=0.0, right=0.0)
    # simplified 3C lag for V (V-V envelope; sufficient for the filter)
    fs = fd['fs']
    ef = np.abs(hilbert(fd['V']))
    es = np.abs(hilbert(sV))
    xc = np.correlate(ef - ef.mean(), es - es.mean(), 'full')
    lags = np.arange(len(xc)) - (len(es) - 1)
    ok = (lags >= 0) & (lags <= int(0.8 * fs))
    lag = int(lags[ok][np.argmax(xc[ok])])
    sh = np.zeros_like(sV)
    sh[lag:] = sV[:len(sV) - lag]
    dur = rec.shape[0] * dt
    mwin = (fd['t'] >= lag / fs) & (fd['t'] <= lag / fs + dur)
    return fd['V'][mwin], sh[mwin], fs


def band_taper(freqs):
    lo0, lo1, hi0, hi1 = BAND
    w = np.zeros_like(freqs)
    w[(freqs >= lo1) & (freqs <= hi0)] = 1.0
    m = (freqs >= lo0) & (freqs < lo1)
    w[m] = 0.5 * (1 - np.cos(np.pi * (freqs[m] - lo0) / (lo1 - lo0)))
    m = (freqs > hi0) & (freqs <= hi1)
    w[m] = 0.5 * (1 + np.cos(np.pi * (freqs[m] - hi0) / (hi1 - hi0)))
    return w


def corr_frozen(xf, xs, fs):
    """corr of the frozen chain: ±60 ms refinement + polarity."""
    if np.max(np.abs(xs)) == 0:
        return 0.0
    nref = int(0.06 * fs)
    xc = np.correlate(xf, xs, 'full')
    mid = len(xs) - 1
    sl = slice(mid - nref, mid + nref + 1)
    k = int(np.argmax(np.abs(xc[sl]))) - nref
    xs2 = np.roll(xs, k)
    if k > 0:
        xs2[:k] = 0.0
    elif k < 0:
        xs2[k:] = 0.0
    c = float(np.dot(xf, xs2) / (np.linalg.norm(xf)
                                 * np.linalg.norm(xs2) + 1e-30))
    return abs(c)


def main():
    ev_cfg = json.load(open(EVJSON))
    results = {}
    for area, (events, (ev_est, st_est)) in AREAS.items():
        fields = {ev: load_field(ev, ev_cfg) for ev in events}
        # --- corrective filter on the estimation pair
        xf, xs, fs = syn_V_on_field(ev_est, st_est, fields[ev_est])
        n = int(2 ** np.ceil(np.log2(len(xf) * 2)))
        F = np.fft.rfft(xf, n)
        S = np.fft.rfft(xs, n)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        G = F * np.conj(S) / (np.abs(S) ** 2
                              + WL * np.max(np.abs(S) ** 2))
        G *= band_taper(freqs)

        pares = []
        for ev in events:
            for serial in fields[ev]:
                try:
                    yf, ys, fs2 = syn_V_on_field(ev, serial, fields[ev])
                except StopIteration:
                    continue
                c_raw = corr_frozen(yf, ys, fs2)
                if abs(fs2 - fs) > 1e-6:
                    # G was estimated at a different fs: resample the spectrum
                    n2 = int(2 ** np.ceil(np.log2(len(yf) * 2)))
                    fr2 = np.fft.rfftfreq(n2, 1.0 / fs2)
                    G2 = np.interp(fr2, freqs, G.real) \
                        + 1j * np.interp(fr2, freqs, G.imag)
                    G2 *= band_taper(fr2)
                else:
                    n2 = n
                    G2 = G
                ys_c = np.fft.irfft(np.fft.rfft(ys, n2) * G2)[:len(ys)]
                c_new = corr_frozen(yf, ys_c, fs2)
                pares.append(dict(ev=ev, rec=serial,
                                  in_sample=(ev == ev_est
                                             and serial == st_est),
                                  corr_raw=round(c_raw, 3),
                                  corr_stf_local=round(c_new, 3),
                                  ganho=round(c_new - c_raw, 3)))
        held = [p for p in pares if not p['in_sample']]
        ins = [p for p in pares if p['in_sample']]
        results[area] = dict(
            estimacao='%s@%s' % (ev_est, st_est),
            n_pares=len(pares),
            in_sample=(ins[0] if ins else None),
            ganho_held_out_med=round(float(np.median(
                [p['ganho'] for p in held])), 3) if held else None,
            corr_raw_held_med=round(float(np.median(
                [p['corr_raw'] for p in held])), 3) if held else None,
            corr_new_held_med=round(float(np.median(
                [p['corr_stf_local'] for p in held])), 3) if held else None,
            pares=pares)
        print('%-8s est=%s@%s | in-sample: %.2f -> %.2f | held-out '
              '(n=%d): %.2f -> %.2f (median gain %+.2f)'
              % (area, ev_est, st_est,
                 ins[0]['corr_raw'] if ins else float('nan'),
                 ins[0]['corr_stf_local'] if ins else float('nan'),
                 len(held),
                 results[area]['corr_raw_held_med'] or float('nan'),
                 results[area]['corr_new_held_med'] or float('nan'),
                 results[area]['ganho_held_out_med'] or float('nan')))

    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
