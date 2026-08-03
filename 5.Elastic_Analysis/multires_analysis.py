#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
multires_analysis.py — the cost of resolution: synthetic(config) x synthetic(1 m)
============================================================================

For each event and each multi-res config (COUPLED L10dx10/L25dx25/L50dx50,
FIXGRID L25dx10/L50dx10, control D10, A/B Backus), compares the config's
synthetic with the 1 m BASELINE of the SAME event (RESULTS/baseline_1m/;
for E2, fallback = local 1.0 s 2_stf while the batch has not returned):

  per station (matched by index — same order as events.json):
    - vertical PPV ratio and 3C PVS ratio, raw and ÷A(dx) (calib_stf);
    - shape correlation (V, optimal lag ±0.1 s) and arrival delay;
    - spectral centroid shift (Hz).
  per event x config: medians; per config: aggregate across events.

Significance criterion (article): resolution starts to interfere when the
median |1 - PPV_corrected/PPV_1m| exceeds the uncertainty of the E2 field
calibration factor (IQR/median of the optimal scales), OR when the median
shape correlation drops below 0.9.

Outputs: RESULTS/data/multires_analysis.csv + .json,
        RESULTS/figs/lote/multires_curvas.png

Usage: ../0.Environment/run_madagascar.sh "python3 .../multires_analysis.py [--events 2,...]"
============================================================================
"""
import argparse, csv, json, os, re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
MRL = os.path.join(REPO, '4.Simulations', 'RESULTS', 'multires')
RES_REMOTO = os.path.join(REPO, '4.Simulations', 'RESULTS', 'baseline_1m')
OUT_DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
OUT_FIGS = os.path.join(SCRIPT_DIR, 'RESULTS', 'figs', 'lote')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

LP_HZ, HP_HZ = 40.0, 2.0
CONFIGS = ['L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10', 'D10',
           'L25dx25_backus']
DX_OF = {'L10dx10': 10, 'L25dx25': 25, 'L50dx50': 50, 'L25dx10': 10,
         'L50dx10': 10, 'D10': 10, 'L25dx25_backus': 25}
EVENTS_ALL = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
    ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]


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


def velocity_3c(rec, dt, k):
    fs = 1.0 / dt
    return np.stack([band_filter(np.gradient(rec[:, c, k], dt), fs)
                     for c in range(3)])


def centroid(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1.0) & (fr <= 60.0)
    return float(np.sum(fr[m] * X[m]) / (np.sum(X[m]) + 1e-30))


def baseline_of(ev):
    remoto = os.path.join(RES_REMOTO, ev)
    if os.path.exists(os.path.join(remoto, 'rec_model.rsf')):
        return '1m', remoto
    if ev == '2':
        loc = os.path.join(REPO, '4.Simulations', 'RESULTS', 'signature_variants', '2_stf')
        if os.path.exists(os.path.join(loc, 'rec_model.rsf')):
            return '1m_local10', loc
    return None, None


def load_calib():
    for p, tag in ((os.path.join(REPO, '4.Simulations', 'RESULTS', 'calib_stf',
                                 'calib_factors_stf.json'), 'STF'),
                   (os.path.join(REPO, '4.Simulations', 'RESULTS', 'calib_stf',
                                 'calib_factors_legacy.json'), 'Ricker20')):
        if os.path.exists(p):
            with open(p) as f:
                c = json.load(f)
            return {int(k): v for k, v in c['factors'].items()}, tag
    return {1: 1.0, 10: 1.0, 25: 1.0, 50: 1.0}, 'NENHUM'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default='')
    args = ap.parse_args()
    events = args.events.split(',') if args.events else EVENTS_ALL
    calib, calib_tag = load_calib()
    print('A(dx): %s (%s)' % (calib, calib_tag))

    rows = []
    for ev in events:
        btag, bdir = baseline_of(ev)
        if bdir is None:
            print('%s: no 1 m baseline — skipped' % ev)
            continue
        rec_b, dt_b = read_rsf(os.path.join(bdir, 'rec_model.rsf'))
        if not np.isfinite(rec_b).all():
            print('%s: baseline has NaN?! — skipped' % ev)
            continue
        with open(os.path.join(bdir, 'geometry_effective.json')) as f:
            geo_b = json.load(f)
        fs = 1.0 / dt_b
        for cfg in CONFIGS:
            rdir = os.path.join(MRL, '%s__%s' % (ev, cfg))
            if not os.path.exists(os.path.join(rdir, 'rec_model.rsf')):
                continue
            est = {}
            estp = os.path.join(rdir, 'stability.json')
            if os.path.exists(estp):
                est = json.load(open(estp))
            rec_c, dt_c = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
            stable = bool(est.get('ok', np.isfinite(rec_c).all()))
            if not np.isfinite(rec_c).all():
                rows.append(dict(evkey=ev, config=cfg, station='-',
                                 stable=False))
                print('  %s/%s: UNSTABLE (NaN) — recorded' % (ev, cfg))
                continue
            with open(os.path.join(rdir,
                                   'geometry_effective.json')) as f:
                geo_c = json.load(f)
            assert abs(dt_c - dt_b) < 1e-9
            nt = min(rec_b.shape[0], rec_c.shape[0])
            A = calib.get(DX_OF[cfg], 1.0)
            nlag = int(0.1 * fs)
            for rb in geo_b['receivers']:
                rc = next((r for r in geo_c['receivers']
                           if abs(r['x_m'] - rb['x_m']) < 1.0
                           and abs(r['y_m'] - rb['y_m']) < 1.0), None)
                if rc is None:
                    continue
                vb = velocity_3c(rec_b[:nt], dt_b, rb['idx'])
                vc = velocity_3c(rec_c[:nt], dt_c, rc['idx'])
                ppv_b = float(np.abs(vb[0]).max())
                ppv_c = float(np.abs(vc[0]).max())
                pvs_b = float(np.sqrt((vb ** 2).sum(axis=0)).max())
                pvs_c = float(np.sqrt((vc ** 2).sum(axis=0)).max())
                xb, xc_ = vb[0], vc[0]
                cc = np.correlate(xb, xc_, 'full')
                mid = nt - 1
                sl = slice(mid - nlag, mid + nlag + 1)
                krel = int(np.argmax(np.abs(cc[sl]))) - nlag
                xcs = np.roll(xc_, krel)
                corr = float(abs(np.dot(xb, xcs))
                             / (np.linalg.norm(xb)
                                * np.linalg.norm(xcs) + 1e-30))
                rows.append(dict(
                    evkey=ev, config=cfg, baseline=btag, stable=stable,
                    station='R%02d' % rb['idx'],
                    dist_m=round(rb['dist3d_m'], 1),
                    pushed_m=rc.get('pushed_m', 0.0),
                    ppv_ratio_raw=round(ppv_c / (ppv_b + 1e-30), 4),
                    ppv_ratio_calib=round(ppv_c / A / (ppv_b + 1e-30), 4),
                    pvs_ratio_calib=round(pvs_c / A / (pvs_b + 1e-30), 4),
                    corr_V=round(corr, 3),
                    atraso_ms=round(1000.0 * krel / fs, 1),
                    dfc_hz=round(centroid(xc_, fs) - centroid(xb, fs), 2)))
        print('%s: ok (baseline %s)' % (ev, btag))

    if not rows:
        print('nothing to analyze yet')
        return

    # IN-SITU re-anchoring per event x config: with a shallow
    # source, the injection bell sits 1-2 cells from the vacuum on coarse
    # grids, and the effective moment shifts MUCH more than the full-space
    # cube A(dx) (raw ratios ~10^2-10^3). Re-anchoring scalar = median of
    # the per-station ratios; the amplitude resolution cost = residual
    # DISPERSION across stations after the re-anchoring.
    for ev in {r['evkey'] for r in rows}:
        for cfg in {r['config'] for r in rows if r['evkey'] == ev}:
            sub = [r for r in rows if r['evkey'] == ev
                   and r['config'] == cfg and 'ppv_ratio_raw' in r]
            if not sub:
                continue
            A_ins = float(np.median([r['ppv_ratio_raw'] for r in sub]))
            for r in sub:
                r['A_insitu'] = round(A_ins, 4)
                r['ppv_norm'] = round(r['ppv_ratio_raw'] / A_ins, 4)
    csv_path = os.path.join(OUT_DADOS, 'multires_analysis.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows
                                                 for k in r}))
        w.writeheader()
        w.writerows(rows)

    # aggregates per config
    agg = {}
    for cfg in CONFIGS:
        sub = [r for r in rows if r['config'] == cfg and 'corr_V' in r]
        inst = [r for r in rows if r['config'] == cfg
                and not r.get('stable', True)]
        if not sub:
            if inst:
                agg[cfg] = dict(n=0, instaveis=len(inst))
            continue
        med = lambda k: float(np.median([r[k] for r in sub]))
        q = lambda k, p: float(np.percentile([r[k] for r in sub], p))
        agg[cfg] = dict(
            n=len(sub), instaveis=len(inst),
            A_insitu_med=round(med('A_insitu'), 2),
            ppv_ratio_calib_med=round(med('ppv_ratio_calib'), 3),
            disp_ppv_norm_iqr_pct=round(
                100 * (q('ppv_norm', 75) - q('ppv_norm', 25)), 1),
            erro_ppv_norm_pct_med=round(
                100 * float(np.median([abs(1 - r['ppv_norm'])
                                       for r in sub])), 1),
            corr_V_med=round(med('corr_V'), 3),
            atraso_ms_med=round(med('atraso_ms'), 1),
            dfc_hz_med=round(med('dfc_hz'), 2))
    with open(os.path.join(OUT_DADOS, 'multires_analysis.json'), 'w') as f:
        json.dump(dict(calibracao=calib_tag, agregado=agg), f, indent=2)
    print(json.dumps(agg, indent=2))

    # curves
    try:
        order = ['D10', 'L10dx10', 'L25dx10', 'L50dx10', 'L25dx25',
                 'L50dx50']
        have = [c for c in order if c in agg and agg[c].get('n')]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        x = np.arange(len(have))
        axes[0].bar(x, [agg[c]['erro_ppv_norm_pct_med'] for c in have])
        axes[0].set_ylabel('|median PPV error| post in-situ re-anchor (%)')
        axes[1].bar(x, [agg[c]['corr_V_med'] for c in have])
        axes[1].set_ylabel('median corr V vs 1 m')
        axes[1].set_ylim(0, 1)
        axes[2].bar(x, [agg[c]['dfc_hz_med'] for c in have])
        axes[2].set_ylabel('centroid shift (Hz)')
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(have, rotation=30, ha='right')
            ax.grid(alpha=0.3)
        fig.suptitle('Resolution cost vs 1 m baseline (A(dx): %s)'
                     % calib_tag)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIGS, 'multires_curvas.png'),
                    dpi=130)
    except Exception as e:
        print('(figure skipped: %s)' % e)
    print('✓ %s' % csv_path)


if __name__ == '__main__':
    main()
