#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
compare_batch.py — field x synthetic for the ENTIRE single-hole batch,
                  at all available resolutions
============================================================================

Generalizes compare_e2.py (FROZEN metrics chain — R2/R3):
  synthetic: u -> v=du/dt -> LP40(o4)+HP2(o2) filtfilt -> field's time
             base; V=-vz; R/T by source->station azimuth;
  alignment: 3C envelope, lag in [0; 0.8 s]; ±60 ms refinement per
             component; empirical polarity; metrics within the
             synthetic's support window; optimal per-trace scale
             (reported — feeds the absolute-amplitude chain).

Automatic run discovery per event:
  '1m'      4.Simulations/RESULTS/baseline_1m/<run>/  (E2 = 2)
  '1m_local10'  (E2 only) 4.Simulations/RESULTS/signature_variants/2_stf — local 1.0 s
             STF, for an EARLY sanity check of Part B before the remote
             batch returns
  multi-res configs: 4.Simulations/RESULTS/multires/<ev>__<cfg>/

Field: E2 <- segments_signature/ (Signature); others <- segments_batch/
(driven by the audit; 19/11 with hole label by fingerprint — ascending
firing order; "ensemble" physical identity documented).

Outputs: RESULTS/data/metrics_batch.csv, summary_batch.json,
        RESULTS/figs/lote/compare_<ev>_V.png

Usage (container): ../0.Environment/run_madagascar.sh "python3 .../compare_batch.py [--events 2,1911_F05]"
============================================================================
"""
import argparse, csv, json, os, re, sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
SEG_E2 = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
SEG_LOTE = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_batch')
RES_REMOTO = os.path.join(REPO, '4.Simulations', 'RESULTS', 'baseline_1m')
MRL = os.path.join(REPO, '4.Simulations', 'RESULTS', 'multires')
EVJSON = os.path.join(REPO, '1.Data', 'RESULTS', 'events.json')
OUT_DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
OUT_FIGS = os.path.join(SCRIPT_DIR, 'RESULTS', 'figs', 'lote')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

LP_HZ, HP_HZ = 40.0, 2.0
BANDS = [(0, 10), (10, 20), (20, 30), (30, 40)]
CONFIGS_MR = ['L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10',
              'D10', 'L25dx25_backus']
FIG_CONFIGS = ['1m', '1m_local10', 'L10dx10', 'L25dx25', 'L50dx50']
STYLE = {'1m': ('tab:blue', '-'), '1m_local10': ('tab:cyan', '-'),
         'L10dx10': ('tab:green', '-'), 'L25dx25': ('tab:orange', '--'),
         'L50dx50': ('tab:red', ':'), 'L25dx10': ('tab:olive', '--'),
         'L50dx10': ('tab:brown', ':'), 'D10': ('tab:purple', '-.'),
         'L25dx25_backus': ('k', '--')}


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
    data = np.fromfile(binf, dtype=np.float32)
    n1, n2, n3 = g('1'), g('2'), g('3')
    dt = d3 if 0 < d3 < 0.01 else 1e-4
    return data.reshape(n3, n2, n1), dt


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


def envelope3(a, b, c):
    return np.abs(hilbert(a)) + np.abs(hilbert(b)) + np.abs(hilbert(c))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def load_field_for(ev, ev_cfg):
    """rec_serial -> dict(t, fs, V, Lg, Tr, xm, ym)"""
    out = {}
    if ev == '2':
        with open(os.path.join(SEG_E2, 'index.json')) as f:
            idx = json.load(f)
        for m in idx:
            if m['blast'] != 'Signature':
                continue
            d = np.genfromtxt(os.path.join(
                SEG_E2, '%s_Signature.csv' % m['rec']),
                delimiter=',', names=True)
            fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
            out[m['rec']] = dict(
                fs=fs, t=d['Time_s'],
                V=band_filter(d['Vert_mmps'] - d['Vert_mmps'].mean(), fs),
                Lg=band_filter(d['Long_mmps'] - d['Long_mmps'].mean(), fs),
                Tr=band_filter(d['Tran_mmps'] - d['Tran_mmps'].mean(), fs),
                xm=m['xlsx_geo']['xm'], ym=m['xlsx_geo']['ym'])
        return out
    with open(os.path.join(SEG_LOTE, 'index.json')) as f:
        idx = json.load(f)['segmentos']
    evd = ev_cfg['events'][ev]
    for m in idx:
        if m['evkey'] != ev:
            continue
        d = np.genfromtxt(os.path.join(SEG_LOTE, m['csv']),
                          delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        xm, ym = evd['receivers_xy_m'][m['rec_idx']]
        out[m['rec']] = dict(
            fs=fs, t=d['Time_s'],
            V=band_filter(d['Vert_mmps'] - d['Vert_mmps'].mean(), fs),
            Lg=band_filter(d['Long_mmps'] - d['Long_mmps'].mean(), fs),
            Tr=band_filter(d['Tran_mmps'] - d['Tran_mmps'].mean(), fs),
            xm=xm, ym=ym)
    return out


def discover_runs(ev):
    """[(config, run_dir with rec_model.rsf + geometry_effective.json)]"""
    runs = []
    remoto = os.path.join(RES_REMOTO, ev)
    if os.path.exists(os.path.join(remoto, 'rec_model.rsf')):
        runs.append(('1m', remoto))
    if ev == '2':
        loc = os.path.join(REPO, '4.Simulations', 'RESULTS', 'signature_variants', '2_stf')
        if os.path.exists(os.path.join(loc, 'rec_model.rsf')):
            runs.append(('1m_local10', loc))
    for cfg in CONFIGS_MR:
        d = os.path.join(MRL, '%s__%s' % (ev, cfg))
        if os.path.exists(os.path.join(d, 'rec_model.rsf')):
            runs.append((cfg, d))
    return runs


def process_event(ev, ev_cfg, rows, summary):
    field = load_field_for(ev, ev_cfg)
    if not field:
        print('%s: no field segments_signature — skipped' % ev)
        return
    runs = discover_runs(ev)
    if not runs:
        print('%s: no synthetic run found — skipped' % ev)
        return
    print('%s: %d field stations, %d runs (%s)'
          % (ev, len(field), len(runs), ','.join(c for c, _ in runs)))

    aligned = {}
    for cfg, rdir in runs:
        with open(os.path.join(rdir, 'geometry_effective.json')) as f:
            geo = json.load(f)
        sx, sy = geo['source']['x_m'], geo['source']['y_m']
        try:
            rec, dt = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
        except Exception as e:
            print('  %s/%s: rec unreadable (%s) — skipped' % (ev, cfg, e))
            continue
        if not np.isfinite(rec).all():
            print('  %s/%s: NaN/Inf (unstable) — EXCLUDED from metrics'
                  % (ev, cfg))
            continue
        fs_syn = 1.0 / dt
        nt = rec.shape[0]
        t_syn = np.arange(nt) * dt
        dur_syn = nt * dt
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            k = r['idx']
            vz = np.gradient(rec[:, 0, k], dt)
            vx = np.gradient(rec[:, 1, k], dt)
            vy = np.gradient(rec[:, 2, k], dt)
            az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
            V = band_filter(-vz, fs_syn)
            R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
            T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
            fd = field[serial]
            tf = fd['t']
            fs = fd['fs']
            interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
            sV, sR, sT = interp(V), interp(R), interp(T)

            env_f = envelope3(fd['V'], fd['Lg'], fd['Tr'])
            env_s = envelope3(sV, sR, sT)
            xc = np.correlate(env_f - env_f.mean(),
                              env_s - env_s.mean(), 'full')
            lags_all = np.arange(len(xc)) - (len(env_s) - 1)
            okm = (lags_all >= 0) & (lags_all <= int(0.8 * fs))
            lag = int(lags_all[okm][np.argmax(xc[okm])])
            lag_s = lag / fs

            def shift(x):
                y = np.zeros_like(x)
                y[lag:] = x[:len(x) - lag]
                return y

            pairs = {'V': (fd['V'], shift(sV)), 'R': (fd['Lg'], shift(sR)),
                     'T': (fd['Tr'], shift(sT))}
            mwin = (tf >= lag_s) & (tf <= lag_s + dur_syn)
            aligned[(cfg, serial)] = dict(pairs=pairs, lag_s=lag_s,
                                          mwin=mwin, dist=r['dist3d_m'],
                                          idx=k)
            for comp, (xf_full, xs_full) in pairs.items():
                xf, xs = xf_full[mwin], xs_full[mwin]
                if np.max(np.abs(xs)) == 0:
                    continue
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
                corr = num / (np.linalg.norm(xf) * np.linalg.norm(xs)
                              + 1e-30)
                pol = 1 if corr >= 0 else -1
                xs = xs * pol
                corr = abs(corr)
                a = float(np.dot(xf, xs) / (np.dot(xs, xs) + 1e-30))
                nrms = float(np.linalg.norm(xf - a * xs)
                             / (np.linalg.norm(xf) + 1e-30))
                ef = np.abs(hilbert(xf))
                es = np.abs(hilbert(xs))
                env_corr = float(np.dot(ef - ef.mean(), es - es.mean())
                                 / (np.linalg.norm(ef - ef.mean())
                                    * np.linalg.norm(es - es.mean())
                                    + 1e-30))
                fpk_f, fc_f, fr_f = spec_metrics(xf, fs)
                fpk_s, fc_s, fr_s = spec_metrics(xs, fs)
                rows.append(dict(
                    evkey=ev, config=cfg, station='R%02d' % k,
                    serial=serial, dist_m=round(
                        aligned[(cfg, serial)]['dist'], 1),
                    comp=comp, lag_s=round(lag_s, 4),
                    dlag_ms=round(1000.0 * k_rel / fs, 1), polarity=pol,
                    corr=round(corr, 3), env_corr=round(env_corr, 3),
                    nrms=round(nrms, 3), scale='%.3e' % a,
                    fpk_field=round(fpk_f, 2), fpk_syn=round(fpk_s, 2),
                    fc_field=round(fc_f, 2), fc_syn=round(fc_s, 2),
                    ppv_field=round(float(np.max(np.abs(xf))), 3),
                    ppv_syn_scaled=round(float(a * np.max(np.abs(xs))), 3),
                    **{'e%d_%d_field' % (b0, b1): round(v, 3)
                       for (b0, b1), v in zip(BANDS, fr_f)},
                    **{'e%d_%d_syn' % (b0, b1): round(v, 3)
                       for (b0, b1), v in zip(BANDS, fr_s)}))

        # summary per event x config
        sub = [r2 for r2 in rows
               if r2['evkey'] == ev and r2['config'] == cfg]
        if not sub:
            continue
        med = {c: float(np.median([r2['corr'] for r2 in sub
                                   if r2['comp'] == c] or [np.nan]))
               for c in 'VRT'}
        serials = sorted({r2['serial'] for r2 in sub})
        ppv_f, ppv_s = [], []
        for ss in serials:
            rV = next((r2 for r2 in sub if r2['serial'] == ss
                       and r2['comp'] == 'V'), None)
            if rV:
                ppv_f.append(rV['ppv_field'])
                ppv_s.append(float(rV['scale']))
        rho = spearman(np.array(ppv_f), 1.0 / np.array(ppv_s)) \
            if len(ppv_f) >= 3 else None
        summary.setdefault(ev, {})[cfg] = dict(
            n_pares=len(serials), median_corr=med,
            spearman_ppv_V=(round(rho, 3) if rho is not None else None),
            scales_V=['%.3e' % float(r2['scale']) for r2 in sub
                      if r2['comp'] == 'V'])

    # V figure per event (selected configs)
    try:
        plot_cfgs = [c for c, _ in runs if c in FIG_CONFIGS]
        if plot_cfgs and aligned:
            serials_all = sorted({s for (c, s) in aligned
                                  if c == plot_cfgs[0]},
                                 key=lambda s: aligned[
                                     (plot_cfgs[0], s)]['dist'])
            if serials_all:
                fig, axes = plt.subplots(
                    len(serials_all), 1,
                    figsize=(13, 2.0 * len(serials_all)), sharex=True)
                for ax, serial in zip(np.atleast_1d(axes), serials_all):
                    fd = field[serial]
                    ax.plot(fd['t'], fd['V'], 'k', lw=0.9, label='Field')
                    for cfg in plot_cfgs:
                        al = aligned.get((cfg, serial))
                        row = next((r2 for r2 in rows
                                    if r2['evkey'] == ev
                                    and r2['config'] == cfg
                                    and r2['serial'] == serial
                                    and r2['comp'] == 'V'), None)
                        if al is None or row is None:
                            continue
                        colr, ls = STYLE.get(cfg, ('gray', '-'))
                        ax.plot(fd['t'], float(row['scale'])
                                * row['polarity'] * al['pairs']['V'][1],
                                color=colr, ls=ls, lw=0.8,
                                label='%s (r=%.2f)' % (cfg, row['corr']))
                    ax.set_ylabel('mm/s')
                    ax.set_title('%s — %.0f m' % (
                        serial, aligned[(plot_cfgs[0], serial)]['dist']),
                        fontsize=8, loc='left')
                    ax.legend(fontsize=6, ncol=3, loc='upper right')
                    ax.grid(alpha=0.25)
                np.atleast_1d(axes)[-1].set_xlabel('Time (s)')
                fig.suptitle('Event %s — vertical particle velocity '
                             '(optimal scale per trace)' % ev)
                plt.tight_layout()
                fig.savefig(os.path.join(OUT_FIGS,
                                         'compare_%s_V.png' % ev),
                            dpi=140, bbox_inches='tight')
                plt.close(fig)
    except Exception as e:
        print('  (figure %s skipped: %s)' % (ev, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default='')
    args = ap.parse_args()
    with open(EVJSON) as f:
        ev_cfg = json.load(f)
    todos = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
        ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]
    events = args.events.split(',') if args.events else todos

    rows, summary = [], {}
    for ev in events:
        process_event(ev, ev_cfg, rows, summary)

    if rows:
        csv_path = os.path.join(OUT_DADOS, 'metrics_batch.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(OUT_DADOS, 'summary_batch.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print('\n✓ %s (%d rows)' % (csv_path, len(rows)))
        for ev in summary:
            for cfg, s in summary[ev].items():
                print('  %-9s %-16s corr V/R/T = %.2f/%.2f/%.2f (n=%d)'
                      % (ev, cfg, s['median_corr']['V'],
                         s['median_corr']['R'], s['median_corr']['T'],
                         s['n_pares']))
    else:
        print('no metric rows produced')


if __name__ == '__main__':
    main()
