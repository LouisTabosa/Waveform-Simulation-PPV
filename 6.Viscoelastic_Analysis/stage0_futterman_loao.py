#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
stage0_futterman_loao.py — Stage 0 of the parallel
6.Viscoelastic_Analysis research
============================================================================

Question: how much of the far-field deficit of the 1 m physics chain
(×4.8 at SD>=10) does the MEASURED inelastic attenuation t*(d) already
close, without any new FD?

Method: replicates the paper's frozen metrics chain
(5.Elastic_Analysis/compare_batch.py, process_event) with ONE insertion —
causal minimum-phase Futterman filter with t*_lei(d) applied to the
synthetic velocities BEFORE band_filter — and redoes the site law + LOAO
(heldout_baseline.py, c1_baseline) for each variant:

  none    t*=0 (elastic baseline; should reproduce metrics_batch 1m)
  global  t* = max(0, kappa_G + slope_G·d)         [GLOBAL law]
  area    t* = max(0, kappa_A + slope_A·d) of the area [relevant clamp:
          area B has kappa=-8.68 ms => t*>0 only for d>~338 m]
  slope   t* = slope_G·d (kappa==0; path term only)

NOTHING in the paper is modified: this script ONLY READS from
5.Elastic_Analysis/ and 4.Simulations/RESULTS/baseline_1m/, and writes exclusively
to 6.Viscoelastic_Analysis/RESULTS/stage0/.

Usage (container):
  0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage0_futterman_loao.py"
============================================================================
"""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
SEG_E2 = os.path.join(PROJ, '1.Data', 'RESULTS', 'segments_signature')
SEG_LOTE = os.path.join(PROJ, '1.Data', 'RESULTS', 'segments_batch')
RES_REMOTO = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
QEFJSON = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
METRICS_ART = os.path.join(VF, 'RESULTS', 'data', 'metrics_batch.csv')
OUT_DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'stage0', 'data')
OUT_FIGS = os.path.join(SCRIPT_DIR, 'RESULTS', 'stage0', 'figs')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

LP_HZ, HP_HZ = 40.0, 2.0
VARIANTES = ('none', 'global', 'area', 'slope')

# source: stf_transfer.py (AREAS) — copied to keep the script self-contained
AREAS = {
    'E2_2106': ['2'],
    'W_1911': ['1911_F%02d' % k for k in range(5, 11)],
    'N_2023': ['2023_F1', '2023_F2', '2023_F3', '2023_F4', '2023_F8'],
    'S_2023': ['2023_F5', '2023_F6'],
}
AREA_OF_EV = {e: a for a, evs in AREAS.items() for e in evs}
AREA_SHORT = {'E2_2106': 'A', 'W_1911': 'B', 'N_2023': 'C', 'S_2023': 'D'}


# ---------------------------------------------------------------------
# source: compare_batch.py (band_filter, read_rsf, envelope3, load_field)
# — frozen chain replicated verbatim
# ---------------------------------------------------------------------
def band_filter(x, fs):
    b, a = butter(4, LP_HZ / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, HP_HZ / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def read_rsf(path):
    import re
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


def envelope3(a, b, c):
    return np.abs(hilbert(a)) + np.abs(hilbert(b)) + np.abs(hilbert(c))


def centroid(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1) & (fr <= 60)
    return float(np.sum(fr[m] * X[m]) / (np.sum(X[m]) + 1e-30))


def load_field_for(ev, ev_cfg):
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


# ---------------------------------------------------------------------
# source: qef_filter.py (futterman_min_phase, apply_filter) — copied
# to avoid that script's module-level os.makedirs
# ---------------------------------------------------------------------
def futterman_min_phase(nfft, fs, tstar):
    """Causal F_min(f) with |F| = exp(-pi f t*) (cepstral construction)."""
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


# ---------------------------------------------------------------------
# source: heldout_baseline.py (ols, usbm, fisica, loao from c1_baseline)
# ---------------------------------------------------------------------
def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def usbm(train, teste):
    X = np.column_stack([
        np.ones(len(train)),
        [np.log(p['d'] / np.sqrt(p['m'])) for p in train]])
    b = ols(X, np.log([p['ppv'] for p in train]))
    return np.exp(b[0] + b[1] * np.array(
        [np.log(p['d'] / np.sqrt(p['m'])) for p in teste]))


def fisica(pares_cfg):
    k = {(p['ev'], p['st']): p for p in pares_cfg}

    def prever(train, teste):
        tr = [k[(p['ev'], p['st'])] for p in train
              if (p['ev'], p['st']) in k]
        X = np.column_stack([np.ones(len(tr)),
                             [np.log(p['d']) for p in tr],
                             [np.log(p['m']) for p in tr]])
        b = ols(X, np.log([p['scale'] for p in tr]))
        out = []
        for p in teste:
            q = k.get((p['ev'], p['st']))
            if q is None:
                out.append(np.nan)
                continue
            s_hat = np.exp(b[0] + b[1] * np.log(q['d'])
                           + b[2] * np.log(q['m']))
            out.append(q['syn_raw'] * s_hat)
        return np.array(out)
    return prever


def loao(pares, prever):
    errs = {}
    for area in AREAS:
        train = [p for p in pares if p['area'] != area]
        teste = [p for p in pares if p['area'] == area]
        if not teste:
            continue
        pred = prever(train, teste)
        sgn = np.log10(pred / np.array([p['ppv'] for p in teste]))
        errs[area] = (
            np.abs(sgn),
            np.array([p['d'] for p in teste]),
            np.array([p['m'] for p in teste]),
            [(p['ev'], p['st']) for p in teste],
            sgn)
    return errs


def strat_sd(errs, thr=10.0):
    """median near/far factors in SD=d/sqrt(m), B–D."""
    out = {}
    for lo, hi, tag in ((0.0, thr, 'near'), (thr, 1e12, 'far')):
        sel = np.concatenate(
            [errs[a][0][(~np.isnan(errs[a][0]))
                        & (errs[a][1] / np.sqrt(errs[a][2]) >= lo)
                        & (errs[a][1] / np.sqrt(errs[a][2]) < hi)]
             for a in AREAS if a != 'E2_2106' and a in errs])
        sgn = np.concatenate(
            [errs[a][4][(~np.isnan(errs[a][4]))
                        & (errs[a][1] / np.sqrt(errs[a][2]) >= lo)
                        & (errs[a][1] / np.sqrt(errs[a][2]) < hi)]
             for a in AREAS if a != 'E2_2106' and a in errs])
        out[tag] = dict(med=round(float(np.median(sel)), 3),
                        factor=round(float(10 ** np.median(sel)), 2),
                        n=int(len(sel)),
                        med_signed=round(float(np.median(sgn)), 3),
                        frac_over=round(float(np.mean(sgn > 0)), 2))
    return out


def flat_bd(errs):
    flat = {}
    for a, t in errs.items():
        if a == 'E2_2106':
            continue
        for e, d, m, k, sg in zip(*t):
            if np.isfinite(e):
                flat[k] = (float(e), float(d), float(m), float(sg))
    return flat


# ---------------------------------------------------------------------
# metrics chain per pair, with optional t*(d) filter
# ---------------------------------------------------------------------
def tstar_de(variante, leis, area, d):
    if variante == 'none':
        return 0.0
    if variante == 'global':
        g = leis['GLOBAL']
        return max(0.0, g['kappa_s'] + g['dtstar_dd'] * d)
    if variante == 'area':
        g = leis.get(area, leis['GLOBAL'])
        return max(0.0, g['kappa_s'] + g['dtstar_dd'] * d)
    if variante == 'slope':
        return leis['GLOBAL']['dtstar_dd'] * d
    raise ValueError(variante)


def process_event(ev, ev_cfg, leis, rows):
    field = load_field_for(ev, ev_cfg)
    if not field:
        print('%s: no field segments_signature — skipped' % ev)
        return
    rdir = os.path.join(RES_REMOTO, ev)
    if not os.path.exists(os.path.join(rdir, 'rec_model.rsf')):
        print('%s: no 1 m run — skipped' % ev)
        return
    with open(os.path.join(rdir, 'geometry_effective.json')) as f:
        geo = json.load(f)
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    rec, dt = read_rsf(os.path.join(rdir, 'rec_model.rsf'))
    if not np.isfinite(rec).all():
        print('%s: NaN/Inf — excluded' % ev)
        return
    fs_syn = 1.0 / dt
    nt = rec.shape[0]
    t_syn = np.arange(nt) * dt
    dur_syn = nt * dt
    area = AREA_OF_EV[ev]

    for r in geo['receivers']:
        serial = next((s for s, fd in field.items()
                       if abs(fd['xm'] - r['x_m']) < 1.0
                       and abs(fd['ym'] - r['y_m']) < 1.0), None)
        if serial is None:
            continue
        k = r['idx']
        d3 = r['dist3d_m']
        vz0 = np.gradient(rec[:, 0, k], dt)
        vx0 = np.gradient(rec[:, 1, k], dt)
        vy0 = np.gradient(rec[:, 2, k], dt)
        az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
        fd = field[serial]
        tf, fs = fd['t'], fd['fs']

        for variante in VARIANTES:
            ts = tstar_de(variante, leis, area, d3)
            if ts > 0.0:
                vz = apply_filter(vz0, fs_syn, ts)
                vx = apply_filter(vx0, fs_syn, ts)
                vy = apply_filter(vy0, fs_syn, ts)
            else:
                vz, vx, vy = vz0, vx0, vy0
            V = band_filter(-vz, fs_syn)
            R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
            T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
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

            xs_full = np.zeros_like(sV)
            xs_full[lag:] = sV[:len(sV) - lag]
            mwin = (tf >= lag_s) & (tf <= lag_s + dur_syn)
            xf, xs = fd['V'][mwin], xs_full[mwin]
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
            corr = num / (np.linalg.norm(xf) * np.linalg.norm(xs) + 1e-30)
            pol = 1 if corr >= 0 else -1
            xs = xs * pol
            corr = abs(corr)
            a = float(np.dot(xf, xs) / (np.dot(xs, xs) + 1e-30))
            rows.append(dict(
                evkey=ev, area=AREA_SHORT[area], station='R%02d' % k,
                serial=serial, dist_m=round(d3, 1), variante=variante,
                tstar_ms=round(1e3 * ts, 2), lag_s=round(lag_s, 4),
                corr=round(corr, 3), scale='%.4e' % a,
                ppv_field=round(float(np.max(np.abs(xf))), 3),
                syn_raw='%.4e' % float(np.max(np.abs(xs))),
                ppv_syn_scaled=round(float(a * np.max(np.abs(xs))), 3),
                fc_field=round(centroid(xf, fs), 2),
                fc_syn=round(centroid(xs, fs), 2)))


def main():
    ev_cfg = json.load(open(EVJSON))
    leis = json.load(open(QEFJSON))['leis']
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = 153.0

    eventos = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
        ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]
    rows = []
    for ev in eventos:
        process_event(ev, ev_cfg, leis, rows)
        print('%s ok (%d cumulative rows)' % (ev, len(rows)))

    csv_path = os.path.join(OUT_DADOS, 'stage0_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('✓ %s (%d rows)' % (csv_path, len(rows)))

    # ---- sanity check: variant none should reproduce metrics_batch (1m, V)
    art = {}
    for r in csv.DictReader(open(METRICS_ART)):
        if r['config'] == '1m' and r['comp'] == 'V':
            art[(r['evkey'], r['station'])] = (float(r['corr']),
                                               float(r['scale']))
    dcorr, dscale = [], []
    for r in rows:
        if r['variante'] != 'none':
            continue
        a0 = art.get((r['evkey'], r['station']))
        if a0 is None:
            continue
        dcorr.append(abs(r['corr'] - a0[0]))
        dscale.append(abs(float(r['scale']) / a0[1] - 1.0))
    print('sanity check vs metrics_batch: max|dcorr|=%.4f  '
          'max|dscale/scale|=%.4f  (n=%d)'
          % (max(dcorr), max(dscale), len(dcorr)))
    if max(dcorr) > 5e-3 or max(dscale) > 5e-3:
        print('!! WARNING: chain replication diverges from the paper')

    # ---- site law + LOAO per variant
    resumo = {}
    for variante in VARIANTES:
        pares = []
        seen = set()
        for r in rows:
            if r['variante'] != variante:
                continue
            key = (r['evkey'], r['station'])
            if key in seen or charge.get(r['evkey']) is None:
                continue
            seen.add(key)
            area_full = AREA_OF_EV[r['evkey']]
            pares.append(dict(
                ev=r['evkey'], area=area_full, st=r['station'],
                d=float(r['dist_m']), m=float(charge[r['evkey']]),
                ppv=float(r['ppv_field']),
                syn_raw=float(r['syn_raw']), scale=float(r['scale'])))

        # global site law (all areas, just to report b,c)
        X = np.column_stack([np.ones(len(pares)),
                             [np.log(p['d']) for p in pares],
                             [np.log(p['m']) for p in pares]])
        beta = ols(X, np.log([p['scale'] for p in pares]))

        errs_u = loao(pares, usbm)
        errs_f = loao(pares, fisica(pares))
        s_u, s_f = strat_sd(errs_u), strat_sd(errs_f)
        pooled_bd = np.concatenate(
            [errs_f[a][0][~np.isnan(errs_f[a][0])]
             for a in AREAS if a != 'E2_2106' and a in errs_f])
        resumo[variante] = dict(
            n=len(pares), lei_sitio=dict(a=round(float(beta[0]), 3),
                                         b=round(float(beta[1]), 3),
                                         c=round(float(beta[2]), 3)),
            usbm=s_u, fisica=s_f,
            fisica_pooled_bd_factor=round(
                float(10 ** np.median(pooled_bd)), 2),
            flat=flat_bd(errs_f))
        print('%-6s law: b=%.2f c=%.2f | physics SD<10 x%.2f (n=%d) '
              'SD>=10 x%.2f (n=%d) | pooled B-D x%.2f | USBM x%.2f/x%.2f'
              % (variante, beta[1], beta[2],
                 s_f['near']['factor'], s_f['near']['n'],
                 s_f['far']['factor'], s_f['far']['n'],
                 resumo[variante]['fisica_pooled_bd_factor'],
                 s_u['near']['factor'], s_u['far']['factor']))
        print('       bias (signed dex): physics near %+.3f (over %d%%) '
              'far %+.3f (over %d%%)'
              % (s_f['near']['med_signed'],
                 int(100 * s_f['near']['frac_over']),
                 s_f['far']['med_signed'],
                 int(100 * s_f['far']['frac_over'])))

    # ---- paired by pair: variant − none (B–D, SD cuts)
    base = resumo['none']['flat']
    pareada = {}
    for variante in ('global', 'area', 'slope'):
        cur = resumo[variante]['flat']
        for tag, cond in (('near_sd', lambda d, m: d / np.sqrt(m) < 10),
                          ('far_sd', lambda d, m: d / np.sqrt(m) >= 10)):
            dif = np.array([cur[k][0] - base[k][0] for k in cur
                            if k in base and cond(cur[k][1], cur[k][2])])
            pareada.setdefault(variante, {})[tag] = dict(
                med_dex=round(float(np.median(dif)), 3),
                factor=round(float(10 ** np.median(dif)), 2),
                n=int(len(dif)),
                n_melhor=int(np.sum(dif < 0)))
        p = pareada[variante]
        print('paired %s−none: near %.3f dex (better %d/%d) | far %.3f '
              'dex (better %d/%d)'
              % (variante, p['near_sd']['med_dex'],
                 p['near_sd']['n_melhor'], p['near_sd']['n'],
                 p['far_sd']['med_dex'], p['far_sd']['n_melhor'],
                 p['far_sd']['n']))

    for v in resumo:
        del resumo[v]['flat']
    with open(os.path.join(OUT_DADOS, 'stage0_summary.json'), 'w') as f:
        json.dump(dict(variantes=resumo, pareada_vs_none=pareada,
                       leis_usadas=leis), f, indent=2, ensure_ascii=False)
    print('✓ stage0_summary.json')

    # ---- figure: near/far factors per variant (physics) + USBM ref
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(VARIANTES))
    near = [resumo[v]['fisica']['near']['factor'] for v in VARIANTES]
    far = [resumo[v]['fisica']['far']['factor'] for v in VARIANTES]
    ax.bar(x - 0.18, near, 0.34, color='tab:blue',
           label='physics chain, SD<10')
    ax.bar(x + 0.18, far, 0.34, color='tab:red',
           label='physics chain, SD>=10')
    ax.axhline(resumo['none']['usbm']['far']['factor'], color='k',
               ls='--', lw=1, label='USBM, SD>=10')
    ax.set_xticks(x)
    ax.set_xticklabels(['elastic\n(none)', 'Futterman\nglobal law',
                        'Futterman\narea law', 'Futterman\nslope only'])
    ax.set_ylabel('held-out median error factor (B–D)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    ax.set_title('Stage 0: how much of the far-field deficit does '
                 'measured t*(d) close?')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, 'stage0_fatores.png'), dpi=150)
    print('✓ stage0_fatores.png')


if __name__ == '__main__':
    main()
