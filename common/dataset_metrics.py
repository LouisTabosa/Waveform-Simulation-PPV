#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/01.dataset_metrics.py (the viscoelastic
tier against the field, at corpus scale).

The method is documented in that script.
"""
import csv
import json
import os
import sys
from math import comb

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import repo_paths as RP

from loao_chain import (                           # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, band_filter, centroid, envelope3,
    fisica, flat_bd, loao, ols, read_rsf, load_field_for, strat_sd,
    usbm)

LOTE = RP.BASELINE_1M
EVJSON = RP.EVENTS_JSON
METRICS_ART = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
QEFJSON = os.path.join(RP.ELASTIC_DATA, 'qef_filter.json')
OUT_DADOS = RP.ANALYSIS_DATA

EVENTOS = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
    ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]
TIERS = ('elast', 'visco')
CHARGE_E2 = 153.0


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    return float(np.corrcoef(ra, rb)[0, 1])


def teste_sinal(a, b):
    """Two-sided paired sign test: how often a > b, ties dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dif = a != b
    n = int(dif.sum())
    w = int((a[dif] > b[dif]).sum())
    p = min(1.0, 2.0 * sum(comb(n, k) for k in
                           range(max(w, n - w), n + 1)) / 2.0 ** n) \
        if n else 1.0
    return dict(a_ganha=w, n_sem_empate=n, n_empates=int(len(a) - n),
                p=float('%.2g' % p))


def fontes_do_evento(ev):
    """(elastic receiver file, viscoelastic receiver file, geometry)."""
    loc = os.path.join(RP.VISCO_RUNS, ev)
    par3 = json.load(open(os.path.join(loc, 'par3d.json')))
    art = os.path.join(LOTE, par3.get('run_artigo', ev))
    geo = json.load(open(os.path.join(loc, 'geometry_effective.json')))
    geo_art = json.load(open(os.path.join(
        art, 'geometry_effective.json')))
    # the local geometry must match the reference one (same pairs,
    # same source-receiver distances)
    assert len(geo['receivers']) == len(geo_art['receivers']), ev
    for a, b in zip(geo['receivers'], geo_art['receivers']):
        assert (abs(a['x_m'] - b['x_m']) < 1e-6
                and abs(a['y_m'] - b['y_m']) < 1e-6
                and abs(a['dist3d_m'] - b['dist3d_m']) < 1e-6), ev
    return (os.path.join(art, 'rec_model.rsf'),
            os.path.join(loc, 'dat_visco_vm1.rsf'), geo)


def metricas_par(rec, dt, geo, fd, r):
    """The standard chain applied to ONE pair: band-limit the synthetic
    and interpolate it onto the field record's own clock, align by
    three-component envelope with a causal lag, window on the
    synthetic support, refine the lag by +-60 ms, fix polarity, then
    return correlation and least-squares scale."""
    fs_syn = 1.0 / dt
    nt = rec.shape[0]
    t_syn = np.arange(nt) * dt
    dur_syn = nt * dt
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    k = r['idx']
    az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
    vz = np.gradient(rec[:, 0, k], dt)
    vx = np.gradient(rec[:, 1, k], dt)
    vy = np.gradient(rec[:, 2, k], dt)
    V = band_filter(-vz, fs_syn)
    R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
    T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
    tf, fs = fd['t'], fd['fs']
    interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
    sV, sR, sT = interp(V), interp(R), interp(T)

    env_f = envelope3(fd['V'], fd['Lg'], fd['Tr'])
    env_s = envelope3(sV, sR, sT)
    xc = np.correlate(env_f - env_f.mean(), env_s - env_s.mean(), 'full')
    lags_all = np.arange(len(xc)) - (len(env_s) - 1)
    okm = (lags_all >= 0) & (lags_all <= int(0.8 * fs))
    lag = int(lags_all[okm][np.argmax(xc[okm])])
    lag_s = lag / fs

    xs_full = np.zeros_like(sV)
    xs_full[lag:] = sV[:len(sV) - lag]
    mwin = (tf >= lag_s) & (tf <= lag_s + dur_syn)
    xf, xs = fd['V'][mwin], xs_full[mwin]
    if np.max(np.abs(xs)) == 0:
        return None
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
    corr = float(np.dot(xf, xs)
                 / (np.linalg.norm(xf) * np.linalg.norm(xs) + 1e-30))
    xs = xs * (1 if corr >= 0 else -1)
    corr = abs(corr)
    a = float(np.dot(xf, xs) / (np.dot(xs, xs) + 1e-30))

    # three-component PVS on the same window (invariant to the
    # horizontal orientation of the seismograph)
    def jan(x):
        y = np.zeros_like(x)
        y[lag:] = x[:len(x) - lag]
        return y[mwin]
    pvs_s = float(np.sqrt(jan(sV) ** 2 + jan(sR) ** 2
                          + jan(sT) ** 2).max())
    pvs_f = float(np.sqrt(fd['V'][mwin] ** 2 + fd['Lg'][mwin] ** 2
                          + fd['Tr'][mwin] ** 2).max())
    return dict(lag_s=round(lag_s, 4), corr=round(corr, 3),
                scale=a, ppv_field=float(np.max(np.abs(xf))),
                syn_raw=float(np.max(np.abs(xs))),
                ppv_syn_scaled=float(a * np.max(np.abs(xs))),
                pvs_field=pvs_f, pvs_syn_raw=pvs_s,
                fc_field=round(centroid(xf, fs), 2),
                fc_syn=round(centroid(xs, fs), 2))


def coleta():
    """rows: one line per (event, station, tier)."""
    ev_cfg = json.load(open(EVJSON))
    rows = []
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field:
            print('%s: no field segments, skipped' % ev)
            continue
        p_el, p_vi, geo = fontes_do_evento(ev)
        dados = {}
        for tier, p in (('elast', p_el), ('visco', p_vi)):
            rec, dt = read_rsf(p)
            if not np.isfinite(rec).all():
                print('%s/%s: NaN/Inf, event excluded' % (ev, tier))
                dados = None
                break
            dados[tier] = (rec, dt)
        if dados is None:
            continue
        n_ev = 0
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            fd = field[serial]
            for tier in TIERS:
                rec, dt = dados[tier]
                m = metricas_par(rec, dt, geo, fd, r)
                if m is None:
                    continue
                m.update(evkey=ev, area=AREA_SHORT[AREA_OF_EV[ev]],
                         station='R%02d' % r['idx'], serial=serial,
                         dist_m=round(r['dist3d_m'], 1), tier=tier)
                rows.append(m)
            n_ev += 1
        print('%s ok (%d stations; %d rows so far)'
              % (ev, n_ev, len(rows)))
    return rows


def sanidade(rows):
    """the elastic tier must reproduce the published elastic metrics
    (1-m configuration, vertical component)."""
    art = {}
    for r in csv.DictReader(open(METRICS_ART)):
        if r['config'] == '1m' and r['comp'] == 'V':
            art[(r['evkey'], r['station'])] = (float(r['corr']),
                                               float(r['scale']))
    dc, ds = [], []
    for r in rows:
        if r['tier'] != 'elast':
            continue
        a0 = art.get((r['evkey'], r['station']))
        if a0 is None:
            continue
        dc.append(abs(r['corr'] - a0[0]))
        ds.append(abs(r['scale'] / a0[1] - 1.0))
    out = dict(n=len(dc), max_dcorr=round(float(max(dc)), 4),
               max_dscale_rel=round(float(max(ds)), 4))
    ok = out['max_dcorr'] <= 5e-3 and out['max_dscale_rel'] <= 5e-3
    out['ok'] = bool(ok)
    print('sanity, elastic vs published metrics: max|dcorr|=%.4f  '
          'max|dscale/scale|=%.4f  (n=%d) %s'
          % (out['max_dcorr'], out['max_dscale_rel'], out['n'],
             'OK' if ok else '!! DIVERGE'))
    return out


def pares_do_tier(rows, tier, charge):
    pares, seen = [], set()
    for r in rows:
        if r['tier'] != tier:
            continue
        key = (r['evkey'], r['station'])
        if key in seen or charge.get(r['evkey']) is None:
            continue
        seen.add(key)
        pares.append(dict(ev=r['evkey'], area=AREA_OF_EV[r['evkey']],
                          st=r['station'], d=float(r['dist_m']),
                          m=float(charge[r['evkey']]),
                          ppv=float(r['ppv_field']),
                          syn_raw=float(r['syn_raw']),
                          scale=float(r['scale'])))
    return pares


def figura(out, by, chaves, png):
    """four panels: waveform, spectrum, ranking and held-out PPV."""
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
    ce = np.array([by['elast'][k]['corr'] for k in chaves])
    cv = np.array([by['visco'][k]['corr'] for k in chaves])
    ref = out['q1_waveform']['referencia_artigo']

    # (a) waveform, paired
    a = ax[0, 0]
    a.plot([0, 1], [ce, cv], color='0.75', lw=0.6, zorder=1)
    a.plot(np.zeros_like(ce), ce, 'o', ms=4, color='tab:blue', zorder=2)
    a.plot(np.ones_like(cv), cv, 'o', ms=4, color='tab:red', zorder=2)
    for x, v, c in ((0, np.median(ce), 'tab:blue'),
                    (1, np.median(cv), 'tab:red')):
        a.plot([x - 0.18, x + 0.18], [v, v], color=c, lw=3, zorder=3)
        a.annotate('%.3f' % v, (x, v), xytext=(x + 0.21, v),
                   color=c, fontsize=9, va='center')
    a.axhline(ref['corr_1m_futterman_in_sample'], color='k', ls='--',
              lw=1)
    a.annotate('ideal spectral correction (in-sample $t^*$): %.2f'
               % ref['corr_1m_futterman_in_sample'], (0.02, 0.96),
               xycoords='axes fraction', fontsize=8, va='top')
    a.set_xticks([0, 1])
    a.set_xticklabels(['elastic 1 m\n(reference chain)',
                       'viscoelastic 1 m\n(physics tier)'])
    a.set_xlim(-0.35, 1.45)
    a.set_ylabel('waveform correlation (V, standard chain)')
    a.set_title('(a) Waveform: %d station-event pairs'
                % out['n_pares'], fontsize=10)
    a.grid(alpha=0.3, axis='y')

    # (b) spectral centroid
    b = ax[0, 1]
    ff = np.array([by['elast'][k]['fc_field'] for k in chaves])
    for tier, col in (('elast', 'tab:blue'), ('visco', 'tab:red')):
        fs_ = np.array([by[tier][k]['fc_syn'] for k in chaves])
        b.plot(ff, fs_, 'o', ms=4, color=col, alpha=0.75,
               label='%s (median bias %+.2f Hz)'
               % ('elastic' if tier == 'elast' else 'viscoelastic',
                  out['q2_espectro'][tier]['vies_med']))
    lim = [min(ff.min(), 5), max(ff.max(), 20)]
    b.plot(lim, lim, 'k-', lw=1)
    b.set_xlabel('field spectral centroid (Hz)')
    b.set_ylabel('synthetic spectral centroid (Hz)')
    b.set_title('(b) Spectrum: the tier moves towards the field',
                fontsize=10)
    b.legend(fontsize=8, loc='upper left')
    b.grid(alpha=0.3)

    # (c) per-event ranking
    c = ax[1, 0]
    evs = list(out['q3_ranking']['por_evento'])
    x = np.arange(len(evs))
    ve = [out['q3_ranking']['por_evento'][e]['elast'] for e in evs]
    vv = [out['q3_ranking']['por_evento'][e]['visco'] for e in evs]
    vu = [out['q3_ranking']['por_evento'][e]['usbm'] for e in evs]
    c.bar(x - 0.2, ve, 0.38, color='tab:blue', label='elastic 1 m')
    c.bar(x + 0.2, vv, 0.38, color='tab:red', label='viscoelastic')
    c.plot(x, vu, 'k_', ms=16, mew=2, label='empirical law (ceiling)')
    c.axhline(0, color='k', lw=0.8)
    c.set_xticks(x)
    c.set_xticklabels(['%s/%s' % (AREA_SHORT[AREA_OF_EV[e]],
                                  e.split('_')[1] if '_' in e else e)
                       for e in evs], rotation=60, fontsize=7)
    c.set_ylabel('per-event Spearman of PPV ranking')
    c.set_title('(c) Ranking: median %+.2f to %+.2f (ceiling %+.2f)'
                % (out['q3_ranking']['mediana_elast'],
                   out['q3_ranking']['mediana_visco'],
                   out['q3_ranking']['mediana_usbm']), fontsize=10)
    c.legend(fontsize=8, ncol=1, loc='lower right')
    c.grid(alpha=0.3, axis='y')

    # (d) held-out scalar PPV
    d = ax[1, 1]
    q4 = out['q4_ppv_loao']
    lab = ['empirical\nlaw', 'elastic 1 m\nchain',
           'viscoelastic\nchain']
    xn = np.arange(3)
    near = [q4[k]['near']['factor'] for k in ('usbm', 'elast', 'visco')]
    far = [q4[k]['far']['factor'] for k in ('usbm', 'elast', 'visco')]
    d.bar(xn - 0.18, near, 0.34, color='tab:blue', label='SD < 10')
    d.bar(xn + 0.18, far, 0.34, color='tab:red', label='SD $\\geq$ 10')
    for xi, (u, v) in enumerate(zip(near, far)):
        d.annotate('%.2f' % u, (xi - 0.18, u), ha='center',
                   va='bottom', fontsize=8)
        d.annotate('%.2f' % v, (xi + 0.18, v), ha='center',
                   va='bottom', fontsize=8)
    d.set_xticks(xn)
    d.set_xticklabels(lab)
    d.set_ylabel('held-out median error factor (areas B–D)')
    d.set_title('(d) Scalar PPV: still spectrum-limited', fontsize=10)
    d.legend(fontsize=8)
    d.grid(alpha=0.3, axis='y')

    fig.suptitle('The physics tier at corpus scale: %d pairs over %d '
                 'events (%d with $\\geq$3 stations for ranking)'
                 % (out['n_pares'], out['n_eventos'],
                    out['q3_ranking']['n_eventos']), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=150)
    print('✓ %s' % png)
