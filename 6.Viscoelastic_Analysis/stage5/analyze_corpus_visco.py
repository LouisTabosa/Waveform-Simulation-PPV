#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_corpus_visco.py — Stage 5: the viscoelastic tier against the
field, at corpus scale
============================================================================

This is the central analysis of the reference tier. It applies the SAME
frozen processing chain to two tiers over the same station-event pairs:

  elast  = 1-m elastic reference, clamped-air surface (rec_model.rsf)
  visco  = 1-m viscoelastic, per-lithology Q, true free surface
           (dat_visco_vm1.rsf)

and answers four questions, in the order the argument needs them:

  Q1 waveform  does modelling the missing physics recover what an ideal
               spectral correction cannot? (median correlation against
               the field, compared with the in-sample Futterman ceiling)
  Q2 spectrum  does the synthetic spectral centroid come down to the
               field's, and does it track its decay with distance?
  Q3 ranking   does the within-event Spearman correlation of raw
               synthetic peaks against the field rise from the elastic
               level to the empirical law's baseline?
  Q4 scalar    leave-one-area-out scalar PPV (empirical law, elastic
               chain, viscoelastic chain), stratified near/far in
               scaled distance and pooled over the leakage-free areas,
               plus the site-law exponents each tier implies.

Nothing upstream is modified: the script reads the field data, the 1-m
elastic results and the viscoelastic run directories, and writes only
into its own RESULTS folder. The processing chain is imported rather
than reimplemented, and the elastic tier is re-checked against the
published elastic metrics before anything else runs.

Outputs: RESULTS/stage5/data/corpus_visco_metrics.csv (pair x tier)
         RESULTS/stage5/data/corpus_visco.json (summaries)
         RESULTS/stage5/figs/corpus_visco.png
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_corpus_visco.py"
============================================================================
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, VE)
from stage0_futterman_loao import (                           # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, band_filter, centroid, envelope3,
    fisica, flat_bd, loao, ols, read_rsf, load_field_for, strat_sd,
    usbm)

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
METRICS_ART = os.path.join(PROJ, '5.Elastic_Analysis',
                           'RESULTS', 'data', 'metrics_batch.csv')
QEFJSON = os.path.join(PROJ, '5.Elastic_Analysis',
                       'RESULTS', 'data', 'qef_filter.json')
OUT_DADOS = os.path.join(E5, 'data')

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
    loc = os.path.join(E3, 'runs', ev)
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
    """The frozen chain applied to ONE pair: band-limit the synthetic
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
    a.set_ylabel('waveform correlation (V, frozen chain)')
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


def main():
    os.makedirs(OUT_DADOS, exist_ok=True)
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2

    rows = coleta()
    campos = ['evkey', 'area', 'station', 'serial', 'dist_m', 'tier',
              'lag_s', 'corr', 'scale', 'ppv_field', 'syn_raw',
              'ppv_syn_scaled', 'pvs_field', 'pvs_syn_raw', 'fc_field',
              'fc_syn']
    csv_path = os.path.join(OUT_DADOS, 'corpus_visco_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items() if k in campos})
    n_par = len({(r['evkey'], r['station']) for r in rows})
    print('✓ %s (%d rows; %d pairs)' % (csv_path, len(rows), n_par))

    out = dict(_comment='Viscoelastic tier at corpus scale: one frozen '
                        'chain, two tiers over the same pairs. '
                        'elast = 1-m elastic reference (rec_model); '
                        'visco = dat_visco_vm1 (SLS attenuation under '
                        'the true free surface).',
               n_pares=n_par,
               n_eventos=len({r['evkey'] for r in rows}),
               sanidade_elast=sanidade(rows))

    by = {t: {(r['evkey'], r['station']): r for r in rows
              if r['tier'] == t} for t in TIERS}
    chaves = sorted(set(by['elast']) & set(by['visco']))

    # ---- Q1 waveform -----------------------------------------------
    print('\nQ1 waveform (vertical correlation, frozen chain):')
    q1 = {}
    for t in TIERS:
        c = np.array([by[t][k]['corr'] for k in chaves])
        q1[t] = dict(mediana=round(float(np.median(c)), 3),
                     media=round(float(c.mean()), 3),
                     p25=round(float(np.percentile(c, 25)), 3),
                     p75=round(float(np.percentile(c, 75)), 3))
    dif = np.array([by['visco'][k]['corr'] - by['elast'][k]['corr']
                    for k in chaves])
    q1['pareada_visco_menos_elast'] = dict(
        med_delta=round(float(np.median(dif)), 3),
        n_melhor=int((dif > 0).sum()), n=len(dif),
        sinal=teste_sinal([by['visco'][k]['corr'] for k in chaves],
                          [by['elast'][k]['corr'] for k in chaves]))
    rs = json.load(open(QEFJSON))['resumo']['GLOBAL']
    q1['referencia_artigo'] = dict(
        corr_1m=round(rs['corr_1m'], 3),
        corr_1m_futterman_lei=round(rs['corr_1m_qef'], 3),
        corr_1m_futterman_in_sample=round(rs['corr_1m_qef_ins'], 3),
        corr_modelo_medio_L25=round(rs['corr_w25'], 3))
    for t in TIERS:
        print('  %-6s median %.3f (IQR %.3f-%.3f)'
              % (t, q1[t]['mediana'], q1[t]['p25'], q1[t]['p75']))
    print('  paired visco-elast: %+.3f in correlation (better on %d/%d)'
          % (q1['pareada_visco_menos_elast']['med_delta'],
             q1['pareada_visco_menos_elast']['n_melhor'], len(dif)))
    # per event
    q1['por_evento'] = {}
    for ev in EVENTOS:
        ks = [k for k in chaves if k[0] == ev]
        if not ks:
            continue
        me = float(np.median([by['elast'][k]['corr'] for k in ks]))
        mv = float(np.median([by['visco'][k]['corr'] for k in ks]))
        gan = int(sum(by['visco'][k]['corr'] > by['elast'][k]['corr']
                      for k in ks))
        q1['por_evento'][ev] = dict(n=len(ks), elast=round(me, 3),
                                    visco=round(mv, 3), visco_ganha=gan)
    out['q1_waveform'] = q1

    # ---- Q2 spectrum -----------------------------------------------
    print('\nQ2 spectral centroid (Hz):')
    fcf = np.array([by['elast'][k]['fc_field'] for k in chaves])
    q2 = dict(campo_mediana=round(float(np.median(fcf)), 2))
    for t in TIERS:
        fcs = np.array([by[t][k]['fc_syn'] for k in chaves])
        q2[t] = dict(mediana=round(float(np.median(fcs)), 2),
                     vies_med=round(float(np.median(fcs - fcf)), 2),
                     n_acima=int((fcs > fcf).sum()))
        print('  %-6s median fc %.2f Hz | median bias %+.2f Hz '
              '| above the field on %d/%d'
              % (t, q2[t]['mediana'], q2[t]['vies_med'],
                 q2[t]['n_acima'], len(chaves)))
    print('  field  median fc %.2f Hz' % q2['campo_mediana'])
    out['q2_espectro'] = q2

    # ---- Q3 ranking ------------------------------------------------
    print('\nQ3 per-event PPV ranking (Spearman against the field):')
    q3 = {'por_evento': {}}
    acc = {t: [] for t in TIERS}
    acc['usbm'] = []
    acc['pvs_elast'], acc['pvs_visco'] = [], []
    for ev in EVENTOS:
        ks = [k for k in chaves if k[0] == ev]
        if len(ks) < 3:
            continue
        f = np.array([by['elast'][k]['ppv_field'] for k in ks])
        d = np.array([by['elast'][k]['dist_m'] for k in ks])
        r_u = spearman(f, -d)             # USBM: m fixo no evento
        e = dict(n=len(ks), usbm=round(r_u, 3))
        acc['usbm'].append(r_u)
        for t in TIERS:
            s = np.array([by[t][k]['syn_raw'] for k in ks])
            r = spearman(f, s)
            e[t] = round(r, 3)
            acc[t].append(r)
        fp = np.array([by['elast'][k]['pvs_field'] for k in ks])
        for t in TIERS:
            sp = np.array([by[t][k]['pvs_syn_raw'] for k in ks])
            r = spearman(fp, sp)
            e['pvs_' + t] = round(r, 3)
            acc['pvs_' + t].append(r)
        q3['por_evento'][ev] = e
        print('  %-9s n=%d | usbm %+.2f | elast %+.2f | visco %+.2f '
              '| PVS elast %+.2f visco %+.2f'
              % (ev, e['n'], e['usbm'], e['elast'], e['visco'],
                 e['pvs_elast'], e['pvs_visco']))
    for k, v in acc.items():
        q3['mediana_' + k] = round(float(np.median(v)), 3)
        q3['n_pos_' + k] = int(sum(x > 0 for x in v))
    q3['n_eventos'] = len(acc['usbm'])
    ge = sum(1 for ev in q3['por_evento']
             if q3['por_evento'][ev]['visco']
             > q3['por_evento'][ev]['elast'])
    q3['visco_melhor_que_elast'] = ge
    q3['sinal'] = dict(
        visco_vs_elast=teste_sinal(acc['visco'], acc['elast']),
        visco_vs_usbm=teste_sinal(acc['visco'], acc['usbm']),
        pvs_visco_vs_usbm=teste_sinal(acc['pvs_visco'], acc['usbm']))
    print('  sign test: visco>elast %d/%d (p=%s) | visco>usbm %d/%d (p=%s) '
          '| PVS visco>usbm %d/%d (p=%s)'
          % (q3['sinal']['visco_vs_elast']['a_ganha'],
             q3['sinal']['visco_vs_elast']['n_sem_empate'],
             q3['sinal']['visco_vs_elast']['p'],
             q3['sinal']['visco_vs_usbm']['a_ganha'],
             q3['sinal']['visco_vs_usbm']['n_sem_empate'],
             q3['sinal']['visco_vs_usbm']['p'],
             q3['sinal']['pvs_visco_vs_usbm']['a_ganha'],
             q3['sinal']['pvs_visco_vs_usbm']['n_sem_empate'],
             q3['sinal']['pvs_visco_vs_usbm']['p']))
    print('  MEDIANS (n=%d events): usbm %+.2f | elast %+.2f | '
          'visco %+.2f  (visco > elast on %d events)'
          % (q3['n_eventos'], q3['mediana_usbm'], q3['mediana_elast'],
             q3['mediana_visco'], ge))
    print('  PVS: elast %+.2f | visco %+.2f'
          % (q3['mediana_pvs_elast'], q3['mediana_pvs_visco']))
    out['q3_ranking'] = q3

    # ---- Q4 scalar PPV: site law + leave-one-area-out ---------------
    print('\nQ4 held-out scalar PPV (leave one area out):')
    q4 = {}
    pares = {t: pares_do_tier(rows, t, charge) for t in TIERS}
    errs_u = loao(pares['elast'], usbm)
    s_u = strat_sd(errs_u)
    pool_u = np.concatenate([errs_u[a][0][~np.isnan(errs_u[a][0])]
                             for a in AREAS
                             if a != 'E2_2106' and a in errs_u])
    q4['usbm'] = dict(near=s_u['near'], far=s_u['far'],
                      pooled_bd_factor=round(
                          float(10 ** np.median(pool_u)), 2),
                      por_area={AREA_SHORT[a]: round(float(
                          10 ** np.median(errs_u[a][0][
                              ~np.isnan(errs_u[a][0])])), 2)
                          for a in errs_u})
    q4['n_areas'] = {AREA_SHORT[a]: dict(
        teste=sum(1 for p in pares['elast'] if p['area'] == a),
        treino=sum(1 for p in pares['elast'] if p['area'] != a))
        for a in AREAS}
    flat_u = flat_bd(errs_u)
    print('  usbm   near x%.2f (n=%d) | far x%.2f (n=%d) | pooled B-D '
          'x%.2f' % (s_u['near']['factor'], s_u['near']['n'],
                     s_u['far']['factor'], s_u['far']['n'],
                     q4['usbm']['pooled_bd_factor']))
    flats = {}
    for t in TIERS:
        p = pares[t]
        X = np.column_stack([np.ones(len(p)),
                             [np.log(q['d']) for q in p],
                             [np.log(q['m']) for q in p]])
        beta = ols(X, np.log([q['scale'] for q in p]))
        errs = loao(p, fisica(p))
        s = strat_sd(errs)
        pool = np.concatenate([errs[a][0][~np.isnan(errs[a][0])]
                               for a in AREAS
                               if a != 'E2_2106' and a in errs])
        flats[t] = flat_bd(errs)
        q4[t] = dict(n=len(p),
                     lei_sitio=dict(a=round(float(beta[0]), 3),
                                    b=round(float(beta[1]), 3),
                                    c=round(float(beta[2]), 3)),
                     near=s['near'], far=s['far'],
                     pooled_bd_factor=round(
                         float(10 ** np.median(pool)), 2),
                     por_area={AREA_SHORT[a]: round(float(
                         10 ** np.median(errs[a][0][
                             ~np.isnan(errs[a][0])])), 2)
                         for a in errs})
        print('  %-6s law b=%+.2f c=%+.2f | near x%.2f (n=%d) | far '
              'x%.2f (n=%d) | pooled B–D x%.2f'
              % (t, beta[1], beta[2], s['near']['factor'],
                 s['near']['n'], s['far']['factor'], s['far']['n'],
                 q4[t]['pooled_bd_factor']))
        print('         signed bias (dex): near %+.3f (above on '
              '%d%%) | far %+.3f (above on %d%%)'
              % (s['near']['med_signed'],
                 int(100 * s['near']['frac_over']),
                 s['far']['med_signed'],
                 int(100 * s['far']['frac_over'])))
    # paired visco minus elast on the same B-D pairs
    comuns = sorted(set(flats['elast']) & set(flats['visco']))
    q4['pareada_visco_menos_elast'] = {}
    for tag, cond in (('near_sd', lambda d, m: d / np.sqrt(m) < 10),
                      ('far_sd', lambda d, m: d / np.sqrt(m) >= 10)):
        dd = np.array([flats['visco'][k][0] - flats['elast'][k][0]
                       for k in comuns
                       if cond(flats['elast'][k][1],
                               flats['elast'][k][2])])
        q4['pareada_visco_menos_elast'][tag] = dict(
            med_dex=round(float(np.median(dd)), 3),
            factor=round(float(10 ** np.median(dd)), 2),
            n=int(len(dd)), n_melhor=int((dd < 0).sum()))
        print('  paired visco-elast %s: %+.3f dex (x%.2f); visco '
              'better on %d/%d'
              % (tag, q4['pareada_visco_menos_elast'][tag]['med_dex'],
                 q4['pareada_visco_menos_elast'][tag]['factor'],
                 q4['pareada_visco_menos_elast'][tag]['n_melhor'],
                 len(dd)))
    # paired sign test over B-D (smaller error wins)
    q4['sinal_bd'] = dict(
        elast_pior_que_visco=teste_sinal(
            [flats['elast'][k][0] for k in comuns],
            [flats['visco'][k][0] for k in comuns]),
        visco_pior_que_usbm=teste_sinal(
            [flats['visco'][k][0] for k in comuns],
            [flat_u[k][0] for k in comuns]))
    print('  sign test B-D: elast worse than visco on %d/%d (p=%s) | visco '
          'worse than usbm on %d/%d (p=%s)'
          % (q4['sinal_bd']['elast_pior_que_visco']['a_ganha'],
             q4['sinal_bd']['elast_pior_que_visco']['n_sem_empate'],
             q4['sinal_bd']['elast_pior_que_visco']['p'],
             q4['sinal_bd']['visco_pior_que_usbm']['a_ganha'],
             q4['sinal_bd']['visco_pior_que_usbm']['n_sem_empate'],
             q4['sinal_bd']['visco_pior_que_usbm']['p']))
    out['q4_ppv_loao'] = q4

    figura(out, by, chaves, os.path.join(E5, 'figs',
                                         'corpus_visco.png'))

    pj = os.path.join(OUT_DADOS, 'corpus_visco.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('\n✓ %s' % pj)


if __name__ == '__main__':
    main()
