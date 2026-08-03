#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
heldout_baseline — the held-out empirical baseline of the paper, plus
the supporting checks that share its inputs. This is the analysis
behind the leave-one-area-out comparison table (empirical
scaled-distance law vs. the physics-based chains) and the near/far
stratification quoted with it. Blocks:
  C1  held-out empirical baseline (leave-one-area-out): USBM vs. the
      physical chain (1 m and L25/dx25) on the same 77 pairs; round 4:
      primary stratification by
      SD = d/√m (threshold 10, sweep 8-12), paired L25-USBM difference
      per pair and Futterman decrement between bins;
  C5a horizontal under-prediction factor (R/T scales vs. V);
  C6  STF invariance with charge: held-out from stf_transfer.json
      stratified by charge (de-meaned per area);
  C8  fraction of the field PPV that survives the 2-40 Hz band, per
      distance range (raw traces from segments_signature/ and
      segments_batch/);
  C10 per-event Spearman cross-check (summary_batch.json).
Numeric and deterministic; the values that go into the text are
independently replicated in the manuscript pipeline (not distributed).
Usage: ../0.Environment/run_madagascar.sh "python3 .../heldout_baseline.py"
"""
import csv
import json
import math
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(SCRIPT_DIR, 'RESULTS', 'data')
EVJSON = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'events.json')

from stf_transfer import AREAS, band_filter  # noqa: E402

AREA_OF_EV = {e: a for a, (evs, _) in AREAS.items() for e in evs}
AREA_SHORT = {'E2_2106': 'A', 'W_1911': 'B', 'N_2023': 'C', 'S_2023': 'D'}
BINS_C8 = [(0, 100), (100, 300), (300, 800)]


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _rank_medio(x):
    """ranks with averaging on ties (correct Spearman under ties)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind='stable')
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = _rank_medio(a), _rank_medio(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def carrega_pares(config):
    """Unique event×station pairs (V comp) for the requested config."""
    ev = json.load(open(EVJSON))['events']
    charge = {k: v.get('charge_kg') for k, v in ev.items()}
    charge['2'] = 153.0
    seen, pares = set(), []
    for r in csv.DictReader(open(os.path.join(DADOS, 'metrics_batch.csv'))):
        if r['config'] != config or r['comp'] != 'V':
            continue
        key = (r['evkey'], r['station'])
        if key in seen or charge.get(r['evkey']) is None:
            continue
        seen.add(key)
        pares.append(dict(
            ev=r['evkey'], area=AREA_OF_EV[r['evkey']], st=r['station'],
            ser=r['serial'], d=float(r['dist_m']),
            m=float(charge[r['evkey']]), ppv=float(r['ppv_field']),
            syn_raw=float(r['ppv_syn_scaled']) / float(r['scale']),
            scale=float(r['scale']), fc=float(r['fc_field'])))
    return pares


# ---------------------------------------------------------------- C1
def c1_baseline():
    print('=' * 72)
    print('C1 — held-out baseline (leave-one-area-out), error in '
          '|log10(pred/obs)|')
    p1 = carrega_pares('1m')
    p25 = carrega_pares('L25dx25')
    k25 = {(p['ev'], p['st']): p for p in p25}
    metodos = {}

    def loao(pares, prever):
        """prever(train, teste) -> predicted ppv; returns errors per area."""
        errs = {}
        for area in AREAS:
            train = [p for p in pares if p['area'] != area]
            teste = [p for p in pares if p['area'] == area]
            if not teste:
                continue
            pred = prever(train, teste)
            errs[area] = (
                np.abs(np.log10(pred /
                                np.array([p['ppv'] for p in teste]))),
                np.array([p['d'] for p in teste]),
                np.array([p['m'] for p in teste]),
                np.array([p['fc'] for p in teste]),
                [(p['ev'], p['st']) for p in teste])
        return errs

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

    metodos['USBM (d/sqrt(m))'] = loao(p1, usbm)
    metodos['fisica 1m + lei do sitio'] = loao(p1, fisica(p1))
    metodos['fisica L25/dx25 + lei'] = loao(p1, fisica(p25))

    hdr = '  %-24s' + ''.join('  %6s' % AREA_SHORT[a] for a in AREAS) \
        + '  pooled'
    print(hdr % 'method')
    out = {}
    for nome, errs in metodos.items():
        pooled = np.concatenate([t[0][~np.isnan(t[0])]
                                 for t in errs.values()])
        bd = np.concatenate([errs[a][0][~np.isnan(errs[a][0])]
                             for a in AREAS if a != 'E2_2106'])
        linha = '  %-24s' % nome
        row = {}
        for a in AREAS:
            e = errs[a][0][~np.isnan(errs[a][0])]
            row[AREA_SHORT[a]] = round(float(np.median(e)), 3)
            linha += '  %6.2f' % np.median(e)
        row['pooled'] = round(float(np.median(pooled)), 3)
        row['pooled_factor'] = round(float(10 ** np.median(pooled)), 2)
        row['pooled_bd'] = round(float(np.median(bd)), 3)
        row['pooled_bd_factor'] = round(float(10 ** np.median(bd)), 2)
        # F2: distance stratification (B-D, same bins as in the text)
        row['strat'] = {}
        for lo, hi, tag in ((0.0, 100.0, 'near'), (100.0, 1e12, 'far')):
            sel = np.concatenate(
                [errs[a][0][(~np.isnan(errs[a][0]))
                            & (errs[a][1] >= lo) & (errs[a][1] < hi)]
                 for a in AREAS if a != 'E2_2106'])
            row['strat'][tag] = dict(
                med=round(float(np.median(sel)), 3),
                factor=round(float(10 ** np.median(sel)), 2),
                n=int(len(sel)))

        # M-SD: primary stratification by scaled distance
        # SD = d/sqrt(m) with threshold 10 m/kg^1/2 (USBM convention;
        # same cutoff as tabosa2026when) + sweep 8-12
        def _bin_sd(lo, hi):
            return np.concatenate(
                [errs[a][0][(~np.isnan(errs[a][0]))
                            & (errs[a][1] / np.sqrt(errs[a][2]) >= lo)
                            & (errs[a][1] / np.sqrt(errs[a][2]) < hi)]
                 for a in AREAS if a != 'E2_2106'])
        def _bin_sd_vals(lo, hi):
            return np.concatenate(
                [(errs[a][1] / np.sqrt(errs[a][2]))[
                    (~np.isnan(errs[a][0]))
                    & (errs[a][1] / np.sqrt(errs[a][2]) >= lo)
                    & (errs[a][1] / np.sqrt(errs[a][2]) < hi)]
                 for a in AREAS if a != 'E2_2106'])
        row['strat_sd'] = {}
        for lo, hi, tag in ((0.0, 10.0, 'near'), (10.0, 1e12, 'far')):
            sel = _bin_sd(lo, hi)
            sds = _bin_sd_vals(lo, hi)
            row['strat_sd'][tag] = dict(
                med=round(float(np.median(sel)), 3),
                factor=round(float(10 ** np.median(sel)), 2),
                n=int(len(sel)),
                sd_min=round(float(sds.min()), 2),
                sd_max=round(float(sds.max()), 2))
        row['sd_sweep'] = {}
        for thr in (8, 9, 10, 11, 12):
            near, far = _bin_sd(0.0, float(thr)), _bin_sd(float(thr), 1e12)
            row['sd_sweep']['%d' % thr] = dict(
                near_factor=round(float(10 ** np.median(near)), 2),
                far_factor=round(float(10 ** np.median(far)), 2),
                n_near=int(len(near)))
        out[nome] = row
        linha += '  %6.2f  (x%.1f) | B-D %6.2f (x%.1f)' % (
            np.median(pooled), 10 ** np.median(pooled),
            np.median(bd), 10 ** np.median(bd))
        linha += ' | <100m x%.1f (n=%d) >=100m x%.1f (n=%d)' % (
            row['strat']['near']['factor'], row['strat']['near']['n'],
            row['strat']['far']['factor'], row['strat']['far']['n'])
        linha += ' | SD<10 x%.1f (n=%d) SD>=10 x%.1f (n=%d)' % (
            row['strat_sd']['near']['factor'],
            row['strat_sd']['near']['n'],
            row['strat_sd']['far']['factor'],
            row['strat_sd']['far']['n'])
        print(linha)
    n25 = sum(1 for p in p1 if (p['ev'], p['st']) in k25)
    print('  n=%d pairs (1m); %d with an L25/dx25 pair' % (len(p1), n25))

    # M-SD: paired L25-USBM difference per pair (B-D), at both cuts
    # (the near-field claim in the text anchors here: paired median, not
    # difference of column medians)
    def _flat(errs):
        flat = {}
        for a, t in errs.items():
            if a == 'E2_2106':
                continue
            for e, d, m, fc, k in zip(*t):
                if np.isfinite(e):
                    flat[k] = (float(e), float(d), float(m), float(fc))
        return flat

    eu = _flat(metodos['USBM (d/sqrt(m))'])
    el = _flat(metodos['fisica L25/dx25 + lei'])
    paired = {}
    for tag, cond in (
            ('near_sd', lambda d, m: d / np.sqrt(m) < 10),
            ('far_sd', lambda d, m: d / np.sqrt(m) >= 10),
            ('near_d', lambda d, m: d < 100),
            ('far_d', lambda d, m: d >= 100)):
        dif = np.array([el[k][0] - eu[k][0] for k in el
                        if k in eu and cond(el[k][1], el[k][2])])
        n_p = int(len(dif))
        nb_p = int((dif < 0).sum())
        k_p = min(nb_p, n_p - nb_p)
        p_sign = min(1.0, 2.0 * sum(math.comb(n_p, i)
                                    for i in range(k_p + 1)) / 2 ** n_p)
        paired[tag] = dict(med_dex=round(float(np.median(dif)), 3),
                           factor=round(float(10 ** np.median(dif)), 2),
                           n=n_p, n_better=nb_p,
                           p_sign=round(p_sign, 4))
        print('  paired L25-USBM %-7s median x%.2f  L25 better %d/%d'
              % (tag, paired[tag]['factor'], paired[tag]['n_better'],
                 paired[tag]['n']))

    # M2: Futterman decrement between the SD-bin medians, using the
    # measured slope of the global t*(d) law (qef_filter.json) and the
    # median field spectral centroid of the same B-D pairs
    lei = json.load(open(os.path.join(DADOS, 'qef_filter.json')))
    slope = float(lei['leis']['GLOBAL']['dtstar_dd'])   # s/m
    f1 = _flat(metodos['fisica 1m + lei do sitio'])
    sd_of = lambda v: v[1] / np.sqrt(v[2])  # noqa: E731
    d_near = float(np.median([v[1] for v in f1.values() if sd_of(v) < 10]))
    d_far = float(np.median([v[1] for v in f1.values() if sd_of(v) >= 10]))
    fc_med = float(np.median([v[3] for v in f1.values()]))
    dts = slope * (d_far - d_near)
    pred = float(np.exp(np.pi * fc_med * dts))

    def _obs(flat):
        near = [v[0] for v in flat.values() if sd_of(v) < 10]
        far = [v[0] for v in flat.values() if sd_of(v) >= 10]
        return float(10 ** (np.median(far) - np.median(near)))

    futt = dict(fc_med_hz=round(fc_med, 1), d_near_med=round(d_near, 0),
                d_far_med=round(d_far, 0), dtstar_ms=round(1e3 * dts, 1),
                pred_factor=round(pred, 2),
                obs_factor_1m=round(_obs(f1), 2),
                obs_factor_l25=round(_obs(el), 2))
    print('  Futterman bins SD: d %.0f->%.0f m, fc %.1f Hz, '
          'dt*=%.1f ms, pred x%.2f, obs 1m x%.2f, L25 x%.2f'
          % (d_near, d_far, fc_med, 1e3 * dts, pred,
             futt['obs_factor_1m'], futt['obs_factor_l25']))

    return dict(metodos=out, n_pares=len(p1), n_pares_l25=n25,
                paired=paired, futterman=futt)


# ---------------------------------------------------------------- C5a
def c5_horizontais():
    print('=' * 72)
    print('C5a — horizontals: optimal R/T scale relative to V (1m config)')
    rows = [r for r in csv.DictReader(
        open(os.path.join(DADOS, 'metrics_batch.csv')))
        if r['config'] == '1m']
    porpar = {}
    for r in rows:
        porpar.setdefault((r['evkey'], r['station']), {})[r['comp']] = r

    def amp_ratio(r):
        """field/synthetic amplitude factor, RAW, based on PPV
        (independent of correlation, unlike the LS scale)."""
        raw = float(r['ppv_syn_scaled']) / float(r['scale'])
        return float(r['ppv_field']) / raw

    ratios = {'R': [], 'T': []}
    corrs = {'V': [], 'R': [], 'T': []}
    for k, d in porpar.items():
        for c in 'VRT':
            if c in d:
                corrs[c].append(float(d[c]['corr']))
        if 'V' in d:
            av = amp_ratio(d['V'])
            for c in 'RT':
                if c in d and av > 0:
                    ratios[c].append(amp_ratio(d[c]) / av)
    out = {}
    for c in 'RT':
        arr = np.array(ratios[c])
        out[c] = dict(med=round(float(np.median(arr)), 3),
                      q1=round(float(np.percentile(arr, 25)), 3),
                      q3=round(float(np.percentile(arr, 75)), 3),
                      n=len(arr))
        print('  factor_%s/factor_V (raw field/syn PPV): median %.2f '
              '(IQR %.2f-%.2f, n=%d)'
              % (c, np.median(arr), np.percentile(arr, 25),
                 np.percentile(arr, 75), len(arr)))
    out['corr_med'] = {c: round(float(np.median(corrs[c])), 3)
                       for c in 'VRT'}
    print('  median corr per comp: ' + '  '.join(
        '%s=%.2f' % (c, np.median(corrs[c])) for c in 'VRT'))
    return out


# ---------------------------------------------------------------- C6
def c6_carga_stf():
    print('=' * 72)
    print('C6 — signature STF (153 kg) held-out, stratified by '
          'target event charge')
    ev = json.load(open(EVJSON))['events']
    charge = {k: v.get('charge_kg') for k, v in ev.items()}
    charge['2'] = 153.0
    j = json.load(open(os.path.join(DADOS, 'stf_transfer.json')))
    por_ev = {}
    for area, dd in j.items():
        for p in dd['pares']:
            if p['in_sample']:
                continue
            por_ev.setdefault(p['ev'], dict(area=area, corr=[], ganho=[]))
            por_ev[p['ev']]['corr'].append(p['corr_raw'])
            por_ev[p['ev']]['ganho'].append(p['ganho'])
    med_area = {a: np.median([np.median(v['corr'])
                              for e, v in por_ev.items() if v['area'] == a])
                for a in set(v['area'] for v in por_ev.values())}
    evs = sorted(por_ev, key=lambda e: charge.get(e, 0))
    ms, dcorr, ganho = [], [], []
    for e in evs:
        v = por_ev[e]
        m = charge.get(e)
        if m is None:
            continue
        c = float(np.median(v['corr']))
        g = float(np.median(v['ganho']))
        ms.append(m)
        dcorr.append(c - med_area[v['area']])
        ganho.append(g)
        print('  %-9s %s m=%3.0f kg  corr_med=%+.2f (Δarea %+.2f)  '
              'local_gain_med=%+.3f  n=%d'
              % (e, AREA_SHORT[v['area']], m, c, c - med_area[v['area']],
                 g, len(v['corr'])))
    rho_c = spearman(np.array(ms), np.array(dcorr))
    rho_g = spearman(np.array(ms), np.array(ganho))
    print('  Spearman(charge, corr de-meaned per area) = %+.2f  (n=%d '
          'events)' % (rho_c, len(ms)))
    print('  Spearman(charge, local refit gain)        = %+.2f' % rho_g)
    return dict(rho_carga_corr=round(rho_c, 3),
                rho_carga_ganho=round(rho_g, 3), n_eventos=len(ms))


# ---------------------------------------------------------------- C8
def c8_banda():
    print('=' * 72)
    print('C8 — fraction of the field PPV (V) that survives 2-40 Hz')
    dist = {}
    for r in csv.DictReader(open(os.path.join(DADOS, 'metrics_batch.csv'))):
        if r['config'] == '1m' and r['comp'] == 'V':
            dist[(r['evkey'], r['serial'])] = float(r['dist_m'])
    regs = []
    seg_e2 = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'segments_signature')
    for m in json.load(open(os.path.join(seg_e2, 'index.json'))):
        if m['blast'] != 'Signature':
            continue
        d = np.genfromtxt(os.path.join(
            seg_e2, '%s_Signature.csv' % m['rec']),
            delimiter=',', names=True)
        regs.append(('2', m['rec'], d))
    seg_lt = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'segments_batch')
    for m in json.load(open(os.path.join(
            seg_lt, 'index.json')))['segmentos']:
        d = np.genfromtxt(os.path.join(seg_lt, m['csv']),
                          delimiter=',', names=True)
        regs.append((m['evkey'], m['rec'], d))
    fr = []
    for evk, rec, d in regs:
        if (evk, rec) not in dist:
            continue
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        v = d['Vert_mmps'] - d['Vert_mmps'].mean()
        fr.append((dist[(evk, rec)],
                   float(np.abs(band_filter(v, fs)).max()
                         / np.abs(v).max())))
    fr = np.array(fr)
    out = {'bins': []}
    for lo, hi in BINS_C8:
        sel = (fr[:, 0] >= lo) & (fr[:, 0] < hi)
        if sel.sum():
            out['bins'].append(dict(
                lo=lo, hi=hi, n=int(sel.sum()),
                med=round(float(np.median(fr[sel, 1])), 3),
                minimo=round(float(fr[sel, 1].min()), 3),
                p10=round(float(np.percentile(fr[sel, 1], 10)), 3)))
            print('  %3d-%3d m: n=%2d  median fraction %.2f  '
                  '(min %.2f, P10 %.2f)'
                  % (lo, hi, int(sel.sum()), np.median(fr[sel, 1]),
                     fr[sel, 1].min(), np.percentile(fr[sel, 1], 10)))
    out['global'] = dict(n=len(fr),
                         med=round(float(np.median(fr[:, 1])), 3),
                         p10=round(float(np.percentile(fr[:, 1], 10)), 3))
    print('  GLOBAL: n=%d  median %.2f  P10 %.2f'
          % (len(fr), np.median(fr[:, 1]), np.percentile(fr[:, 1], 10)))
    return out


# ---------------------------------------------------------------- C10
def c10_spearman():
    """Per-event Spearman between field PPV and RAW synthetic PPV
    (common scale ⇒ ranking-invariant). NB: the spearman_ppv_V from
    summary_batch.json is a different diagnostic (field PPV × 1/scale,
    pseudo-attenuation) and does NOT serve the Sect. 3.6 promise."""
    print('=' * 72)
    print('C10 — per-event Spearman: field PPV vs. raw synthetic PPV (V)')
    vals = {}
    for cfg in ('1m', 'L25dx25'):
        pares = carrega_pares(cfg)
        por_ev = {}
        for p in pares:
            por_ev.setdefault(p['ev'], []).append(p)
        for e in sorted(por_ev):
            pp = por_ev[e]
            if len(pp) < 3:
                continue
            rho = spearman(np.array([p['ppv'] for p in pp]),
                           np.array([p['syn_raw'] for p in pp]))
            vals.setdefault(cfg, {})[e] = (rho, len(pp))
    # empirical ranking baseline (N2): USBM with fixed charge within
    # the event ranks by scaled distance == -distance
    por_ev = {}
    for p in carrega_pares('1m'):
        por_ev.setdefault(p['ev'], []).append(p)
    vals['usbm'] = {}
    for e in sorted(por_ev):
        pp = por_ev[e]
        if len(pp) < 3:
            continue
        rho = spearman(np.array([p['ppv'] for p in pp]),
                       np.array([-p['d'] for p in pp]))
        vals['usbm'][e] = (rho, len(pp))
    evs = sorted(set(vals.get('1m', {})) | set(vals.get('L25dx25', {})))
    for e in evs:
        linha = '  %-9s %s' % (e, AREA_SHORT[AREA_OF_EV[e]])
        for cfg in ('1m', 'L25dx25'):
            if e in vals.get(cfg, {}):
                rho, n = vals[cfg][e]
                linha += '  %-8s rho=%+.2f (n=%d)' % (cfg, rho, n)
        print(linha)
    out = {}
    for cfg in ('1m', 'L25dx25', 'usbm'):
        arr = np.array([v[0] for v in vals.get(cfg, {}).values()])
        out[cfg] = dict(
            por_evento={e: dict(rho=round(v[0], 3), n=v[1])
                        for e, v in vals[cfg].items()},
            mediana=round(float(np.median(arr)), 3),
            n_eventos=len(arr), n_positivos=int((arr > 0).sum()))
        print('  median %-8s rho=%+.2f  (n=%d events; %d with rho>0)'
              % (cfg, np.median(arr), len(arr), int((arr > 0).sum())))
    w = sum(1 for e in vals['L25dx25']
            if vals['L25dx25'][e][0] > vals['usbm'][e][0] + 1e-9)
    l = sum(1 for e in vals['L25dx25']
            if vals['L25dx25'][e][0] < vals['usbm'][e][0] - 1e-9)
    t = len(vals['L25dx25']) - w - l
    out['l25_vs_usbm'] = dict(vitorias=w, derrotas=l, empates=t)
    print('  L25 vs USBM per event: %d wins, %d losses, '
          '%d ties' % (w, l, t))
    return out


# ---------------------------------------------------------------- N9
def c9_kappa0():
    """Refit t*(d) with kappa≡0 per area (robustness of the 2-parameter
    fit): slope = Σd·t*/Σd², Q = 1/(v_ref·slope)."""
    print('=' * 72)
    print('N9 — Q_ef with kappa≡0 (robustness), v_ref=2500 m/s')
    q = json.load(open(os.path.join(DADOS, 'qef_filter.json')))
    out = {}
    for a in ('E2_2106', 'W_1911', 'N_2023', 'S_2023', 'GLOBAL'):
        sub = [p for p in q['pares']
               if a == 'GLOBAL' or p['area'] == a]
        d = np.array([p['dist'] for p in sub])
        t = np.array([p['tstar'] for p in sub])
        slope = float((d * t).sum() / (d * d).sum())
        q0 = 1.0 / (2500.0 * slope)
        out[a] = dict(qef0=round(q0, 1), n=len(sub),
                      qef_2par=q['leis'][a]['Q_ef'])
        print('  %-8s n=%2d  Qef(k=0)=%6.1f   [2-par: %5.1f]'
              % (AREA_SHORT.get(a, 'G'), len(sub), q0,
                 q['leis'][a]['Q_ef']))
    return out


if __name__ == '__main__':
    res = dict(c1=c1_baseline(), c5a=c5_horizontais(), c6=c6_carga_stf(),
               c8=c8_banda(), c9k=c9_kappa0(), c10=c10_spearman())
    out = os.path.join(DADOS, 'heldout_baseline.json')
    with open(out, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % out)
