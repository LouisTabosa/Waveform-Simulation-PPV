#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
test_centroid_trend.py — Stage 5: do the centroid curves capture the
TREND, or only the level?
============================================================================

A polyline of binned medians is easy to over-read: it mixes level and
trend, and the extreme bins hold few pairs. This script decides the
question numerically, on the same pairs as the spectral-centroid
figure, for each synthetic series against the field:

  A) slope of the centroid against log10(distance), in Hz per decade,
     with a bootstrap confidence interval, plus the probability that
     the slope has the same sign as the field's;
  B) per-pair deviation |fc_syn - fc_field| (median, mean, rms) and how
     often each series is the closest one to the field;
  C) per-pair correlation of fc_syn with fc_field (Pearson, Spearman);
  D) deviation per distance bin, using the same binning as the figure;
  E) one bin isolated, the range where the filtered series appears to
     do best, to check whether that impression survives pair by pair.

Series compared: field, 1-m elastic, the 1-m elastic passed through the
Futterman filter built from the fitted t*(d) law, the viscoelastic
tier, and the coarse averaged model.

Output: RESULTS/stage5/data/centroid_trend.json (plus printed tables)
Usage: python3 6.Viscoelastic_Analysis/stage5/test_centroid_trend.py
       (numpy only; runs outside the container)
============================================================================
"""
import csv, json, os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
RESD = os.path.join(PROJ, '5.Elastic_Analysis', 'RESULTS', 'data')
E5 = os.path.join(VE, 'RESULTS', 'stage5', 'data')

met = list(csv.DictReader(open(os.path.join(RESD, 'metrics_batch.csv'))))
e5 = list(csv.DictReader(open(os.path.join(E5, 'corpus_visco_metrics.csv'))))
fcf = json.load(open(os.path.join(RESD, 'fc_futterman.json')))['pares']

campo, um, l25, visco, futt, dist = {}, {}, {}, {}, {}, {}
for r in met:
    if r['comp'] != 'V':
        continue
    k = (r['evkey'], r['station'])
    if r['config'] == '1m':
        campo[k] = float(r['fc_field']); um[k] = float(r['fc_syn'])
        dist[k] = float(r['dist_m'])
    elif r['config'] == 'L25dx25':
        l25[k] = float(r['fc_syn'])
for r in e5:
    if r['tier'] == 'visco':
        visco[(r['evkey'], r['station'])] = float(r['fc_syn'])
for p in fcf:
    if p['config'] == '1m':
        futt[(p['ev'], p['station'])] = p['fc_filt']

ks = sorted(set(campo) & set(um) & set(l25) & set(visco) & set(futt))
d = np.array([dist[k] for k in ks]); ld = np.log10(d)
S = {'field': np.array([campo[k] for k in ks]),
     '1m': np.array([um[k] for k in ks]),
     '1m+t*': np.array([futt[k] for k in ks]),
     'visco': np.array([visco[k] for k in ks]),
     'L25': np.array([l25[k] for k in ks])}
def _rank(x):
    """Ranks with ties averaged, which is what Spearman is defined on.
    A plain double argsort breaks ties by input order, so its result
    would depend on how the rows happen to be sorted."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


print('common pairs: %d\n' % len(ks))
out = dict(_comment='Trend diagnostics for the spectral centroid, on '
                    'the same pairs as the centroid figure.',
           n_pares=len(ks))

rng = np.random.default_rng(7)
idx = rng.integers(0, len(ks), size=(4000, len(ks)))
print('A) SLOPE of fc vs log10(d)  [Hz per decade, 95% bootstrap CI]')
slopes = {}
for t, y in S.items():
    b = np.polyfit(ld, y, 1)[0]
    bs = np.array([np.polyfit(ld[i], y[i], 1)[0] for i in idx])
    slopes[t] = (b, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    print('   %-7s %+6.2f  [%+.2f, %+.2f]' % (t, b, slopes[t][1], slopes[t][2]))
out['inclinacao_hz_por_decada'] = {
    t: dict(b=round(v[0], 2), ic95=[round(v[1], 2), round(v[2], 2)])
    for t, v in slopes.items()}
print('   slope difference against the field (0 = same trend):')
for t in ('1m', '1m+t*', 'visco', 'L25'):
    dif = np.array([np.polyfit(ld[i], S[t][i], 1)[0] - np.polyfit(ld[i], S['field'][i], 1)[0] for i in idx])
    p_neg = float(np.mean(np.array([np.polyfit(ld[i], S[t][i], 1)[0] for i in idx]) < 0))
    out['inclinacao_hz_por_decada'][t].update(
        delta_vs_campo=round(slopes[t][0] - slopes['field'][0], 2),
        delta_ic95=[round(float(np.percentile(dif, 2.5)), 2),
                    round(float(np.percentile(dif, 97.5)), 2)],
        p_mesmo_sinal_do_campo=round(p_neg, 2))
    print('   %-7s %+6.2f  [%+.2f, %+.2f]  P(same sign as field)=%.2f'
          % (t, slopes[t][0] - slopes['field'][0], np.percentile(dif, 2.5),
             np.percentile(dif, 97.5), p_neg))

print('\nB) PER-PAIR DEVIATION |fc_syn - fc_field| (Hz)')
out['erro_por_par_hz'] = {}
for t in ('1m', '1m+t*', 'visco', 'L25'):
    e = np.abs(S[t] - S['field'])
    out['erro_por_par_hz'][t] = dict(mediana=round(float(np.median(e)), 2),
                                     media=round(float(e.mean()), 2),
                                     rms=round(float(np.sqrt((e**2).mean())), 2))
    print('   %-7s median %.2f | mean %.2f | rms %.2f' % (t, np.median(e), e.mean(), np.sqrt((e**2).mean())))
best = {t: 0 for t in ('1m', '1m+t*', 'visco', 'L25')}
for i in range(len(ks)):
    t = min(best, key=lambda t: abs(S[t][i] - S['field'][i]))
    best[t] += 1
print('   closest series to the field, per pair:', best)
out['n_pares_mais_proximos_do_campo'] = best

print('\nC) CORRELATION with the field')
out['correlacao_com_campo'] = {}
for t in ('1m', '1m+t*', 'visco', 'L25'):
    r = np.corrcoef(S[t], S['field'])[0, 1]
    rs = np.corrcoef(_rank(S[t]), _rank(S['field']))[0, 1]
    out['correlacao_com_campo'][t] = dict(pearson=round(float(r), 3),
                                          spearman=round(float(rs), 3))
    print('   %-7s pearson %+.3f | spearman %+.3f' % (t, r, rs))

print('\nD) PER BIN (medians; same binning as the figure)')
bins = np.geomspace(40, 800, 9)
rows = []
for i in range(len(bins) - 1):
    m = (d >= bins[i]) & (d < bins[i + 1])
    if m.sum() >= 3:
        rows.append((np.sqrt(bins[i] * bins[i+1]), int(m.sum()),
                     {t: float(np.median(S[t][m])) for t in S}))
print('   %6s %4s %7s %7s %7s %7s' % ('d(m)', 'n', 'field', '1m', '1m+t*', 'visco'))
for dm, n, v in rows:
    print('   %6.0f %4d %7.2f %7.2f %7.2f %7.2f' % (dm, n, v['field'], v['1m'], v['1m+t*'], v['visco']))
print('   |deviation from the field| per bin: mean / median')
for t in ('1m', '1m+t*', 'visco'):
    e = np.array([abs(v[t] - v['field']) for _, _, v in rows])
    nb = sum(1 for _, _, v in rows
             if abs(v[t]-v['field']) == min(abs(v[u]-v['field'])
                                            for u in ('1m', '1m+t*', 'visco')))
    out.setdefault('desvio_por_bin_hz', {})[t] = dict(
        media=round(float(e.mean()), 2), mediana=round(float(np.median(e)), 2),
        bins_em_que_e_o_melhor=nb, n_bins=len(rows))
    print('   %-7s %.2f / %.2f  (best in %d of %d bins)'
          % (t, e.mean(), np.median(e), nb, len(rows)))
out['bins'] = [dict(dist_m=round(dm, 1), n=n,
                    **{k: round(v[k], 2) for k in S}) for dm, n, v in rows]

print('\nE) THE 378-550 m BIN (where the filtered series seems to win)')
m = (d >= 378) & (d < 550)
print('   n=%d pairs, events: %s' % (m.sum(), sorted({ks[i][0] for i in np.where(m)[0]})))
ev, eu = np.abs(S['visco'][m] - S['field'][m]), np.abs(S['1m+t*'][m] - S['field'][m])
print('   |error| per pair, visco: %s' % np.round(ev, 1))
print('   |error| per pair, 1m+t*: %s' % np.round(eu, 1))
print('   median visco %.2f vs 1m+t* %.2f | filtered better on %d/%d pairs'
      % (np.median(ev), np.median(eu), int((eu < ev).sum()), int(m.sum())))
out['bin_378_550'] = dict(n=int(m.sum()),
                          mediana_erro_visco=round(float(np.median(ev)), 2),
                          mediana_erro_futt=round(float(np.median(eu)), 2),
                          filtrado_melhor_em=int((eu < ev).sum()))

pj = os.path.join(E5, 'centroid_trend.json')
with open(pj, 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print('\n✓ %s' % pj)
