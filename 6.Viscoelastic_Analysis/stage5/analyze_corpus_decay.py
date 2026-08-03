#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_corpus_decay.py — Stage 5: distance-decay exponents at corpus
scale, and two reporting conventions
============================================================================

Three checks that share the same corpus inputs.

A) Distance-decay exponents. The paper quotes several exponents that
   look alike but measure different things over different populations.
   Here the SYNTHETIC decay is measured at corpus scale with exactly
   the recipe used for the field (log-log regression with per-event
   fixed effects, events with at least 4 pairs), for both tiers, so
   that the reconciliation rule "site-law exponent = field decay minus
   synthetic decay on the same pairs" becomes checkable on both
   branches instead of only on the viscoelastic one.

   The optimal scale s is a whole-waveform least-squares fit, not a
   ratio of peaks, so the rule is a TEST rather than an identity; the
   script also fits the distance slope of s under the same fixed
   effects, which is what makes the residual interpretable.

B) The centroid bias. It is reported as the MEDIAN OF THE PER-PAIR
   DIFFERENCES, which is not the difference between the two medians
   plotted in the spectral-centroid figure. Both conventions are
   computed and stored so the text can state which one it uses.

C) The held-out count per area in the source-transfer gate: one pair
   per area is the estimation pair, so held-out statistics run on
   n-1.

Output: RESULTS/stage5/data/corpus_decay.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_corpus_decay.py"
============================================================================
"""
import csv
import json
import math
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
METRICS = os.path.join(VF, 'RESULTS', 'data', 'metrics_batch.csv')
CSV5 = os.path.join(E5, 'data', 'corpus_visco_metrics.csv')
STF = os.path.join(VF, 'RESULTS', 'data', 'stf_transfer.json')
OUT = os.path.join(E5, 'data', 'corpus_decay.json')


def expoente_fe(obs_por_evento):
    """log-log fit with per-event fixed effects."""
    lx, ly, ne = [], [], 0
    for obs in obs_por_evento.values():
        if len(obs) < 4:
            continue
        ne += 1
        mx = sum(o[0] for o in obs) / len(obs)
        my = sum(o[1] for o in obs) / len(obs)
        for o in obs:
            lx.append(o[0] - mx)
            ly.append(o[1] - my)
    sxx = sum(v * v for v in lx)
    b = sum(u * v for u, v in zip(lx, ly)) / sxx
    s2 = sum((y - b * u) ** 2 for u, y in zip(lx, ly)) / (len(ly) - 1 - ne)
    return b, math.sqrt(s2 / sxx), ne, len(ly)


def main():
    met = list(csv.DictReader(open(METRICS)))
    rows5 = list(csv.DictReader(open(CSV5)))
    out = {}

    # ---- A) corpus distance exponents: field and both tiers ---------
    def por_evento(pares):
        g = {}
        for ev, d, y in pares:
            g.setdefault(ev, []).append((math.log(d), math.log(y)))
        return g

    vis1m = [r for r in met if r['config'] == '1m' and r['comp'] == 'V']
    campo = [(r['evkey'], float(r['dist_m']), float(r['ppv_field']))
             for r in vis1m]
    elast = [(r['evkey'], float(r['dist_m']),
              float(r['ppv_syn_scaled']) / float(r['scale']))
             for r in vis1m]
    visco = [(r['evkey'], float(r['dist_m']), float(r['syn_raw']))
             for r in rows5 if r['tier'] == 'visco']
    assert len(campo) == len(elast) == len(visco) == 77, (
        len(campo), len(elast), len(visco))

    dec = {}
    for tag, pares in (('campo', campo), ('elast_1m', elast),
                       ('visco_1m', visco)):
        b, se, ne, n = expoente_fe(por_evento(pares))
        dec[tag] = dict(expoente=round(b, 2), se=round(se, 2),
                        n_eventos=ne, n_pares=n)
        print('A) decay %-9s: %+.2f +- %.2f (%d events, %d pairs)'
              % (tag, b, se, ne, n))
    # sanity: the field exponent must reproduce the published value
    assert abs(dec['campo']['expoente'] + 1.07) < 0.005, dec['campo']

    # reconciliation: site law ~ field decay minus synthetic decay on
    # the same pairs. The scale s is a whole-waveform least-squares fit
    # and not a ratio of peaks, so this is a TEST, not a tautology. It
    # is measured with the same fixed-effects recipe; the PUBLISHED law
    # is a pooled fit that also carries a charge term, hence the second
    # line of the comparison.
    esc_el = [(r['evkey'], float(r['dist_m']), float(r['scale']))
              for r in vis1m]
    esc_vi = [(r['evkey'], float(r['dist_m']), float(r['scale']))
              for r in rows5 if r['tier'] == 'visco']
    rec = {}
    for tag, esc, b_lei in (('elast_1m', esc_el, -0.86),
                            ('visco_1m', esc_vi, -0.34)):
        prev = dec['campo']['expoente'] - dec[tag]['expoente']
        b_s, se_s, _, _ = expoente_fe(por_evento(esc))
        rec[tag] = dict(previsto=round(prev, 2),
                        escala_fe=round(b_s, 2), se_fe=round(se_s, 2),
                        residuo_identidade=round(prev - b_s, 2),
                        lei_publicada_agrupada=b_lei,
                        residuo_agrupado=round(b_s - b_lei, 2))
        print('A) reconciliation %-9s: field-syn %+.2f vs scale(FE) '
              '%+.2f (identity %+.2f); pooled law %+.2f '
              '(difference %+.2f)'
              % (tag, prev, b_s, prev - b_s, b_lei, b_s - b_lei))
    out['b1_decaimento_corpus'] = dict(decaimentos=dec,
                                       reconciliacao=rec)

    # ---- B) the two conventions for the centroid bias ---------------
    fc_campo = np.array([float(r['fc_field']) for r in vis1m])
    fc_el = np.array([float(r['fc_syn']) for r in vis1m])
    k1 = {(r['evkey'], r['station']): i for i, r in enumerate(vis1m)}
    fc_vi = np.full(77, np.nan)
    for r in rows5:
        if r['tier'] != 'visco':
            continue
        j = k1.get((r['evkey'], r['station']))
        if j is not None:
            fc_vi[j] = float(r['fc_syn'])
    assert not np.isnan(fc_vi).any()
    vies = {}
    for tag, arr in (('elast', fc_el), ('visco', fc_vi)):
        vies[tag] = dict(
            mediana_das_diferencas=round(float(np.median(
                arr - fc_campo)), 2),
            diferenca_das_medianas=round(float(np.median(arr)
                                               - np.median(fc_campo)), 2),
            mediana_sintetico=round(float(np.median(arr)), 2))
        print('B) bias %s: median of differences %+.2f Hz, difference '
              'of the medians %+.2f Hz'
              % (tag, vies[tag]['mediana_das_diferencas'],
                 vies[tag]['diferenca_das_medianas']))
    vies['mediana_campo'] = round(float(np.median(fc_campo)), 2)
    # sanity: reproduces the values published in the paper
    assert abs(vies['elast']['mediana_das_diferencas'] - 1.38) < 0.02
    assert abs(vies['visco']['mediana_das_diferencas'] - 0.82) < 0.02
    out['b2_vies_centroide'] = vies

    # ---- C) held-out count per area in the source-transfer gate -----
    stf = json.load(open(STF))
    hel = {}
    for k, v in stf.items():
        n_held = sum(1 for p in v['pares'] if not p['in_sample'])
        assert n_held == v['n_pares'] - 1, (k, n_held, v['n_pares'])
        hel[k] = dict(n_area=v['n_pares'], n_held_out=n_held)
    print('C) held out per area:',
          {k: v['n_held_out'] for k, v in hel.items()})
    out['b3_stf_held_out'] = hel

    json.dump(out, open(OUT, 'w'), indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
