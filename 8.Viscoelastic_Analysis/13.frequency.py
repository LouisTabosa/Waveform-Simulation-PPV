#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spectral centroid, regulatory frequency and held-out baselines

Three frequencies per trace (vertical component):
  fc   spectral centroid over 1-60 Hz;
  fpk  peak of the power spectrum over 1-60 Hz;
  fzc  zero-crossing frequency of the half cycle that contains the PPV,
       f = 1 / (2 (t2 - t1)), with t1 and t2 the interpolated crossings
       around the peak: the frequency of the USBM RI 8507 / OSMRE criteria
       and, in field practice, of the Brazilian standard ABNT NBR 9653.
Field: in the analysis window (2-40 Hz) and also BROADBAND (record minus
its mean, whole segment) for fzc, which is what a seismograph reports.
Elastic and viscoelastic synthetics: analysis window.

Limit classes of NBR 9653:2018 by frequency: < 15 Hz, 15-40 Hz, > 40 Hz.
Class agreement between definitions, and between prediction and field.

Held-out baselines (LOAO by area, evaluated on B-D):
  B0 median field frequency of the training areas;
  B1 regression log f ~ log d on the training set;
  B2 log f ~ log d + log m on the training set;
  F  raw physics (frequency of the viscoelastic synthetic);
  Fc physics + median log bias learned on the training set.
Error = |log10(f_pred / f_field)|; paired comparisons with the event as
the unit (event_statistics).

Here the physics uses the global F0; 14.frequency_per_fold.py repeats the
evaluation with the physics calibrated per fold.

Gate: fc of field and synthetics reproduces dataset_metrics.csv.
"""
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')
from event_statistics import analisa  # noqa: E402
import dataset_metrics as ACV  # noqa: E402
from frequency import OUT, TIERS, classe, coleta, loao_freq  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = coleta()
    # gate
    dmax = max(max(abs(x['fc_campo'] - x['_pub_elast'][0]),
                   abs(x['fc_elast'] - x['_pub_elast'][1]),
                   abs(x['fc_visco'] - x['_pub_visco'][1]))
               for x in linhas)
    gate = dict(n=len(linhas), max_dfc_hz=round(float(dmax), 4),
                ok=bool(dmax <= 0.006))
    print('GATE:', gate)
    if not gate['ok']:
        sys.exit('gate failed')
    ev_cfg = json.load(open(ACV.EVJSON))['events']
    carga = {k: v.get('charge_kg') for k, v in ev_cfg.items()}
    carga['2'] = ACV.CHARGE_E2
    res = dict(_doc=__doc__, portao=gate)

    # (a) correspondence in the field
    def par(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        rs = np.corrcoef(np.argsort(np.argsort(a)),
                         np.argsort(np.argsort(b)))[0, 1]
        return dict(n=int(ok.sum()),
                    pearson_log=round(float(np.corrcoef(np.log(a),
                                                        np.log(b))[0, 1]), 3),
                    spearman=round(float(rs), 3),
                    razao_mediana=round(float(np.median(a / b)), 3),
                    mediana_abs_hz=round(float(np.median(np.abs(a - b))), 2),
                    concord_classe=round(float(np.mean(
                        [classe(x) == classe(y) for x, y in zip(a, b)])), 3))
    g = lambda k: [x[k] for x in linhas]                     # noqa: E731
    res['campo'] = dict(
        mediana_hz={k: round(float(np.nanmedian(g(k))), 2) for k in
                    ('fc_campo', 'fpk_campo', 'fzc_campo', 'fzc_campo_larga',
                     'fc_campo_larga')},
        fzc_larga_vs_fc=par(g('fzc_campo_larga'), g('fc_campo')),
        fzc_banda_vs_fc=par(g('fzc_campo'), g('fc_campo')),
        fzc_larga_vs_fzc_banda=par(g('fzc_campo_larga'), g('fzc_campo')),
        fpk_vs_fc=par(g('fpk_campo'), g('fc_campo')),
        classes_fzc_larga=np.bincount([classe(f) for f in
                                       g('fzc_campo_larga')
                                       if np.isfinite(f)],
                                      minlength=3).tolist(),
        classes_fc=np.bincount([classe(f) for f in g('fc_campo')],
                               minlength=3).tolist())
    print('field:', json.dumps(res['campo'], ensure_ascii=False))

    # (b) physical prediction (no adjustment) per definition
    res['previsao'] = {}
    for chave in ('fc', 'fpk', 'fzc'):
        for t in TIERS:
            res['previsao']['%s_%s' % (chave, t)] = dict(
                contra_banda=par(g('%s_%s' % (chave, t)),
                                 g(chave + '_campo')),
                contra_larga=(par(g('%s_%s' % (chave, t)),
                                  g('fzc_campo_larga'))
                              if chave == 'fzc' else None))

    # (c) held-out baselines, B-D, with event-level statistics
    res['baselines'] = {}
    for chave in ('fc', 'fzc'):
        prev = loao_freq(linhas, chave, carga)
        alvo = {(x['evkey'], x['station']): x for x in linhas
                if x['area'] != 'A'}
        err = {n: {k: abs(np.log10(v / alvo[k][chave + '_campo']))
                   for k, v in prev[n].items() if k in alvo
                   and np.isfinite(v) and np.isfinite(alvo[k][chave + '_campo'])}
               for n in prev}
        bl = dict(fator_mediano={n: round(float(10 ** np.median(
            list(e.values()))), 3) for n, e in err.items()},
            classe_ok={n: round(float(np.mean(
                [classe(prev[n][k]) == classe(alvo[k][chave + '_campo'])
                 for k in err[n]])), 3) for n in err},
            comparacoes={})
        for a, b in (('F', 'B0'), ('F', 'B1'), ('F', 'B2'), ('Fc', 'B0'),
                     ('Fc', 'B1'), ('Fc', 'B2')):
            ks = sorted(set(err[a]) & set(err[b]))
            pares = [(k[0], alvo[k]['serial'], err[a][k], err[b][k])
                     for k in ks]
            bl['comparacoes']['%s<%s' % (a, b)] = analisa(
                '%s: %s < %s' % (chave, a, b), pares, True, None, 'dex')
        res['baselines'][chave] = bl
        print(chave, 'fatores:', bl['fator_mediano'], 'classe:',
              bl['classe_ok'])

    json.dump(res, open(os.path.join(OUT, 'frequency.json'), 'w'),
              indent=1, ensure_ascii=False, default=float)
    campos = [k for k in linhas[0] if not k.startswith('_')]
    with open(os.path.join(OUT, 'frequency_pairs.csv'), 'w') as f:
        w = csv.DictWriter(f, campos, extrasaction='ignore')
        w.writeheader()
        for x in linhas:
            w.writerow({c: (round(x[c], 3) if isinstance(x[c], float)
                            else x[c]) for c in campos})
    for k, v in res['previsao'].items():
        c = v['contra_banda']
        print('%-12s |error| med %.2f Hz  pearson_log %+.2f  class %.2f'
              % (k, c['mediana_abs_hz'], c['pearson_log'],
                 c['concord_classe']))


if __name__ == '__main__':
    main()
