#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
does the modelled ranking beat the ordering of stations by distance?

Within a single-charge event the empirical law orders the stations by
distance. The ranking of the physical model (Spearman between raw
synthetic peak and field peak) is a contribution of its own only if it
beats that ordering.

Per event (>= 3 stations), on the pairs of heldout_per_fold_pairs.csv:
  dist      Spearman(field PPV, -d)
  fisica    Spearman(field PPV, raw synthetic peak)
            - global: base runs (fold "pub");
            - fold:   run of the fold that holds the event out
                      (B->sem_B, C->sem_C, D->sem_D, A->BD).
Paired comparison per event: sign (without ties) and exact Wilcoxon. Also
the part of the field peak that distance does not explain: residuals per
event of log PPV ~ log d (field and synthetic), Spearman of the pooled
residuals, 95 % CI by bootstrap over events (10 000).

GATES (abort):
  - the physical ranking per event reproduces heldout_per_fold.json;
  - the median ordering by distance reproduces the +0.83 of the article.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))

import heldout_per_fold as L  # noqa: E402
import event_statistics as R          # noqa: E402

E5 = L.E5
PARES = os.path.join(L.D7, 'heldout_per_fold_pairs.csv')
LOAO = os.path.join(L.D7, 'heldout_per_fold.json')
OUT = os.path.join(L.D7, 'rank_vs_distance.json')
NBOOT = 10000


def le_pares():
    rows = list(csv.DictReader(open(PARES)))
    for r in rows:
        for k in ('d', 'ppv', 'syn_raw'):
            r[k] = float(r[k])
    return rows


def por_evento(rows, fold_de):
    """{ev: list of (d, ppv, syn)} with the fold requested per area."""
    ev = {}
    for r in rows:
        if r['fold'] != fold_de(r['area']):
            continue
        ev.setdefault(r['ev'], []).append((r['st'], r['d'], r['ppv'],
                                           r['syn_raw']))
    return {k: sorted(v) for k, v in ev.items() if len(v) >= 3}


def residuos(v):
    a = np.array([x[1:] for x in v], float)
    ld, lp, ls = np.log10(a[:, 0]), np.log10(a[:, 1]), np.log10(a[:, 2])
    X = np.c_[np.ones_like(ld), ld]
    rp = lp - X @ np.linalg.lstsq(X, lp, rcond=None)[0]
    rs = ls - X @ np.linalg.lstsq(X, ls, rcond=None)[0]
    return rp, rs


def parcial(evs, rng):
    res = {e: residuos(v) for e, v in evs.items()}
    def rho(keys):
        rp = np.concatenate([res[k][0] for k in keys])
        rs = np.concatenate([res[k][1] for k in keys])
        return E5.spearman(rp, rs)
    keys = sorted(res)
    r0 = rho(keys)
    bs = [rho([keys[i] for i in rng.integers(0, len(keys), len(keys))])
          for _ in range(NBOOT)]
    return dict(rho=round(r0, 3),
                ic95=[round(float(np.percentile(bs, 2.5)), 3),
                      round(float(np.percentile(bs, 97.5)), 3)],
                n_pares=int(sum(len(res[k][0]) for k in keys)),
                n_eventos=len(keys))


def compara(evs):
    dist, fis = {}, {}
    for e, v in evs.items():
        a = np.array([x[1:] for x in v], float)
        dist[e] = round(E5.spearman(a[:, 1], -a[:, 0]), 3)
        fis[e] = round(E5.spearman(a[:, 1], a[:, 2]), 3)
    ks = sorted(evs)
    dd = np.array([fis[k] - dist[k] for k in ks])
    nz = dd[np.abs(dd) > 1e-9]
    w = int((nz > 0).sum())
    return dict(
        por_evento={k: dict(dist=dist[k], fisica=fis[k]) for k in ks},
        mediana_dist=round(float(np.median([dist[k] for k in ks])), 3),
        mediana_fisica=round(float(np.median([fis[k] for k in ks])), 3),
        mediana_dif=round(float(np.median(dd)), 3),
        fisica_melhor=w, n_sem_empate=int(len(nz)),
        empates=int(len(dd) - len(nz)),
        p_sinal=R.p_sinal(w, len(nz)),
        p_wilcoxon=R.p_wilcoxon_exato(nz)[0] if len(nz) else None)


def main():
    rows = le_pares()
    loao = json.load(open(LOAO))['heldout']['ranking']['por_evento']
    rng = np.random.default_rng(20261213)
    out = {}
    for nome, fold_de, chave in (
            ('global', lambda a: 'pub', 'publicado'),
            ('fold', lambda a: L.FOLD[a], 'heldout')):
        evs = por_evento(rows, fold_de)
        c = compara(evs)
        # GATE 1: physical ranking identical to that of heldout_per_fold
        for e, v in c['por_evento'].items():
            if e in loao:
                assert abs(v['fisica'] - loao[e][chave]) < 1e-3, \
                    (nome, e, v['fisica'], loao[e][chave])
        c['parcial_dado_d'] = parcial(evs, rng)
        out[nome] = c
    # GATE 2: the ordering by distance is that of the article (+0.83)
    assert '%+.2f' % out['global']['mediana_dist'] == '+0.83', \
        out['global']['mediana_dist']
    out['_comment'] = ('Spearman(PPV, -d) against '
                       'Spearman(PPV, synthetic) per event; global = '
                       'base runs, fold = run of the held-out '
                       'fold. Gates: physical ranking = '
                       'heldout_per_fold.json; median by distance = +0.83.')
    json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
    for k in ('global', 'fold'):
        c = out[k]
        print('%-6s dist %.3f  physics %.3f  dif %+.3f  physics better %d/%d '
              '(ties %d)  sign p=%.2f  Wilcoxon p=%.3f  partial %.3f %s'
              % (k, c['mediana_dist'], c['mediana_fisica'], c['mediana_dif'],
                 c['fisica_melhor'], c['n_sem_empate'], c['empates'],
                 c['p_sinal'], c['p_wilcoxon'], c['parcial_dado_d']['rho'],
                 c['parcial_dado_d']['ic95']))
    print('✓ gates ok ->', OUT)


if __name__ == '__main__':
    main()
