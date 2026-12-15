#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/09.event_statistics_global.py (paired
comparisons with the event as the unit (global calibration)).

The method is documented in that script.
"""
import contextlib
import csv
import io
import json
import os
import sys
from itertools import product
from math import comb

import numpy as np
import repo_paths as RP

OUT = RP.ANALYSIS_DATA
CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
NBOOT = 10000
SEED = 20261202
MET = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')


# wins and number of pairs reported in the article (gate)
PUB = {
    'corr V: visco > elast': (61, 77),
    'LOAO PPV: visco < elast (B–D)': (53, 70),
    'LOAO PPV: visco < elast, far': (46, 59),
    'LOAO PPV: USBM < visco (B–D)': (50, 70),
    'LOAO PPV: USBM < visco, near': (8, 11),
    'LOAO PPV: L25dx25 < USBM, near': (5, 11),
    'LOAO PPV: L25dx25 < USBM, far': (21, 59),
    'Hybrid: peak < scale': (59, 70),
    'Hybrid: peak < USBM': (38, 70),
    'Hybrid: peak < law d,m': (34, 70),
    'Hybrid: learner < scale': (54, 70),
    'Hybrid: learner < USBM': (40, 70),
}


# ---- sources
def erros_heldout():
    """Held-out errors (B-D) of the USBM law, of the elastic model at 1 m
    and in L25dx25, and of the viscoelastic model, all against the field
    PPV of the 1-m elastic comparison: name -> {pair: (error, d, m)}."""
    import residual_learner as H
    cfg = json.load(open(H.EVJSON))['events']

    def le(config):
        out = {}
        for r in csv.DictReader(open(MET)):
            k = (r['evkey'], r['station'])
            if r['config'] != config or r['comp'] != 'V' or k in out:
                continue
            out[k] = dict(
                ev=k[0], st=k[1], area=H.AREA_OF_EV[k[0]],
                d=float(r['dist_m']),
                m=float(cfg[k[0]].get('charge_kg', H.CHARGE_E2)),
                ppv=float(r['ppv_field']), scale=float(r['scale']),
                syn_raw=float(r['ppv_syn_scaled']) / float(r['scale']))
        return out

    base = le('1m')
    visco = {(r['evkey'], r['station']): r
             for r in csv.DictReader(open(CSV_E5)) if r['tier'] == 'visco'}

    def com(fonte, dist=None):
        return [dict(p, syn_raw=float(fonte[k]['syn_raw']),
                     scale=float(fonte[k]['scale']),
                     d=fonte[k][dist] if dist else p['d'])
                for k, p in base.items() if k in fonte]

    fis = H.fisica('escala')
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for nome, pares, prev in (
                ('usbm', list(base.values()), H.usbm),
                ('elast', list(base.values()), fis),
                ('visco', com(visco), fis),
                # the site law of the coarse grid uses its own distances
                ('elast_L25', com(le('L25dx25'), 'd'), fis)):
            out[nome] = {k: (t[0], base[k]['d'], base[k]['m'])
                         for k, t in H.flat_bd(H.loao(pares, prev)).items()}
    return out


def hibrido_fl():
    import residual_learner as H
    with contextlib.redirect_stdout(io.StringIO()):
        pares = H.le_pares()
        H.porta_sanidade(pares)
        fl = {}
        for nome, prev in (('usbm', H.usbm), ('lei_dm', H.lei_dm),
                           ('fisica_escala', H.fisica('escala')),
                           ('fisica_pico', H.fisica('pico')),
                           ('hibrido', H.aprendiz('escala',
                                                  H.CONJUNTOS['fis_d']))):
            fl[nome] = H.flat_bd(H.loao(pares, prev))
    return fl


# ---- statistics
def p_sinal(w, n):
    if n == 0:
        return 1.0
    k = max(w, n - w)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k, n + 1)) / 2.0 ** n)


def p_wilcoxon_exato(d):
    """Two-sided Wilcoxon signed-rank test, exact by enumeration."""
    d = np.asarray([x for x in d if x != 0], float)
    n = len(d)
    if n == 0:
        return 1.0, 0
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    # mean ranks for ties
    for v in np.unique(np.abs(d)):
        m = np.abs(d) == v
        r[m] = r[m].mean()
    w_obs = r[d > 0].sum()
    tot = r.sum()
    mu = tot / 2.0
    cont = 0
    for s in product((0, 1), repeat=n):
        w = sum(ri for ri, si in zip(r, s) if si)
        if abs(w - mu) >= abs(w_obs - mu) - 1e-9:
            cont += 1
    return cont / 2.0 ** n, n


def wmediana(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def analisa(nome, pares, melhor_menor, pub, unidade):
    """pares: list (ev, serial, a, b). 'A better' = a < b if
    melhor_menor (error), a > b otherwise (correlation)."""
    ev = np.array([p[0] for p in pares])
    se = np.array([p[1] for p in pares])
    a = np.array([p[2] for p in pares], float)
    b = np.array([p[3] for p in pares], float)
    d = (b - a) if melhor_menor else (a - b)     # > 0: A better
    nz = d != 0
    w = int((d[nz] > 0).sum())
    n = int(nz.sum())
    r = dict(n_pares=len(d), a_ganha=w, n_sem_empate=n,
             p_sinal_pares=p_sinal(w, n),
             mediana_dif=float(np.median(d)), unidade=unidade)
    if unidade == 'dex':
        r['fator_mediano_A_sobre_B'] = float(10 ** -np.median(d))
    if pub is not None:
        r['portao'] = dict(publicado=pub, ok=(w, n) == tuple(pub))
    # event level
    evs = sorted(set(ev))
    de = np.array([np.median(d[ev == e]) for e in evs])
    we = int((de > 0).sum())
    ne = int((de != 0).sum())
    pw, nw = p_wilcoxon_exato(de)
    r['evento'] = dict(n_eventos=len(evs), a_ganha=we, n_sem_empate=ne,
                       p_sinal=p_sinal(we, ne), p_wilcoxon=pw,
                       mediana_das_medianas=float(np.median(de)),
                       por_evento={e: round(float(x), 4)
                                   for e, x in zip(evs, de)})
    # bootstrap by event
    rng = np.random.default_rng(SEED)
    idx = {e: np.where(ev == e)[0] for e in evs}
    meds = np.empty(NBOOT)
    for i in range(NBOOT):
        sel = rng.choice(len(evs), len(evs), replace=True)
        meds[i] = np.median(d[np.concatenate([idx[evs[j]] for j in sel])])
    r['boot_evento'] = dict(ic95=[float(np.percentile(meds, 2.5)),
                                  float(np.percentile(meds, 97.5))],
                            frac_A_melhor=float((meds > 0).mean()))
    # two-way bootstrap (event x station)
    sts = sorted(set(se))
    ie = np.array([evs.index(x) for x in ev])
    is_ = np.array([sts.index(x) for x in se])
    meds2 = []
    for i in range(NBOOT):
        ce = np.bincount(rng.integers(0, len(evs), len(evs)),
                         minlength=len(evs))
        cs = np.bincount(rng.integers(0, len(sts), len(sts)),
                         minlength=len(sts))
        wt = ce[ie] * cs[is_]
        if wt.sum() == 0:
            continue
        meds2.append(wmediana(d[wt > 0], wt[wt > 0].astype(float)))
    meds2 = np.array(meds2)
    r['boot_evento_estacao'] = dict(
        n_estacoes=len(sts), n_validas=len(meds2),
        ic95=[float(np.percentile(meds2, 2.5)),
              float(np.percentile(meds2, 97.5))],
        frac_A_melhor=float((meds2 > 0).mean()))
    if unidade == 'dex':
        for k in ('boot_evento', 'boot_evento_estacao'):
            lo, hi = r[k]['ic95']
            r[k]['ic95_fator_A_sobre_B'] = [float(10 ** -hi),
                                            float(10 ** -lo)]
    print('%-34s %2d/%-2d p=%.2g | events %2d/%-2d sign p=%.2g '
          'wilcoxon p=%.2g | CI95 ev [%+.3f,%+.3f] evxst [%+.3f,%+.3f]%s'
          % (nome, w, n, r['p_sinal_pares'], we, ne, r['evento']['p_sinal'],
             pw, *r['boot_evento']['ic95'], *r['boot_evento_estacao']['ic95'],
             '' if pub is None else
             ('  GATE ok' if r['portao']['ok'] else
              '  !! GATE %s' % (pub,))))
    return r
