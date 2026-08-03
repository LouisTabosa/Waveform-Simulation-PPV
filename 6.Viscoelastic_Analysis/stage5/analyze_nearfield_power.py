#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_nearfield_power.py — Stage 5: how much power does the
near-field stratum actually have?
============================================================================

Below a scaled distance of 10 m kg^-1/2 the paper reports that no
physical chain is separated from the empirical law. That stratum holds
only 11 pairs, so "not separated" could mean either genuine parity or
a test too weak to see a difference. This script measures which.

A) Paired bootstrap of the median ratio between the held-out error
   factors of a physical chain and of the empirical law, over the
   near pairs of areas B-D. The confidence interval says how large a
   median difference the stratum could still hide. The leave-one-area-
   out arithmetic is replicated here (observation = field PPV in the
   1-m window; error = |log10(predicted/observed)|) and checked
   against the error factors published in the baseline table.

B) The attenuation the field's own t*(d) law accumulates over the
   corpus's longest path (kappa + d * dt*/dd of the GLOBAL law in
   qef_filter.json). This puts the coarse grids' apparent t* on a
   physical scale.

Output: RESULTS/stage5/data/nearfield_power.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_nearfield_power.py"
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
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
QEF = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
OUT = os.path.join(E5, 'data', 'nearfield_power.json')
AR4 = lambda ev: ('A' if ev == '2' else
                  'B' if ev.startswith('1911') else
                  'C' if ev in ('2023_F1', '2023_F2', '2023_F3',
                                '2023_F4', '2023_F8') else 'D')


def fit(X, y):
    return np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]


def pares_cfg(met, ev_cfg, cfg):
    seen, out = set(), []
    for r in met:
        if r['config'] != cfg or r['comp'] != 'V':
            continue
        key = (r['evkey'], r['station'])
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(
            ev=r['evkey'], area=AR4(r['evkey']), st=r['station'],
            d=float(r['dist_m']),
            m=float(ev_cfg.get(r['evkey'], {}).get('charge_kg',
                                                   153.0)),
            ppv=float(r['ppv_field']),
            syn_raw=float(r['ppv_syn_scaled']) / float(r['scale']),
            scale=float(r['scale'])))
    return out


def usbm(train, teste):
    b = fit([[1.0, math.log(p['d'] / math.sqrt(p['m']))]
             for p in train],
            [math.log(p['ppv']) for p in train])
    return [math.exp(b[0] + b[1]
                     * math.log(p['d'] / math.sqrt(p['m'])))
            for p in teste]


def fisica(cfg_pares):
    k = {(p['ev'], p['st']): p for p in cfg_pares}

    def prever(train, teste):
        tr = [k[(p['ev'], p['st'])] for p in train
              if (p['ev'], p['st']) in k]
        b = fit([[1.0, math.log(p['d']), math.log(p['m'])]
                 for p in tr],
                [math.log(p['scale']) for p in tr])
        return [math.exp(b[0] + b[1] * math.log(k[(p['ev'],
                                                   p['st'])]['d'])
                         + b[2] * math.log(k[(p['ev'],
                                              p['st'])]['m']))
                * k[(p['ev'], p['st'])]['syn_raw']
                if (p['ev'], p['st']) in k else None
                for p in teste]
    return prever


def erros_loao(p1, fn):
    """held-out |log10| error per pair (areas B-D), with SD stratum."""
    out = []
    for area in 'ABCD':
        train = [p for p in p1 if p['area'] != area]
        teste = [p for p in p1 if p['area'] == area]
        for pr, p in zip(fn(train, teste), teste):
            if pr is None or area == 'A':
                continue
            out.append(dict(ev=p['ev'], st=p['st'],
                            sd=p['d'] / math.sqrt(p['m']),
                            e=abs(math.log10(pr / p['ppv']))))
    return out


def main():
    met = list(csv.DictReader(open(METRICS)))
    ev_cfg = json.load(open(EVJSON))['events']
    rows5 = list(csv.DictReader(open(CSV5)))
    p1 = pares_cfg(met, ev_cfg, '1m')
    p25 = pares_cfg(met, ev_cfg, 'L25dx25')
    k1 = {(p['ev'], p['st']): p for p in p1}
    pvis = [dict(k1[(r['evkey'], r['station'])],
                 syn_raw=float(r['syn_raw']),
                 scale=float(r['scale']))
            for r in rows5 if r['tier'] == 'visco'
            and (r['evkey'], r['station']) in k1]

    cadeias = dict(usbm=usbm, elast1m=fisica(p1),
                   wtf=fisica(p25), visco=fisica(pvis))
    err = {nome: erros_loao(p1, fn) for nome, fn in cadeias.items()}

    # sanity: the near-field error factors published in the paper
    pub = dict(usbm=1.8, elast1m=2.6, wtf=2.2, visco=2.5)
    for nome, esp in pub.items():
        near = [r['e'] for r in err[nome] if r['sd'] < 10]
        got = 10 ** np.median(near)
        assert abs(got - esp) < 0.05, (nome, got, esp)
        assert len(near) == 11, (nome, len(near))

    # A) paired bootstrap of the median ratio in the near stratum
    rng = np.random.default_rng(20260811)
    NBOOT = 20000
    b1 = {}
    ku = {(r['ev'], r['st']): r['e']
          for r in err['usbm'] if r['sd'] < 10}
    for nome in ('wtf', 'visco'):
        dl = [r['e'] - ku[(r['ev'], r['st'])]
              for r in err[nome]
              if r['sd'] < 10 and (r['ev'], r['st']) in ku]
        assert len(dl) == 11, len(dl)
        dl = np.array(dl)
        meds = np.median(
            dl[rng.integers(0, len(dl), (NBOOT, len(dl)))], axis=1)
        lo, hi = 10 ** np.percentile(meds, [2.5, 97.5])
        b1[nome] = dict(
            n=len(dl), ratio_med=round(float(10 ** np.median(dl)), 2),
            ci95=[round(float(lo), 2), round(float(hi), 2)],
            bound=round(float(max(hi, 1.0 / lo)), 1))
        print('A) near ratio %s/usbm: med x%.2f, CI95 x%.2f-x%.2f, '
              'bound x%.1f (n=%d)'
              % (nome, b1[nome]['ratio_med'], lo, hi,
                 b1[nome]['bound'], len(dl)))

    # B) t* accumulated by the field law over the corpus range
    g = json.load(open(QEF))['leis']['GLOBAL']
    dmax = max(p['d'] for p in p1)
    t715 = g['kappa_s'] + g['dtstar_dd'] * dmax
    b2 = dict(d_max_m=round(dmax, 1),
              tstar_ms_dmax=round(1e3 * t715, 1),
              kappa_ms=round(1e3 * g['kappa_s'], 1),
              slope_s_per_m=g['dtstar_dd'])
    print('B) field law: t*(%.0f m) = %.1f ms' % (dmax,
                                                     1e3 * t715))

    json.dump(dict(b1_near_power=b1, b2_tstar_lei=b2),
              open(OUT, 'w'), indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
