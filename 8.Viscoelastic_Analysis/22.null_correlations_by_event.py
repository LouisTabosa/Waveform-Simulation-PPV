#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase-randomised null of the correlations, with the EVENT as the unit

Synthetics with the same amplitude spectrum and random phases go through
the same alignment; the correlations that they reach by chance calibrate
the observed ones. Same seed, order and realisations as the null of
21.parity_and_nulls.py. Statistic of the event: median over its stations
of (observed correlation - median of the null of the pair); exact sign
test and Wilcoxon of event_statistics.

GATE: the counts per pair and the medians reproduce parity_and_nulls.json.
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

import parity_and_nulls as R                              # noqa: E402
from event_statistics import p_sinal, p_wilcoxon_exato        # noqa: E402


def main():
    rows = list(csv.DictReader(open(R.CSV5)))
    ev_cfg = json.load(open(R.EVJSON))
    rng = np.random.default_rng(7)
    real = {(r['evkey'], r['station'], r['tier']): float(r['corr'])
            for r in rows if r.get('corr')}
    nulos = {'elast': [], 'visco': []}
    dif = {'elast': {}, 'visco': {}}
    for ev in R.EVENTOS:
        field = R.load_field_for(ev, ev_cfg)
        if not field:
            continue
        p_el, p_vi, geo = R.fontes_do_evento(ev)
        for tier, p in (('elast', p_el), ('visco', p_vi)):
            rec, dt = R.read_rsf(p)
            for r in geo['receivers']:
                serial = next(
                    (s for s, fd in field.items()
                     if abs(fd['xm'] - r['x_m']) < 1.0
                     and abs(fd['ym'] - r['y_m']) < 1.0), None)
                if serial is None:
                    continue
                nn = []
                for _ in range(R.NREAL):
                    rr = np.stack([R._fase_rand(rec[:, c, r['idx']], rng)
                                   for c in range(3)], axis=1)[:, :, None]
                    m = R.metricas_par(rr, dt, geo, field[serial],
                                       dict(r, idx=0))
                    if m is not None:
                        nn.append(m['corr'])
                if not nn:
                    continue
                nulos[tier] += nn
                rv = real.get((ev, 'R%02d' % r['idx'], tier))
                if rv is not None:
                    dif[tier].setdefault(ev, []).append(
                        rv - float(np.median(nn)))
    ref = json.load(open(os.path.join(RP.ANALYSIS_DATA, 'parity_and_nulls.json')))['a23_nulo']
    out = dict(_doc='phase-randomised null, unit = event')
    for t in ('elast', 'visco'):
        al = [x for v in dif[t].values() for x in v]
        par = '%d/%d' % (sum(x > 0 for x in al), len(al))
        med = round(float(np.median(nulos[t])), 3)
        print(t, par, med, '| ref', ref[t]['real_acima_do_nulo'],
              ref[t]['mediana'])
        assert par == ref[t]['real_acima_do_nulo'], t
        assert abs(med - ref[t]['mediana']) < 1e-9, t
        e = {k: round(float(np.median(v)), 4) for k, v in dif[t].items()}
        w, n = sum(x > 0 for x in e.values()), sum(x != 0 for x in e.values())
        out[t] = dict(pares=par, n_eventos=len(e), a_ganha=w, n_sem_empate=n,
                      p_sinal=float(p_sinal(w, n)),
                      p_wilcoxon=float(p_wilcoxon_exato(list(e.values()))[0]),
                      mediana_dif=round(float(np.median(list(e.values()))), 4),
                      por_evento=e)
    out['portao'] = 'OK'
    json.dump(out, open(os.path.join(RP.ANALYSIS_DATA, 'null_correlations_by_event.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
