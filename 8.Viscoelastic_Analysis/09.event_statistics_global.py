#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paired comparisons with the event as the unit (global calibration)

Records of one blast, and of one seismograph, are not independent. For
each paired comparison (A against B on the same station-event pairs) this
script reports side by side:
  1. wins of A in n pairs and the two-sided sign test (descriptive);
  2. median of the paired difference (dex of error, or correlation);
  3. EVENT level: median difference within each event; exact sign test
     and Wilcoxon over the events (the independent units);
  4. cluster bootstrap by event (10 000 resamples of events with
     replacement, with all their pairs): 95 % CI of the median paired
     difference and fraction of resamples with A better;
  5. two-way bootstrap, event x station (physical seismograph, by serial
     number), the "pigeonhole" bootstrap of Owen (2007): events and
     stations resampled independently; a pair enters with weight
     (draws of its event) x (draws of its station).

Errors per pair come from the modules that produce the published
predictions: dataset_metrics, resolution_factorial and residual_learner.
"""
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
from event_statistics import (  # noqa: E402
    CSV_E5, NBOOT, OUT, PUB, SEED, analisa, erros_heldout, hibrido_fl)


def main():
    os.makedirs(OUT, exist_ok=True)
    serial, corr = {}, {}
    for r in csv.DictReader(open(CSV_E5)):
        serial[(r['evkey'], r['station'])] = r['serial']
        corr[(r['evkey'], r['station'], r['tier'])] = float(r['corr'])
    fl = erros_heldout()
    H = hibrido_fl()

    def pares_de(fa, fb, filtro=None):
        out = []
        for k in sorted(set(fa) & set(fb)):
            if filtro is not None and not filtro(fa[k]):
                continue
            out.append((k[0], serial[k], fa[k][0], fb[k][0]))
        return out

    far = lambda t: t[1] / np.sqrt(t[2]) >= 10.0           # noqa: E731
    near = lambda t: t[1] / np.sqrt(t[2]) < 10.0           # noqa: E731
    kk = set(fl['usbm']) & set(fl['elast']) & set(fl['visco'])
    fl3 = {n: {k: v for k, v in fl[n].items() if k in kk}
           for n in ('usbm', 'elast', 'visco')}
    el25, eu = fl['elast_L25'], fl['usbm']
    ck = sorted({(e, s) for (e, s, t) in corr})
    comp = [
        ('corr V: visco > elast', [(k[0], serial[k], corr[k + ('visco',)],
                                    corr[k + ('elast',)]) for k in ck],
         False, 'corr'),
        ('LOAO PPV: visco < elast (B–D)', pares_de(fl3['visco'], fl3['elast']),
         True, 'dex'),
        ('LOAO PPV: visco < elast, far', pares_de(fl3['visco'], fl3['elast'],
                                                  far),
         True, 'dex'),
        ('LOAO PPV: USBM < visco (B–D)', pares_de(fl3['usbm'], fl3['visco']),
         True, 'dex'),
        ('LOAO PPV: USBM < visco, near', pares_de(fl3['usbm'], fl3['visco'],
                                                  near),
         True, 'dex'),
        ('LOAO PPV: L25dx25 < USBM, near', pares_de(el25, eu, near),
         True, 'dex'),
        ('LOAO PPV: L25dx25 < USBM, far', pares_de(el25, eu, far),
         True, 'dex'),
        ('Hybrid: peak < scale', pares_de(H['fisica_pico'],
                                            H['fisica_escala']),
         True, 'dex'),
        ('Hybrid: peak < USBM', pares_de(H['fisica_pico'], H['usbm']),
         True, 'dex'),
        ('Hybrid: peak < law d,m', pares_de(H['fisica_pico'], H['lei_dm']),
         True, 'dex'),
        ('Hybrid: learner < scale', pares_de(H['hibrido'],
                                                H['fisica_escala']),
         True, 'dex'),
        ('Hybrid: learner < USBM', pares_de(H['hibrido'], H['usbm']),
         True, 'dex'),
    ]
    res = dict(_doc=__doc__, n_boot=NBOOT, seed=SEED, comparacoes={})
    for nome, pares, menor, un in comp:
        res['comparacoes'][nome] = analisa(nome, pares, menor, PUB[nome],
                                          un)
    ok = all(v['portao']['ok'] for v in res['comparacoes'].values())
    res['portao_ok'] = ok
    json.dump(res, open(os.path.join(OUT, 'event_statistics_global.json'), 'w'),
              indent=1, ensure_ascii=False)
    print('overall GATE:', 'OK' if ok else 'FAILED')
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
