#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
does the peak excess of the moment source change the decay exponents?

Under a traction-free surface the benchmark of the production source
(6.Solver_Verification/08.moment_source.py, dx = 1 m) shows a vertical
peak excess that varies with distance. This script subtracts its slope
(log FD/reference against log d) from the synthetic decay exponents of the
two traction-free arms (elast_vm1, visco_vm1) and recomputes the misfit
per event and the effect of attenuation.

GATE: without the correction, it reproduces physics_factorial.json.
"""
import csv
import json
import os

import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

E7 = RP.ANALYSIS_DATA
BR = ('elast_vm0', 'elast_vm1', 'visco_vm0', 'visco_vm1')


def incl(d, y):
    return float(np.polyfit(np.log10(d), np.log10(y), 1)[0])


def roda(L, evs, desc):
    err = {b: [] for b in BR}
    dec = {b: [] for b in BR}
    for e in evs:
        for b in BR:
            x = [r for r in L if r['ev'] == e and r['braco'] == b]
            d = [float(r['d']) for r in x]
            s = incl(d, [float(r['syn_raw']) for r in x])
            if b.endswith('vm1'):
                s -= desc
            f = incl(d, [float(r['ppv']) for r in x])
            err[b].append(abs(s - f))
            dec[b].append(s)
    e = {b: np.array(v) for b, v in err.items()}
    at = (e['visco_vm0'] + e['visco_vm1']) / 2 \
        - (e['elast_vm0'] + e['elast_vm1']) / 2
    return dict(misfit={b: round(float(np.median(v)), 3)
                        for b, v in err.items()},
                expoente={b: round(float(np.median(v)), 3)
                          for b, v in dec.items()},
                atenuacao=dict(mediana=round(float(np.median(at)), 3),
                               favoraveis=int((at < 0).sum()), n=len(at)))


def main():
    L = list(csv.DictReader(open(os.path.join(E7, 'physics_factorial_pairs.csv'))))
    evs = sorted({r['ev'] for r in L})
    evs = [e for e in evs
           if sum(r['ev'] == e and r['braco'] == 'visco_vm1' for r in L) >= 3]
    mz = json.load(open(os.path.join(RP.VERIF_DATA, 'moment_source.json')))
    m = next(r for r in mz['lamb_mzz'] if r['dx'] == 1)
    v = m['comp_vertical']['incl_log_d']
    out = dict(incl_vertical=v, incl_radial=m['comp_radial']['incl_log_d'],
               dist_m=m['comp_vertical']['dist_m'],
               publicado=roda(L, evs, 0.0), descontado=roda(L, evs, v))
    ref = json.load(open(os.path.join(E7, 'physics_factorial.json')))
    q = ref['efeitos']['decai_err']
    for b in BR:
        assert abs(out['publicado']['misfit'][b] - q['celulas'][b]) < 1.1e-3, b
    assert abs(out['publicado']['atenuacao']['mediana']
               - q['atenuacao']['mediana']) < 1.1e-3
    out['portao'] = 'OK'
    json.dump(out, open(os.path.join(E7, 'moment_source_decay.json'), 'w'),
              indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
