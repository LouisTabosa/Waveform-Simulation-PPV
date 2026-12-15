#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmarks of the PRODUCTION source (Mzz, ssou=y)

The other benchmarks use a vertical force; production injects Mzz
(vertical normal stress). Two series, both with a 2-cell bell:

  lamb_mzz  the half-space of lamb with Mzz at dx 5, 2 and 1 m;
            f-k reference with dk 0.05.
  sls_mzz   elastic whole space with Mzz at dx 10 and 5 m; reference:
            -dG_iz/dz of the Stokes Green function. Isolates the Mzz
            injection of the solver from the free surface.

The references are in RESULTS/refs_mzz/, apart from refs/, so that these
runs do not enter benchmark_errors.json.
GATE: the force runs of lamb on the same grids, analysed here, reproduce
benchmark_errors.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('bench')

import benchmark_lib as B            # noqa: E402
import benchmark_errors as A   # noqa: E402

DIAG = RP.BENCH_REFS_MZZ
LAMB = (('dx5_m250', 5), ('dx2_e150', 2), ('dx1_e150', 1))
SLS = (('sls_mzz_dx10', 10), ('sls_mzz_dx5', 5))


def resumo(r):
    tr = r['tracos']
    out = dict(run=r['run'], tag=r['tag'], G=round(r['G'], 1),
               n_tracos=r['n_tracos'], pm_med=r['pm_med'],
               pico_med=r['pico_med'], pico_max=r['pico_max'],
               corr_min=r['corr_min'],
               razao_pico_med=float(np.median([t['razao_pico']
                                               for t in tr])))
    for c in sorted(set(t['comp'] for t in tr)):
        rp = [t['razao_pico'] for t in tr if t['comp'] == c]
        cc = [t['corr0'] for t in tr if t['comp'] == c]
        dd = [t['dist_m'] for t in tr if t['comp'] == c]
        out['comp_' + c] = dict(razao_pico=[min(rp), max(rp)],
                                corr0=[min(cc), max(cc)],
                                dist_m=[min(dd), max(dd)])
        # slope of log(FD/ref) against log d: the bias that the peak excess
        # imposes on the decay exponent
        if len(rp) >= 3 and min(dd) < max(dd):
            out['comp_' + c]['incl_log_d'] = round(float(np.polyfit(
                np.log10(dd), np.log10(rp), 1)[0]), 4)
    return out


def com_ref(nome, tag, refs):
    orig = B.REFS
    B.REFS = refs
    try:
        return A.analisa(nome, tag)
    finally:
        B.REFS = orig


def main():
    bj = json.load(open(os.path.join(B.DADOS, 'benchmark_errors.json')))
    bk = {(r['run'], r['tag']): r for r in bj}
    out = dict(lamb_mzz=[], lamb_forca=[], sls_mzz=[])
    for rot, dx in LAMB:
        f = com_ref('lamb_' + rot, 'vm1', B.REFS)
        g = bk[('lamb_' + rot, 'vm1')]
        # GATE: force analysed here = benchmark_errors.json
        for k in ('pm_med', 'pico_med', 'corr_min'):
            assert abs(f[k] - g[k]) < 1e-12, (rot, k)
        out['lamb_forca'].append(dict(resumo(f), dx=dx))
        m = com_ref('lamb_mzz_' + rot, 'vm1', DIAG)
        out['lamb_mzz'].append(dict(resumo(m), dx=dx))
    for nome, dx in SLS:
        out['sls_mzz'].append(dict(resumo(com_ref(nome, 'vm0', DIAG)),
                                   dx=dx))
    json.dump(out, open(os.path.join(B.DADOS, 'moment_source.json'), 'w'),
              indent=1)
    for k in ('lamb_mzz', 'lamb_forca', 'sls_mzz'):
        for r in out[k]:
            print('%-10s %-18s G %5.1f  pm %.3f  peak %5.1f %% (max %5.1f)'
                  '  med ratio %.2f  corr_min %.2f'
                  % (k, r['run'], r['G'], r['pm_med'], 100 * r['pico_med'],
                     100 * r['pico_max'], r['razao_pico_med'],
                     r['corr_min']))
    print('✓ gate ok -> moment_source.json')


if __name__ == '__main__':
    main()
