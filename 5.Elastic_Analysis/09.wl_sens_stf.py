#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wl_sens_stf — sensitivity of the empirical STF to the water level ε.
Replicates the 3.Source_STF/03.stf_deconvolution.py chain (f0fit run,
3 nearby stations, 2-40 Hz band, aligned stack + Tukey window) for
ε ∈ {1e-3, 1e-2, 1e-1} and reports the normalized maximum correlation
between the STFs of each ε and the reference one (1e-2). Pure
reprocessing: uses the already-simulated rec_model.rsf; nothing is
re-simulated or overwritten.
Self-contained (does not import 3.Source_STF/03.stf_deconvolution.py to avoid its write
side effects).
Usage: ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/09.wl_sens_stf.py"
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('variants')
from source_sensitivity import (  # noqa: E402
    EPSILONS, NEAR3, REF_W, carrega, stf_stack, xcorr_max)


def main():
    field, syn = carrega()
    res = {w: stf_stack(field, syn, w) for w in EPSILONS}
    print("STF sensitivity to the water level ε (reference %g)"
          % REF_W)
    saida = {}
    for w in EPSILONS:
        if w == REF_W:
            continue
        cs = [xcorr_max(res[w][0][rec], res[REF_W][0][rec])
              for rec in NEAR3]
        cstack = xcorr_max(res[w][1], res[REF_W][1])
        saida['%g' % w] = dict(
            por_estacao=dict(zip(NEAR3, [round(c, 3) for c in cs])),
            stack=round(cstack, 3))
        print('  ε=%-5g: corr per station %s | corr of the windowed STACK '
              '= %.3f' % (w, ['%.3f' % c for c in cs], cstack))
    out = os.path.join(RP.ELASTIC_DATA, 'wl_sens_stf.json')
    with open(out, 'w') as f:
        json.dump(dict(ref=REF_W, epsilons=list(EPSILONS),
                       corr_vs_ref=saida), f, indent=2)
    print('✓ %s' % out)


if __name__ == '__main__':
    main()
