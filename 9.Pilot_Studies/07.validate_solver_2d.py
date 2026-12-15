#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
07.validate_solver_2d.py — sfewefd2d_visco_vac validation gates
============================================================================


Gates (each prints ok/FAIL; consolidated result in JSON):

  V1 VACUUM+RAYLEIGH homogeneous with an air layer (vacuum, free=n) vs
                     the rock-only stock sfewefd2d with free=y:
                     equivalent free surfaces => corr>=0.98 and PPV
                     ±10% at the surface receivers (validates the
                     vacuum's behavior, includes the Rayleigh wave).
  V2 EXACT SLS       full homogeneous space, visco/elastic twins of the
                     solver vs the exact SLS operator (h_exact):
                     corr>=0.99, PPV ±10% (analogous to the 2-D pilot's T4).
  V3 INERTIA         taup=taus=tauo in sfewefd2d_visco_vac vs the
                     Madagascar sfewefd2d, same model/source: max|diff| <=
                     1e-5·max|ref|.
  V4 2.5D END-TO-END elastic F8 section (dat_elast.rsf from
                     run_section25d) + corrige_25d vs the paper's 3D
                     rec_model.rsf at the 6 stations (same STF): measures
                     the TOTAL error of the 2.5D approximation
                     (projection + out-of-plane geology + line→point).
                     Indicative: median corr V >=0.9, per-station scale
                     residual within ×/÷1.3 after ONE global scale
                     (source constant).

Usage (container): 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/07.validate_solver_2d.py [--gates v1,v2,v3,v4]"
(v4 requires dat_elast.rsf already produced by 08.run_section25d.py)
============================================================================
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')
from solver2d_tools import (  # noqa: E402
    OUT_DADOS, gate_v1, gate_v2, gate_v3, gate_v4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gates', default='v1,v2,v3,v4')
    args = ap.parse_args()
    gates = args.gates.lower().split(',')
    out = {}
    if 'v1' in gates:
        out['V1_vacuo'] = gate_v1()
    if 'v2' in gates:
        out['V2_sls'] = gate_v2()
    if 'v3' in gates:
        out['V3_inercia'] = gate_v3()
    if 'v4' in gates:
        out['V4_25d'] = gate_v4()
    oks = [v['ok'] for v in out.values() if v['ok'] is not None]
    out['veredicto'] = 'PASSA' if all(oks) else 'FALHA'
    pj = os.path.join(OUT_DADOS, 'validate_solver_2d.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('verdict: %s\n✓ %s' % (out['veredicto'], pj))


if __name__ == '__main__':
    main()
