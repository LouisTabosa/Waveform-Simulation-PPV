#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
21.parity_and_nulls.py — what the near-field parity claim
rests on, and what a correlation of this size is worth
============================================================================

Six checks that share the corpus metrics and the field segments. None
needs a new simulation.

A) Paired sign test in the near-field stratum (scaled distance below
   10, areas B-D): the viscoelastic chain against the empirical law.

B) Spread of the attenuation scalar alpha under leave-one-area-out
   refitting of the t*(d) slope, over the far pairs of B-D. It
   measures how much the global calibration depends on each area.

C) Robustness of the three-component PVS ranking when the synthetic
   radial component is rescaled by its measured bias, i.e. whether the
   ranking survives the known distortion of the component partition.

D) A NULL for the best-lag correlations: synthetics with the same
   amplitude spectrum and randomised phase, scored through the
   identical chain. Because the chain optimises a lag per trace, its
   correlations have a floor; this measures that floor, and compares
   it pair by pair with the real correlations.

E) In-band retention of the field peak (2-40 Hz against broadband) on
   the near pairs, the stratum of regulatory interest, since the
   comparison is band-limited.

F) Effective receiver depth (the push-down onto the discrete free
   surface) per factorial configuration.

Output: RESULTS/data/parity_and_nulls.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 8.Viscoelastic_Analysis/21.parity_and_nulls.py"
============================================================================
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('multires', 'visco')
from dataset_metrics import CHARGE_E2  # noqa: E402
from parity_and_nulls import (  # noqa: E402
    CSV5, EVJSON, a22_sinal_near, a23_nulo, a24_alfa_loao, a26_retencao,
    a27_profundidades, a28_pvs_rescale)


def main():
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2
    rows = list(csv.DictReader(open(CSV5)))

    out = dict(_comment='Supporting statistics for the near-field '
                        'parity claim, the attenuation-scalar leakage '
                        'and the alignment floor of the chain.')
    out['a22_sinal_near'], near, _ = a22_sinal_near(rows, charge)
    out['a24_alfa_loao'] = a24_alfa_loao(charge)
    out['a28_pvs_rescale'] = a28_pvs_rescale(charge)
    out['a26_retencao_near'] = a26_retencao(rows, near)
    out['a27_profundidades'] = a27_profundidades()
    out['a23_nulo'] = a23_nulo(rows, charge)

    pj = os.path.join(RP.ANALYSIS_DATA, 'parity_and_nulls.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
