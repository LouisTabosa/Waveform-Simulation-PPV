#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_loao_visco.py — Stage 4 (V1): LOAO restricted to the 4 anchors
============================================================================

Closes the flagship-protocol arc: scalar PPV held out per area, on
the SAME 26 anchor stations, for 3 symmetric predictors:
  usbm  = ln PPV = a + b·ln SD           (refit on the training set)
  elast = PPV_m,elast · refit site law   (ln s = a0+b·ln d+c·ln(m/153))
  visco = PPV_m,visco · refit site law
Error factor per pair = exp|ln(pred/obs)|; median per held-out area;
pooled B–D (A flagged: in-sample source, as in the corpus baseline).
Paper's prediction (spectrum-limited): USBM should lead.
Honesty note: α (tier attenuation) was calibrated on the far pairs
B–D — slight attenuation leakage between areas, stated in the text.

Inputs: RESULTS/stage4/data/field_ppv.json + events.json.
Output: RESULTS/stage4/data/loao_anchors.json
Usage: 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage4/analyze_loao_visco.py"
============================================================================
"""
import json
import os
from math import comb

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
E4 = os.path.join(VE, 'RESULTS', 'stage4')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
AREA = {'2': 'A', '1911_F06': 'B', '2023_F8': 'C', '2023_F5': 'D'}


def fit_pred(X, y, Xt):
    """OLS y ~ X; returns the prediction at Xt."""
    A = np.column_stack([np.ones(len(X))] + [np.asarray(c) for c in X.T]
                        ) if X.ndim > 1 else np.column_stack(
        [np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    At = np.column_stack([np.ones(len(Xt))] +
                         [np.asarray(c) for c in Xt.T]) \
        if Xt.ndim > 1 else np.column_stack([np.ones(len(Xt)), Xt])
    return At @ coef


def main():
    evj = json.load(open(EVJSON))['events']
    d = json.load(open(os.path.join(E4, 'data',
                                    'field_ppv.json')))
    pares = []
    for ev, evd in d['eventos'].items():
        m_kg = evj[ev].get('charge_kg', 153.0)
        for r in evd['estacoes']:
            pares.append(dict(
                ev=ev, area=AREA[ev], serial=r['estacao'],
                d=float(r['dist3d_m']), m=float(m_kg),
                f=float(r['ppv_v_campo']),
                pe=float(r['ppv_v_elast']),
                pv=float(r['ppv_v_visco'])))
    assert len(pares) == 26, len(pares)

    out = dict(_comment='LOAO nas 26 estações-âncora; fator = '
                        'exp|ln(pred/obs)|; site law ln s ~ '
                        'ln d + ln(m/153); USBM ln PPV ~ ln SD; '
                        'A flagged (fonte in-sample).',
               areas={}, pooled_bd={})
    fat_bd = {k: [] for k in ('usbm', 'elast', 'visco')}
    for hold in 'ABCD':
        tr = [p for p in pares if p['area'] != hold]
        te = [p for p in pares if p['area'] == hold]
        ld_t = np.log(np.array([p['d'] for p in tr]))
        lm_t = np.log(np.array([p['m'] for p in tr]) / 153.0)
        ld_e = np.log(np.array([p['d'] for p in te]))
        lm_e = np.log(np.array([p['m'] for p in te]) / 153.0)
        f_t = np.array([p['f'] for p in tr])
        f_e = np.array([p['f'] for p in te])
        res = dict(n_treino=len(tr), n_teste=len(te))
        # USBM: ln PPV ~ ln SD
        lsd_t = np.log(np.array([p['d'] / np.sqrt(p['m'])
                                 for p in tr]))
        lsd_e = np.log(np.array([p['d'] / np.sqrt(p['m'])
                                 for p in te]))
        pred = fit_pred(lsd_t, np.log(f_t), lsd_e)
        fat = np.exp(np.abs(pred - np.log(f_e)))
        res['usbm'] = round(float(np.median(fat)), 2)
        if hold != 'A':
            fat_bd['usbm'] += fat.tolist()
        # physical chains: site law over s = f/model
        for tag, key in (('elast', 'pe'), ('visco', 'pv')):
            s_t = np.log(f_t / np.array([p[key] for p in tr]))
            X_t = np.column_stack([ld_t, lm_t])
            X_e = np.column_stack([ld_e, lm_e])
            pred = np.log(np.array([p[key] for p in te])) + \
                fit_pred(X_t, s_t, X_e)
            fat = np.exp(np.abs(pred - np.log(f_e)))
            res[tag] = round(float(np.median(fat)), 2)
            if hold != 'A':
                fat_bd[tag] += fat.tolist()
        out['areas'][hold] = res
        print('hold %s (n=%d): usbm %.2f | elast %.2f | visco %.2f'
              % (hold, len(te), res['usbm'], res['elast'],
                 res['visco']))
    for k, v in fat_bd.items():
        out['pooled_bd'][k] = round(float(np.median(v)), 2)
    out['pooled_bd']['n'] = len(fat_bd['usbm'])
    # V6: paired sign tests (USBM vs each chain) on the B-D pairs
    fu = np.array(fat_bd['usbm'])
    out['sign_bd'] = {}
    for tag in ('elast', 'visco'):
        fx = np.array(fat_bd[tag])
        difere = fx != fu
        n2 = int(difere.sum())
        w_usbm = int((fu[difere] < fx[difere]).sum())
        p = min(1.0, 2.0 * sum(comb(n2, k) for k in
                               range(max(w_usbm, n2 - w_usbm),
                                     n2 + 1)) / 2 ** n2)
        out['sign_bd'][tag] = dict(usbm_ganha=w_usbm, n=n2,
                                   p=round(p, 2))
        print('sign B-D usbm vs %s: usbm wins %d/%d (p=%.2f)'
              % (tag, w_usbm, n2, p))
    print('POOLED B-D (n=%d): usbm %.2f | elast %.2f | visco %.2f'
          % (out['pooled_bd']['n'], out['pooled_bd']['usbm'],
             out['pooled_bd']['elast'], out['pooled_bd']['visco']))
    pj = os.path.join(E4, 'data', 'loao_anchors.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
