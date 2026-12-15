#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robustness of the near/far split of the held-out errors

For the predictors of the per-fold evaluation (variant "estrito_com_A" of
07.heldout_per_fold.py):
  - split at SD = 10 (as in the article; GATE against
    heldout_per_fold.json);
  - fixed split at d = 100 m (pairs that change stratum; factors);
  - sweep of the split over SD 8..12 (range of the near and far factors);
  - per event: in how many events the empirical law errs less than the
    viscoelastic model in each stratum (sign, without ties).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')

import heldout_per_fold as L  # noqa: E402
import event_statistics as R          # noqa: E402
import event_statistics_per_fold as S8         # noqa: E402

OUT = os.path.join(L.D7, 'near_far_strata.json')
CADEIAS = ('usbm', 'lei_dm', 'elast_escala', 'visco_escala', 'visco_pico',
           'hibrido')
SWEEP = (8.0, 9.0, 10.0, 11.0, 12.0)


def fator(v):
    return float(10 ** np.median(v)) if len(v) else float('nan')


def estratos(flat, perto):
    near = [e for k, (e, d, m, sg) in flat.items() if perto(d, m)]
    far = [e for k, (e, d, m, sg) in flat.items() if not perto(d, m)]
    return dict(near=round(fator(near), 3), far=round(fator(far), 3),
                n_near=len(near), n_far=len(far))


def por_evento(fa, fb, perto):
    """events in which predictor A errs less than B, within the stratum."""
    out = {}
    for nome, sel in (('near', True), ('far', False)):
        ev = {}
        for k in set(fa) & set(fb):
            e, d, m, _ = fa[k]
            if perto(d, m) != sel:
                continue
            ev.setdefault(k[0], []).append(fa[k][0] - fb[k][0])
        dev = np.array([np.median(v) for v in ev.values()])
        nz = dev[dev != 0]
        w = int((nz < 0).sum())
        out[nome] = dict(a_melhor=w, n=int(len(nz)),
                         p_sinal=R.p_sinal(w, len(nz)))
    return out


def main():
    fl = S8.flats_variantes()[0]
    ls = json.load(open(os.path.join(L.D7, 'heldout_per_fold.json')))
    var = ls['variantes']
    sd = lambda c: (lambda d, m: d / np.sqrt(m) < c)
    out = dict(_comment=('Robustness of the near/far split (variant '
                         'estrito_com_A; elastic = published, which does not '
                         'depend on alpha)'), cadeias={})
    for c in CADEIAS:
        vk = 'publicado' if c == 'elast_escala' else 'estrito_com_A'
        flat = fl[vk][c]
        s10 = estratos(flat, sd(10.0))
        # GATE: the split at SD 10 reproduces heldout_per_fold.json
        ref = var[vk]['cadeias'][c]
        for z in ('near', 'far'):
            assert abs(s10[z] - ref[z]['factor']) < 6e-3, \
                (c, z, s10[z], ref[z]['factor'])
        d100 = estratos(flat, lambda d, m: d < 100.0)
        mud = sum(1 for (e, d, m, sg) in flat.values()
                  if (d / np.sqrt(m) < 10.0) != (d < 100.0))
        sw = {('%g' % c_): estratos(flat, sd(c_)) for c_ in SWEEP}
        out['cadeias'][c] = dict(
            variante=vk, sd10=s10, d100=d100, pares_mudam_d100=mud,
            sweep=sw,
            near_faixa=[round(min(v['near'] for v in sw.values()), 2),
                        round(max(v['near'] for v in sw.values()), 2)],
            far_faixa=[round(min(v['far'] for v in sw.values()), 2),
                       round(max(v['far'] for v in sw.values()), 2)])
    fu, fv = fl['estrito_com_A']['usbm'], fl['estrito_com_A']['visco_escala']
    out['usbm_vs_visco'] = dict(sd10=por_evento(fu, fv, sd(10.0)),
                                d100=por_evento(fu, fv,
                                                lambda d, m: d < 100.0))
    json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
    for c, v in out['cadeias'].items():
        print('%-13s SD10 %.2f/%.2f (%d/%d)  d100 %.2f/%.2f (%d change)  '
              'near %s far %s' % (c, v['sd10']['near'], v['sd10']['far'],
                                  v['sd10']['n_near'], v['sd10']['n_far'],
                                  v['d100']['near'], v['d100']['far'],
                                  v['pares_mudam_d100'], v['near_faixa'],
                                  v['far_faixa']))
    print('USBM better than visco, per event:', out['usbm_vs_visco'])
    print('✓ gate ok ->', OUT)


if __name__ == '__main__':
    main()
