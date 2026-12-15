#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
held-out evaluation with the physics calibrated per fold

With the global calibration the viscoelastic synthetic of EVERY pair comes
from a single run per event, with one alpha (distance slope of t* over all
77 pairs, area A included) and one F0 (median centroid of B-D).
Here each area K is evaluated with the synthetic computed with the alpha
and F0 of the fold that excludes it (03.calibrate_alpha_per_fold.py), in
training AND in test:

  fold of area   B -> sem_B   C -> sem_C   D -> sem_D   A -> BD
  run            RESULTS/runs/<event>__fold_<fold>/dat_visco_vm1.rsf

("sem" = without.) For the held-out area K, the training pairs also use
the sem_K run of their own event: nothing of area K enters the prediction.

The metrics per pair are those of 01.dataset_metrics.py and the
predictors those of 02.residual_learner.py:
  usbm           empirical law refitted in each fold
  lei_dm         empirical law in (d, m), without physics
  elast_escala   elastic 1 m x site law on the waveform scale
  visco_escala   viscoelastic x site law on the waveform scale
  visco_pico     viscoelastic x site law on the peak
  hibrido        visco_escala + residual learner (physics + log d)

Training variants:
  publicado       global-calibration synthetic, A in training (GATE)
  publicado_sem_A global-calibration synthetic, training on B-D only
  estrito         per-fold synthetic, training on B-D only
  estrito_com_A   the same plus the pairs of A with the sem_K run of the
                  fold  <- MAIN RESULT of the article
Area A (held out) is evaluated with the BD run; its training is B-D with
the global-calibration synthetic. The pooled B-D result, the one in the
article, does not depend on A.

If some fold runs are missing, each fold uses the events that have them
and, with --mascara (default), the published variants are evaluated on the
SAME events.

GATES (abort on failure):
  G1  the metrics recomputed from the base run match dataset_metrics.csv;
  G2  the variant "publicado" reproduces dataset_metrics.json (per area
      and pooled: usbm, elastic, viscoelastic) and residual_learner.json,
      and the median vertical correlation 0.359.
"""
import argparse
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')
from loao_chain import AREA_SHORT, flat_bd  # noqa: E402
import dataset_metrics as E5  # noqa: E402
from heldout_per_fold import (  # noqa: E402
    CADEIAS, D7, FOLD, FOLDS, JS_ALFA, VARIANTES, coleta, heldout, le_csv,
    loao_var, portao_g1, portao_g2, resume, sinal_eventos)


# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sem-mascara', action='store_true',
                    help='global-calibration variants with all events, '
                         'even when the fold is incomplete')
    a = ap.parse_args()
    mascara = not a.sem_mascara
    ev_cfg = json.load(open(E5.EVJSON))
    carga = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    carga['2'] = E5.CHARGE_E2

    pf, cob = coleta(carga)
    pub_csv = le_csv('visco', carga)
    el_csv = le_csv('elast', carga)
    out = dict(
        _comment='Held-out evaluation per fold: each area evaluated with '
                 'the alpha/F0 that exclude it, in training and test. See docstring.',
        folds={k: dict(area=AREA_SHORT[a],
                       alfa_sobre_publicado=round(json.load(open(JS_ALFA))
                                                  ['folds'][k]
                                                  ['alfa_sobre_publicado'],
                                                  3),
                       f0_hz=json.load(open(JS_ALFA))['folds'][k]['f0_hz'])
               for a, k in FOLD.items()},
        cobertura={f: sorted(v) for f, v in cob.items()},
        mascara=mascara)
    bd_evs = set(cob['pub']) - {'2'}
    faltam = {f: sorted(({'2'} if f == 'BD' else bd_evs) - set(cob[f]))
              for f in FOLDS if f != 'pub'}
    out['faltam'] = faltam
    out['completo'] = not any(faltam.values())
    print('missing:', faltam)

    out['G1'] = portao_g1(pf, pub_csv)
    # elastic: the synthetic does not depend on alpha; same lists in every fold
    pf_el = {f: [dict(p, fold=f) for p in el_csv] for f in FOLDS}

    def roda(var, masc):
        res, fl, tr = {}, {}, None
        for c, fab in CADEIAS.items():
            base = pf_el if c == 'elast_escala' else pf
            errs, tr = loao_var(base, var, fab(), masc, cob)
            res[c], fl[c] = resume(errs), flat_bd(errs)
        return res, fl, tr

    res_pub, _, _ = roda('publicado', False)
    out['G2'] = portao_g2(res_pub, pf['pub'])

    out['variantes'], flats = {}, {}
    for var in VARIANTES:
        res, fl, tr = roda(var, mascara)
        out['variantes'][var] = dict(cadeias=res, treino_teste=tr)
        flats[var] = fl
        print('\n%-16s %s' % (var, ' | '.join(
            '%s x%.2f' % (c, res[c]['factor_bd']) for c in CADEIAS)))
        print('%16s visco_escala per area %s; near x%.2f far x%.2f'
              % ('', res['visco_escala']['por_area'],
                 res['visco_escala']['near']['factor'],
                 res['visco_escala']['far']['factor']))

    # effect of alpha/F0 per fold (same training, only the synthetic changes)
    # and effect of removing A from the training
    out['comparacoes'] = {}
    for c in ('visco_escala', 'visco_pico', 'hibrido'):
        out['comparacoes'][c] = dict(
            estrito_vs_publicado_sem_A=sinal_eventos(
                flats['estrito'][c], flats['publicado_sem_A'][c]),
            publicado_sem_A_vs_publicado=sinal_eventos(
                flats['publicado_sem_A'][c], flats['publicado'][c]),
            estrito_com_A_vs_publicado=sinal_eventos(
                flats['estrito_com_A'][c], flats['publicado'][c]))
    esA = flats['estrito_com_A']
    out['ordem_estrito_com_A'] = dict(
        visco_vs_elast=sinal_eventos(esA['visco_escala'],
                                     esA['elast_escala']),
        usbm_vs_visco=sinal_eventos(esA['usbm'], esA['visco_escala']),
        pico_vs_usbm=sinal_eventos(esA['visco_pico'], esA['usbm']),
        hibrido_vs_usbm=sinal_eventos(esA['hibrido'], esA['usbm']),
        hibrido_vs_visco=sinal_eventos(esA['hibrido'], esA['visco_escala']),
        pico_vs_leidm=sinal_eventos(esA['visco_pico'], esA['lei_dm']))
    # sensitivity to the synthetic of area A in training: sem_K x BD x
    # published
    out['sensib_A'] = {}
    for c in ('visco_escala', 'visco_pico', 'hibrido'):
        out['sensib_A'][c] = dict(
            A_com_semK=out['variantes']['estrito_com_A']['cadeias'][c]
            ['factor_bd'])
        for rot, fA in (('A_com_BD', 'BD'), ('A_com_publicado', 'pub')):
            e2, _ = loao_var(pf, 'estrito_com_A', CADEIAS[c](), mascara,
                             cob, fonte_A=fA)
            out['sensib_A'][c][rot] = resume(e2)['factor_bd']
    est = flats['estrito']
    out['ordem_estrito'] = dict(
        visco_vs_elast=sinal_eventos(est['visco_escala'],
                                     est['elast_escala']),
        usbm_vs_visco=sinal_eventos(est['usbm'], est['visco_escala']),
        pico_vs_usbm=sinal_eventos(est['visco_pico'], est['usbm']),
        hibrido_vs_usbm=sinal_eventos(est['hibrido'], est['usbm']),
        pico_vs_leidm=sinal_eventos(est['visco_pico'], est['lei_dm']))
    for k, v in out['ordem_estrito'].items():
        print('  per fold %-15s A better in %d/%d pairs, %d/%d events '
              '(p=%s)' % (k, v['pares']['a_ganha'],
                          v['pares']['n_sem_empate'],
                          v['eventos']['a_ganha'],
                          v['eventos']['n_sem_empate'], v['eventos']['p']))

    out['heldout'], ho = heldout(pf, cob, pub_csv)
    h = out['heldout']
    print('\nheld-out: median corr V %.3f (global, same pairs %.3f;'
          ' n=%d) | fc bias %+.2f (global %+.2f) | ranking %.2f (global %.2f)'
          % (h['corr_mediana_heldout'], h['corr_mediana_publicado'],
             h['n_pares'], h['fc']['vies_heldout'], h['fc']['vies_publicado'],
             h['ranking']['mediana_heldout'] or np.nan,
             h['ranking']['mediana_publicado'] or np.nan))

    os.makedirs(D7, exist_ok=True)
    with open(os.path.join(D7, 'heldout_per_fold.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    campos = ['ev', 'area', 'st', 'serial', 'fold', 'd', 'm', 'ppv',
              'syn_raw', 'scale', 'corr', 'lag_s', 'fc_syn', 'fc_field',
              'pvs_syn', 'pvs_field']
    with open(os.path.join(D7, 'heldout_per_fold_pairs.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for fold in FOLDS:
            for p in pf[fold]:
                w.writerow({k: ('%.6e' % v if isinstance(v, float) else v)
                            for k, v in p.items() if k in campos})
    print('\n✓ %s (%s)' % (os.path.join(D7, 'heldout_per_fold.json'),
                           'COMPLETO' if out['completo'] else 'PARCIAL'))


if __name__ == '__main__':
    main()
