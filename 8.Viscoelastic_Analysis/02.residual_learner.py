#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
residual learner: what a learner fitted on the residuals of the physical
model adds, and what actually closes the gap in scalar PPV
============================================================================

Under leave-one-area-out (LOAO) the physical model predicts

    PPV = raw synthetic peak  x  site law(d, m),

with the site law fitted on the OPTIMAL WAVEFORM SCALE (the factor that
matches the whole trace) and not on the ratio of peaks. That is the right
target for waveform work, but when the deliverable is the scalar peak the
calibration then aims at a quantity other than the predicted one. This
script measures the size of that effect and tests what a residual learner
adds after it.

Predictors, all under the SAME protocol (LOAO by area, training on every
other area, pooled over B-D, stratified at SD = 10):

  1. empirical USBM law, refitted in each fold
  2. physics + site law fitted on the waveform SCALE
  3. physics + site law fitted on the PEAK
  4. 2 + residual learner on quantities computed by the model
  5. feature ablation of the learner (log d only; physics only;
     physics + log d; physics + log d + log charge) and stacking of the
     physical and empirical predictions
  6. benchmark of learner families under nested LOAO for hyperparameters

The learner only sees quantities available BEFORE the blast: synthetic
peak and PVS, PVS/PPV partition, synthetic spectral centroid, distance
and charge. `corr`, `lag_s` and `scale` are FORBIDDEN as features: they
come from the match with the field trace. Training residuals are
out-of-fold (inner LOAO over the three training areas), never in-sample.

SANITY GATE: the script first reproduces the published global-calibration
factors (empirical law and waveform-target physics) and ABORTS if they
differ, which guarantees that the protocol is the same.

Runs on the host or in the container. The benchmark (6) needs
scikit-learn and xgboost (0.Environment/requirements_learners.txt) and is
skipped with a warning when they are missing; 1 to 5 need numpy only.
============================================================================
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
from loao_chain import AREAS, AREA_OF_EV, usbm, loao, flat_bd  # noqa: E402
from residual_learner import (  # noqa: E402
    CONJUNTOS, OUT_DADOS, SHORT, T9, _lei_sitio, ajusta_com, aprendiz,
    fisica, le_pares, lei_dm, modelos_sklearn, porta_sanidade, resume,
    sinal, stack)


# ---------------------------------------------------------------------
def main():
    os.makedirs(OUT_DADOS, exist_ok=True)
    pares = le_pares()
    print('pairs: %d (%s)\n'
          % (len(pares), {SHORT[a]: sum(1 for p in pares if p['area'] == a)
                          for a in AREAS}))
    san = porta_sanidade(pares)

    out = dict(
        _comment='Calibration target and residual learner on the physical '
                 'baseline, under the LOAO protocol of the article. '
                 'Learner features: only quantities computed by the model '
                 'before the blast (corr, lag_s and scale are forbidden).',
        n_pares=len(pares),
        protocolo=dict(validacao='leave-one-area-out (A-D), pooled B-D',
                       alvo_pico='site law fitted on log(field_PPV/'
                                 'pico_sintetico)',
                       residuos_treino='out-of-fold (inner LOAO over the 3 '
                                       'training areas)',
                       features_proibidas=['corr', 'lag_s', 'scale']),
        sanidade=dict(tabela9=T9, obtido={k: v['por_area']
                                          for k, v in san.items()},
                      ok=True))

    # --- main predictors
    cad, fl = {}, {}
    for nome, prev in (('usbm', usbm),
                       ('lei_dm', lei_dm),
                       ('fisica_escala', fisica('escala')),
                       ('fisica_pico', fisica('pico')),
                       ('hibrido', aprendiz('escala', CONJUNTOS['fis_d']))):
        errs = loao(pares, prev)
        cad[nome] = resume(errs)
        fl[nome] = flat_bd(errs)
        print('%-15s pooled B-D x%.2f | near x%.2f (n=%d) | far x%.2f (n=%d)'
              % (nome, cad[nome]['factor_bd'], cad[nome]['near']['factor'],
                 cad[nome]['near']['n'], cad[nome]['far']['factor'],
                 cad[nome]['far']['n']))
    out['cadeias'] = cad

    # --- feature ablation and stacking
    abl = {}
    for tag, nomes in CONJUNTOS.items():
        abl['aprendiz_' + tag] = resume(
            loao(pares, aprendiz('escala', nomes)))['factor_bd']
    abl['pico_mais_aprendiz'] = resume(
        loao(pares, aprendiz('pico', CONJUNTOS['fis_d'])))['factor_bd']
    for tag in ('media', 'linear', 'sd'):
        abl['stack_' + tag] = resume(loao(pares, stack(tag)))['factor_bd']
    out['ablacao'] = abl
    print('\nablacao:', json.dumps(abl))

    # --- sign tests
    far = lambda t: t[1] / np.sqrt(t[2]) >= 10.0        # noqa: E731
    perto = lambda t: t[1] / np.sqrt(t[2]) < 10.0       # noqa: E731
    sg = dict(
        pico_vs_escala=sinal(fl['fisica_pico'], fl['fisica_escala']),
        pico_vs_usbm=sinal(fl['fisica_pico'], fl['usbm']),
        pico_vs_usbm_far=sinal(fl['fisica_pico'], fl['usbm'], far),
        pico_vs_usbm_near=sinal(fl['fisica_pico'], fl['usbm'], perto),
        hibrido_vs_escala=sinal(fl['hibrido'], fl['fisica_escala']),
        hibrido_vs_usbm=sinal(fl['hibrido'], fl['usbm']),
        hibrido_vs_pico=sinal(fl['hibrido'], fl['fisica_pico']),
        pico_vs_leidm=sinal(fl['fisica_pico'], fl['lei_dm']),
        pico_vs_leidm_far=sinal(fl['fisica_pico'], fl['lei_dm'], far),
        leidm_vs_usbm=sinal(fl['lei_dm'], fl['usbm']))
    out['sinal'] = sg
    print('sinal:', json.dumps(sg))

    # --- exponents of the two site laws (whole dataset)
    out['expoentes'] = {
        alvo: dict(d=round(float(_lei_sitio(pares, alvo)[1]), 2),
                   m=round(float(_lei_sitio(pares, alvo)[2]), 2))
        for alvo in ('escala', 'pico')}
    print('expoentes:', json.dumps(out['expoentes']))

    # --- robustness: leave-one-event-out
    for p in pares:
        p['area_ev'] = p['area']
    loeo = {}
    for nome, prev in (('usbm', usbm), ('lei_dm', lei_dm),
                       ('fisica_escala', fisica('escala')),
                       ('fisica_pico', fisica('pico')),
                       ('hibrido', aprendiz('escala', CONJUNTOS['fis_d']))):
        errs = {}
        for ev in sorted({p['ev'] for p in pares}):
            tr = [p for p in pares if p['ev'] != ev]
            te = [p for p in pares if p['ev'] == ev]
            if not te or AREA_OF_EV[ev] == 'E2_2106':
                continue
            pred = prev(tr, te)
            errs[ev] = np.abs(np.log10(pred / np.array([p['ppv']
                                                        for p in te])))
        v = np.concatenate([errs[e] for e in errs])
        loeo[nome] = round(float(10 ** np.median(v)), 2)
    out['loeo'] = loeo
    print('LOEO (B-D):', json.dumps(loeo))

    # --- benchmark of learner families
    grade = modelos_sklearn()
    if not grade:
        print('\n!! scikit-learn missing: benchmark SKIPPED')
        out['benchmark'] = None
    else:
        bench = {}
        for nome, cons, pars in grade:
            f = resume(loao(pares, aprendiz(
                'escala', CONJUNTOS['fis_d'],
                ajusta_com(cons, pars))))['factor_bd']
            bench[nome] = f
            print('  bench %-14s x%.2f' % (nome, f))
        out['benchmark'] = dict(
            fatores=bench,
            features=CONJUNTOS['fis_d'],
            melhor=min(bench, key=bench.get),
            melhor_fator=min(bench.values()),
            pior=max(bench, key=bench.get),
            pior_fator=max(bench.values()),
            n_abaixo_da_lei=sum(1 for v in bench.values()
                                if v < cad['usbm']['factor_bd']))

    dest = os.path.join(OUT_DADOS, 'residual_learner.json')
    with open(dest, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False, sort_keys=True)
    print('\n✓ %s' % dest)


if __name__ == '__main__':
    main()
