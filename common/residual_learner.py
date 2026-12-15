#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/02.residual_learner.py (residual
learner: what a learner fitted on the residuals of the physical model adds,
and what actually closes the gap in scalar PPV).

The method is documented in that script.
"""
import csv
import json
import os
import sys

import numpy as np
import repo_paths as RP

from loao_chain import (                           # noqa: E402
    AREAS, AREA_OF_EV, ols, usbm, loao, strat_sd, flat_bd)

CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
EVJSON = RP.EVENTS_JSON
OUT_DADOS = RP.ANALYSIS_DATA
CHARGE_E2 = 153.0                       # event 2 has no charge in the log

# Published factors per area and pooled over B-D, for the gate.
T9 = {'usbm': dict(A=2.15, B=1.87, C=1.74, D=1.48, bd=1.75),
      'visco': dict(A=1.84, B=2.63, C=2.73, D=6.15, bd=2.78)}
TOL = 0.02                              # relative tolerance of the gate
SHORT = {'E2_2106': 'A', 'W_1911': 'B', 'N_2023': 'C', 'S_2023': 'D'}
BD = [a for a in AREAS if a != 'E2_2106']


# ---------------------------------------------------------------------
# station-event pairs and predictors
# ---------------------------------------------------------------------
def le_pares():
    """The 77 station-event pairs of the viscoelastic model, with its features."""
    ev_cfg = json.load(open(EVJSON))['events']
    carga = {k: v.get('charge_kg') for k, v in ev_cfg.items()}
    carga['2'] = CHARGE_E2
    pares, seen = [], set()
    for r in csv.DictReader(open(CSV_E5)):
        if r['tier'] != 'visco':
            continue
        key = (r['evkey'], r['station'])
        if key in seen or carga.get(r['evkey']) is None:
            continue
        seen.add(key)
        pares.append(dict(
            ev=r['evkey'], area=AREA_OF_EV[r['evkey']], st=r['station'],
            d=float(r['dist_m']), m=float(carga[r['evkey']]),
            ppv=float(r['ppv_field']), syn_raw=float(r['syn_raw']),
            scale=float(r['scale']), fc_syn=float(r['fc_syn']),
            pvs_syn=float(r['pvs_syn_raw'])))
    return pares


def _lei_sitio(tr, alvo):
    """log(target) ~ 1 + log d + log m. alvo: 'escala' (scale) or 'pico' (peak)."""
    y = (np.log([p['scale'] for p in tr]) if alvo == 'escala'
         else np.log([p['ppv'] / p['syn_raw'] for p in tr]))
    X = np.column_stack([np.ones(len(tr)),
                         [np.log(p['d']) for p in tr],
                         [np.log(p['m']) for p in tr]])
    return ols(X, y)


def lei_dm(train, teste):
    """Control WITHOUT physics: two-parameter empirical law in (d, m).

    The peak-target predictor is synthetic_peak x K d^a m^b. Replacing
    the synthetic peak by 1 gives exactly this law, so the comparison
    measures what the physics adds once the calibration aims at the peak.
    The USBM law (one predictor, SD = d/sqrt(m)) does not provide this
    control.
    """
    X = np.column_stack([np.ones(len(train)),
                         [np.log(p['d']) for p in train],
                         [np.log(p['m']) for p in train]])
    b = ols(X, np.log([p['ppv'] for p in train]))
    return np.exp([b[0] + b[1] * np.log(p['d']) + b[2] * np.log(p['m'])
                   for p in teste])


def fisica(alvo):
    """Physical predictor: raw synthetic peak x site law fitted on `alvo`."""
    def prever(train, teste):
        b = _lei_sitio(train, alvo)
        return np.array([p['syn_raw'] * np.exp(b[0] + b[1] * np.log(p['d'])
                                               + b[2] * np.log(p['m']))
                         for p in teste])
    return prever


# ---------------------------------------------------------------------
# learner features: only quantities available BEFORE the blast
# ---------------------------------------------------------------------
FEATS = {
    'logsyn': lambda p: np.log10(p['syn_raw']),
    'fc_syn': lambda p: p['fc_syn'],
    'part': lambda p: np.log10(p['pvs_syn'] / p['syn_raw']),
    'logd': lambda p: np.log10(p['d']),
    'logm': lambda p: np.log10(p['m']),
}
FIS = ['logsyn', 'fc_syn', 'part']
CONJUNTOS = {
    'logd': ['logd'],
    'fis': FIS,
    'fis_d': FIS + ['logd'],
    'fis_d_m': FIS + ['logd', 'logm'],
}
# FORBIDDEN: corr, lag_s, scale (derived from the field trace)


def _X(pares, nomes):
    return np.array([[FEATS[n](p) for n in nomes] for p in pares], float)


def _residuos_oof(train, alvo):
    """Out-of-fold training residuals: inner LOAO over the training areas."""
    linhas, grupos = [], []
    areas_tr = sorted({p['area'] for p in train})
    for a in areas_tr:
        itr = [p for p in train if p['area'] != a]
        ite = [p for p in train if p['area'] == a]
        f = fisica(alvo)(itr, ite)
        for p, pr in zip(ite, f):
            linhas.append((p, float(np.log10(p['ppv'] / pr))))
            grupos.append(a)
    return linhas, np.array(grupos)


def aprendiz(alvo, nomes, ajusta=None):
    """Residual learner on the physical predictor, with out-of-fold residuals.

    `ajusta(Xtr, ytr, groups) -> f(X)` swaps the model; the default is
    OLS, the transparent learner reported in the article.
    """
    def prever(train, teste):
        base = fisica(alvo)(train, teste)
        linhas, grupos = _residuos_oof(train, alvo)
        Xtr = _X([p for p, _ in linhas], nomes)
        ytr = np.array([r for _, r in linhas])
        if ajusta is None:
            A = np.column_stack([np.ones(len(Xtr)), Xtr])
            b = ols(A, ytr)
            def f(X):
                return np.column_stack([np.ones(len(X)), X]) @ b
        else:
            f = ajusta(Xtr, ytr, grupos)
        return base * 10.0 ** f(_X(teste, nomes))
    return prever


def stack(peso):
    """Stacks physics and empirical law in log10: 'media', 'linear' or 'sd'."""
    def prever(train, teste):
        fis = np.log10(fisica('escala')(train, teste))
        emp = np.log10(usbm(train, teste))
        if peso == 'media':
            return 10.0 ** (0.5 * (fis + emp))
        if peso == 'sd':
            sd = np.array([p['d'] / np.sqrt(p['m']) for p in teste])
            return 10.0 ** np.where(sd < 10.0, fis, emp)
        # linear blend: weight fitted on the training set, out-of-fold
        linhas, _ = _residuos_oof(train, 'escala')
        tr = [p for p, _ in linhas]
        ftr = np.log10(fisica('escala')(train, tr))
        etr = np.log10(usbm(train, tr))
        ytr = np.log10([p['ppv'] for p in tr])
        A = np.column_stack([np.ones(len(tr)), ftr, etr])
        b = ols(A, ytr)
        return 10.0 ** (b[0] + b[1] * fis + b[2] * emp)
    return prever


# ---------------------------------------------------------------------
# metrics and tests
# ---------------------------------------------------------------------
def resume(errs):
    por = {SHORT[a]: round(float(10 ** np.median(errs[a][0])), 2)
           for a in errs}
    por_dex = {SHORT[a]: round(float(np.median(errs[a][0])), 2)
               for a in errs}
    bd = np.concatenate([errs[a][0] for a in BD if a in errs])
    s = strat_sd(errs)
    return dict(por_area=por, por_area_dex=por_dex, n_bd=int(len(bd)),
                pooled_bd=round(float(np.median(bd)), 3),
                factor_bd=round(float(10 ** np.median(bd)), 2),
                near=s['near'], far=s['far'])


def sinal(fa, fb, filtro=None):
    """Two-sided paired sign test: how often predictor A errs less than B."""
    from math import comb
    ks = sorted(set(fa) & set(fb))
    if filtro is not None:
        ks = [k for k in ks if filtro(fa[k])]
    dif = [(fa[k][0], fb[k][0]) for k in ks if fa[k][0] != fb[k][0]]
    n = len(dif)
    w = sum(1 for a, b in dif if a < b)
    p = (min(1.0, 2.0 * sum(comb(n, k) for k in range(max(w, n - w), n + 1))
             / 2.0 ** n) if n else 1.0)
    return dict(a_ganha=w, n_sem_empate=n, n=len(ks),
                p=float('%.2g' % p))


def porta_sanidade(pares):
    """Reproduces the published empirical and waveform-target rows, or aborts."""
    checa = [('usbm', resume(loao(pares, usbm))),
             ('visco', resume(loao(pares, fisica('escala'))))]
    ruim = []
    for nome, r in checa:
        alvo = T9[nome]
        for a in 'ABCD':
            if abs(r['por_area'][a] - alvo[a]) > TOL * alvo[a]:
                ruim.append('%s area %s: %.2f != %.2f'
                            % (nome, a, r['por_area'][a], alvo[a]))
        if abs(r['factor_bd'] - alvo['bd']) > TOL * alvo['bd']:
            ruim.append('%s pooled B-D: %.2f != %.2f'
                        % (nome, r['factor_bd'], alvo['bd']))
    print('sanity gate against the published factors:')
    for nome, r in checa:
        print('  %-6s %s pooled B-D x%.2f (expected x%.2f)'
              % (nome, r['por_area'], r['factor_bd'], T9[nome]['bd']))
    if ruim:
        raise SystemExit('!! protocol DIFFERS from the published one:\n  '
                         + '\n  '.join(ruim))
    print('  OK: both published rows are reproduced\n')
    return {nome: r for nome, r in checa}


# ---------------------------------------------------------------------
# benchmark of learner families
# ---------------------------------------------------------------------
def modelos_sklearn():
    """(name, constructor, grid) for the benchmark; [] without scikit-learn."""
    try:
        from sklearn.ensemble import (HistGradientBoostingRegressor,
                                      RandomForestRegressor)
        from sklearn.linear_model import Lasso, LinearRegression, Ridge
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler
        from sklearn.svm import SVR
    except ImportError:
        return []
    try:
        from xgboost import XGBRegressor
    except ImportError:
        XGBRegressor = None

    def esc(m):
        return make_pipeline(StandardScaler(), m)

    grade = [
        ('OLS linear', lambda _: LinearRegression(), [None]),
        ('Ridge', lambda a: esc(Ridge(alpha=a)), [0.01, 0.1, 1.0, 10.0]),
        ('Lasso', lambda a: esc(Lasso(alpha=a, max_iter=100000)),
         [0.001, 0.01, 0.1]),
        ('Poly2+Lasso',
         lambda a: make_pipeline(PolynomialFeatures(2, include_bias=False),
                                 StandardScaler(),
                                 Lasso(alpha=a, max_iter=100000)),
         [0.001, 0.01, 0.1]),
        ('Random Forest',
         lambda k: RandomForestRegressor(n_estimators=400, max_depth=k,
                                         random_state=0),
         [2, 3, None]),
        ('HistGB',
         lambda k: HistGradientBoostingRegressor(max_depth=k, max_iter=200,
                                                 learning_rate=0.05,
                                                 random_state=0),
         [2, 3]),
        ('MLP',
         lambda a: esc(MLPRegressor(hidden_layer_sizes=(16,), alpha=a,
                                    max_iter=20000, random_state=0)),
         [0.01, 1.0]),
        ('SVR (RBF)', lambda c: esc(SVR(C=c, epsilon=0.05)), [1.0, 10.0]),
    ]
    if XGBRegressor is not None:
        grade.append(('XGBoost',
                      lambda k: XGBRegressor(max_depth=k, n_estimators=200,
                                             learning_rate=0.05,
                                             random_state=0, verbosity=0),
                      [2, 3]))
    return grade


def ajusta_com(cons, grade):
    """Hyperparameter selection by NESTED LOAO over the training groups."""
    def ajusta(Xtr, ytr, grupos):
        melhor, best = None, np.inf
        gs = sorted(set(grupos))
        for par in grade:
            errs = []
            for g in gs:
                sel = grupos != g
                if sel.sum() < 4 or (~sel).sum() < 1:
                    continue
                mdl = cons(par)
                mdl.fit(Xtr[sel], ytr[sel])
                errs.append(np.abs(mdl.predict(Xtr[~sel]) - ytr[~sel]))
            sc = float(np.median(np.concatenate(errs))) if errs else np.inf
            if sc < best:
                melhor, best = par, sc
        mdl = cons(melhor)
        mdl.fit(Xtr, ytr)
        return lambda X: mdl.predict(X)
    return ajusta
