#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 7.Viscoelastic_Simulations/03.calibrate_alpha_per_fold.py
(alpha and F0 per fold, from the training areas only).

The method is documented in that script.
"""
import csv
import json
import os
import sys

import numpy as np
import repo_paths as RP

QEF = os.path.join(RP.ELASTIC_DATA, 'qef_filter.json')
CAL = os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')
MET = os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv')
OUT = RP.ANALYSIS_DATA

AREA = {'W_1911': 'B', 'N_2023': 'C', 'S_2023': 'D', 'E2_2106': 'A'}
LITO = {'L01': 2038.0, 'L02': 1987.0, 'L03': 1745.0, 'L04': 1866.0}
F0_PUB = 12.3
SD_FAR = 10.0
FOLDS = {'sem_B': 'CD', 'sem_C': 'BD', 'sem_D': 'BC', 'BD': 'BCD'}


def aborta(msg):
    print('ABORT: ' + msg)
    sys.exit(1)


def area_do_evento(evkey):
    if evkey.startswith('1911_'):
        return 'B'
    if evkey in ('2023_F5', '2023_F6'):
        return 'D'
    if evkey.startswith('2023_'):
        return 'C'
    return 'A'


def fc_campo():
    """field centroid (V, 1-m grid), one per (event, station), with its area."""
    out, seen = [], set()
    for r in csv.DictReader(open(MET)):
        if r['config'] != '1m' or r['comp'] != 'V':
            continue
        k = (r['evkey'], r['station'])
        if k in seen:
            continue
        seen.add(k)
        out.append(dict(A=area_do_evento(r['evkey']),
                        fc=float(r['fc_field'])))
    return out


def slope_ols(pares):
    d = np.array([p['dist'] for p in pares])
    t = np.array([p['tstar'] for p in pares])
    return float(np.cov(d, t, bias=True)[0, 1] / np.var(d))


def tau_sls(qs, f0):
    """convention of 05.prepare_event_3d.py, Qp = 2 Qs."""
    tso = 1.0 / (2.0 * np.pi * f0)
    return dict(tauo_s=tso,
                taus_s=tso * (1.0 + 2.0 / (qs - 1.0)),
                taup_s=tso * (1.0 + 2.0 / (2.0 * qs - 1.0)))
