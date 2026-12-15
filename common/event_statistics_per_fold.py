#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/10.event_statistics_per_fold.py (paired
comparisons with the event as the unit, calibration per fold).

The method is documented in that script.
"""
import contextlib
import io
import json
import os
import sys

import numpy as np

import heldout_per_fold as L
import event_statistics as R

OUT = L.D7


def flats_variantes():
    ev_cfg = json.load(open(L.E5.EVJSON))
    carga = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    carga['2'] = L.E5.CHARGE_E2
    with contextlib.redirect_stdout(io.StringIO()):
        pf, cob = L.coleta(carga)
        pub_csv = L.le_csv('visco', carga)
        el_csv = L.le_csv('elast', carga)
    pf_el = {f: [dict(p, fold=f) for p in el_csv] for f in L.FOLDS}
    fl = {}
    for var in ('publicado', 'estrito_com_A'):
        fl[var] = {}
        for c, fab in L.CADEIAS.items():
            base = pf_el if c == 'elast_escala' else pf
            with contextlib.redirect_stdout(io.StringIO()):
                errs, _ = L.loao_var(base, var, fab(), True, cob)
            fl[var][c] = L.flat_bd(errs)
    with contextlib.redirect_stdout(io.StringIO()):
        _, ho = L.heldout(pf, cob, pub_csv)
    corr_el = {(p['ev'], p['st']): p['corr'] for p in el_csv}
    corr_pub = {(p['ev'], p['st']): p['corr'] for p in pub_csv}
    return fl, ho, corr_el, corr_pub, pub_csv
