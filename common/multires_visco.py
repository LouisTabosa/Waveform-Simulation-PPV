#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 9.Pilot_Studies/22.multires_visco.py (window factorial on the
PHYSICAL tier).

The method is documented in that script.
"""
import csv
import json
import os
import re
import sys

import numpy as np
import repo_paths as RP

from multires import read_rsf, velocity_3c, centroid  # noqa: E402
from qshift import tstar_sr                                   # noqa: E402
from reference_event import on_field                            # noqa: E402
from stf_transfer import load_field, corr_frozen              # noqa: E402
from loao_chain import band_filter                 # noqa: E402

LOTE = RP.BASELINE_1M
MRES = RP.MULTIRES
EVJSON = RP.EVENTS_JSON
DT = 1e-4
CONFIGS = ('L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10',
           'D10')
EVENTOS = ('2', '1911_F06', '2023_F5', '2023_F8')
RUN_ART = {'2': '2', '1911_F06': '1911_F06',
           '2023_F5': '2023_F5', '2023_F8': '2023_F8'}
RUN_LOCAL = {'2': '2', '1911_F06': '1911_F06',
             '2023_F5': '2023_F5', '2023_F8': '2023_F8'}


def corr_lag(xb, xc, fs, lag_s=0.1):
    """multires_analysis recipe: optimal lag ±lag_s, |.| cosine."""
    nlag = int(lag_s * fs)
    cc = np.correlate(xb, xc, 'full')
    mid = len(xb) - 1
    sl = slice(mid - nlag, mid + nlag + 1)
    krel = int(np.argmax(np.abs(cc[sl]))) - nlag
    xcs = np.roll(xc, krel)
    c = float(abs(np.dot(xb, xcs)) /
              (np.linalg.norm(xb) * np.linalg.norm(xcs) + 1e-30))
    return c, krel


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.median(xs)), 4) if xs else None


def par_estacoes(geo_fino, geo_grosso):
    """[(idx_fino, idx_grosso)] by coordinate <1 m (paper recipe)."""
    pares = []
    for rb in geo_fino:
        rc = next((r for r in geo_grosso
                   if abs(r['x_m'] - rb['x_m']) < 1.0
                   and abs(r['y_m'] - rb['y_m']) < 1.0), None)
        if rc is not None:
            pares.append((rb, rc))
    return pares


def metricas_par(vb, vc, fs):
    """metrics fine(b) x coarse(c) for a pair of 3C traces."""
    ppv_b, ppv_c = float(np.abs(vb[0]).max()), float(np.abs(vc[0]).max())
    c, krel = corr_lag(vb[0], vc[0], fs)
    ts = tstar_sr(vb[0], vc[0], fs)          # >0: coarse more attenuated
    return dict(ppv_ratio_raw=round(ppv_c / (ppv_b + 1e-30), 4),
                corr_V=round(c, 3),
                atraso_ms=round(1000.0 * krel / fs, 1),
                dfc_hz=round(centroid(vc[0], fs) - centroid(vb[0], fs),
                             2),
                tstar_app_ms=round(1000.0 * ts, 2)
                if ts is not None else None)


def fecha_tier(rows, chave):
    """A_insitu + ppv_norm + aggregates of one tier in a cell."""
    rr = [r[chave] for r in rows if r.get(chave)]
    if not rr:
        return None
    A = float(np.median([x['ppv_ratio_raw'] for x in rr]))
    for x in rr:
        x['ppv_norm'] = round(x['ppv_ratio_raw'] / A, 4)
    normas = [x['ppv_norm'] for x in rr]
    return dict(A_insitu=round(A, 4),
                erro_ppv_norm_pct_med=round(float(np.median(
                    [abs(n - 1.0) for n in normas])) * 100.0, 1),
                disp_iqr_pct=round(float(np.subtract(
                    *np.percentile(normas, [75, 25]))) * 100.0, 1),
                corr_V_med=med([x['corr_V'] for x in rr]),
                atraso_ms_med=med([x['atraso_ms'] for x in rr]),
                dfc_hz_med=med([x['dfc_hz'] for x in rr]),
                tstar_app_ms_med=med([x['tstar_app_ms'] for x in rr]),
                corr_campo_med=med([x.get('corr_campo')
                                    for x in rr]))
