#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==========================================================================
05.datum_by_area.py — how well the model surface matches the surveyed
ground, area by area
==========================================================================

The geological model is interpolated from a few interpreted sections,
so its free surface is only as good as that interpolation. This script
measures the misfit directly: for every surveyed point it compares the
model's surface height at those coordinates with the surveyed
elevation. The model's vertical axis runs opposite to elevation, so a
perfect surface would leave ONE constant offset between the two
frames; what is reported per area is the max-min spread of that
residual, in metres. Small spread means the sections constrain the
surface there; large spread means the crop extrapolates beyond them.

It does NOT rebuild any voxel model. It rebuilds ONLY the top surface
over the full domain, with the same constants, splines and smoothing
as the model builder, and evaluates it at the surveyed points. As a
sanity check it first reproduces the datum block already stored with
each existing crop before aggregating anything.

Two counts are reported per area: raw values (a station repeated
across events counts once per event, plus hole collars) and unique
values (stations deduplicated by name and position, collars kept per
event since the holes are distinct).

Station and collar elevations come from the blast spreadsheet. Area A
contributes the three shots of its calibration campaign, of which only
the signature shot is part of the modelled corpus.

Output: 2.Build_Models/RESULTS/data/datum_by_area.json
Usage: 0.Environment/run_madagascar.sh --pip-openpyxl \
       "python3 2.Build_Models/05.datum_by_area.py"
==========================================================================
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, UnivariateSpline, interp1d
from scipy.ndimage import gaussian_filter
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

XLSX_FILE = os.path.join(RP.MODEL_INPUTS, 'Layers.xlsx')
EVENTOS_JSON = RP.EVENTS_JSON
XLSX_CAMPO = os.path.join(RP.DATA_INPUTS, 'blast_data.xlsx')
OUT = os.path.join(RP.MODELS, 'data', 'datum_by_area.json')
Y_EXCL = 550.0            # same exclusion the geometry builder uses
# the three area-A shots of the 2021-06-22 calibration campaign
LOCAIS_A = ('Area_A_Signature', 'Area_A_Test_1', 'Area_A_Test_2')

# --- constants identical to the model builder ---
X_MIN_FULL, X_MAX_FULL = 0.0, 1560.0
Y_MIN_FULL, Y_MAX_FULL = 0.0, 600.0
Z_BASE = 400.0
Y_POSITIONS = [0.0, 100.0, 300.0, 500.0, 600.0]
YPOS_TO_SEC = [2, 2, 1, 0, 0]
RESOLUTION = 1.0
NX_FULL = int((X_MAX_FULL - X_MIN_FULL) / RESOLUTION) + 1
NY_FULL = int((Y_MAX_FULL - Y_MIN_FULL) / RESOLUTION) + 1
SUFIXOS = {0: '2-2l', 1: '3-3l', 2: '4-4l'}
SPLINE_SMOOTH_FACTOR = 1.5
GAUSS_SIGMA_SURFACE = 5.0
PINCH_OUT_WIDTH = 60.0

CROPS = {
    'Model3D_1911': ['1911_F%02d' % k for k in range(5, 11)],
    'Model3D_F1': ['2023_F1'], 'Model3D_F2': ['2023_F2'],
    'Model3D_F3': ['2023_F3'], 'Model3D_F4': ['2023_F4'],
    'Model3D_F5': ['2023_F5'], 'Model3D_F6': ['2023_F6'],
    'Model3D_F8': ['2023_F8'],
}
AREA_DE = {'1911': 'B', 'F1': 'C', 'F2': 'C', 'F3': 'C', 'F4': 'C',
           'F8': 'C', 'F5': 'D', 'F6': 'D'}


def smooth_interp_x(x_data, z_data, x_eval, smooth_factor=2):
    n = len(x_data)
    s = smooth_factor * n
    idx_sort = np.argsort(x_data)
    x_s = x_data[idx_sort]
    z_s = z_data[idx_sort]
    _, unique_idx = np.unique(x_s, return_index=True)
    x_s = x_s[unique_idx]
    z_s = z_s[unique_idx]
    if len(x_s) < 4:
        f = interp1d(x_s, z_s, kind='linear', fill_value='extrapolate')
        return f(x_eval)
    try:
        spl = UnivariateSpline(x_s, z_s, s=s, k=4)
    except Exception:
        spl = UnivariateSpline(x_s, z_s, s=s, k=3)
    return spl(x_eval)


def topo_l04_full():
    """Top surface over the full domain. Only the topmost unit is
    rebuilt: it is always present, so it has no pinch-out to handle."""
    dados = {}
    for sec_idx, sufixo in SUFIXOS.items():
        df = pd.read_excel(XLSX_FILE, sheet_name='L04%s' % sufixo) \
               .sort_values('x').reset_index(drop=True)
        dados[sec_idx] = df
    x_fino = np.linspace(X_MIN_FULL, X_MAX_FULL, max(2000, NX_FULL))
    topo_secao = {}
    for sec_idx in range(3):
        df = dados[sec_idx]
        z_interp = smooth_interp_x(df.x.values, df.z.values, x_fino,
                                   SPLINE_SMOOTH_FACTOR)
        z_interp[x_fino < df.x.min()] = df.z.values[np.argmin(df.x.values)]
        z_interp[x_fino > df.x.max()] = df.z.values[np.argmax(df.x.values)]
        topo_secao[sec_idx] = np.clip(z_interp, 0, Z_BASE)
    x_malha = np.linspace(X_MIN_FULL, X_MAX_FULL, NX_FULL)
    y_malha = np.linspace(Y_MIN_FULL, Y_MAX_FULL, NY_FULL)
    sup = np.zeros((NX_FULL, NY_FULL))
    for ix in range(NX_FULL):
        idx_fino = np.argmin(np.abs(x_fino - x_malha[ix]))
        z5 = np.array([topo_secao[YPOS_TO_SEC[k]][idx_fino]
                       for k in range(len(Y_POSITIONS))])
        cs = CubicSpline(Y_POSITIONS, z5, bc_type='natural')
        sup[ix, :] = cs(y_malha)
    sup = np.clip(sup, 0, Z_BASE)
    smoothed = gaussian_filter(sup, sigma=GAUSS_SIGMA_SURFACE / RESOLUTION)
    smoothed[sup > Z_BASE - 5] = Z_BASE
    return np.clip(smoothed, 0, Z_BASE)


def main():
    topo = topo_l04_full()
    ev_cfg = json.load(open(EVENTOS_JSON))['events']

    def topo_at(x, y):
        ix = min(max(int(round((x - X_MIN_FULL) / RESOLUTION)), 0),
                 NX_FULL - 1)
        iy = min(max(int(round((y - Y_MIN_FULL) / RESOLUTION)), 0),
                 NY_FULL - 1)
        return float(topo[ix, iy])

    # --- sanity: reproduce the datum block of each crop_info.json ---
    for crop, events in CROPS.items():
        ref_p = os.path.join(RP.MODELS, crop, 'crop_info.json')
        if not os.path.exists(ref_p):
            print('note: %s has no crop_info.json, sanity check '
                  'skipped' % crop)
            continue
        ref = json.load(open(ref_p)).get('datum', {})
        vals = []
        for k in events:
            ev = ev_cfg[k]
            zs = ev.get('receivers_z_m') or []
            for i, (rx, ry) in enumerate(ev['receivers_xy_m']):
                zm = zs[i] if i < len(zs) else None
                if zm is not None:
                    vals.append(topo_at(rx, ry) + zm)
            if ev.get('collar_z_m') is not None:
                sx, sy = ev['source_xy_m']
                vals.append(topo_at(sx, sy) + ev['collar_z_m'])
        dv = np.array(vals)
        for chave, got in (('mediana', np.median(dv)), ('minimo', dv.min()),
                           ('maximo', dv.max()), ('n', len(dv))):
            assert abs(got - ref[chave]) < 1e-6, (crop, chave, got,
                                                  ref[chave])
        print('sanidade %s: datum reproduzido (n=%d, espalh=%.1f m)'
              % (crop, len(dv), dv.max() - dv.min()))

    # --- area A: read straight from the spreadsheet ---
    import datetime
    import openpyxl
    wb = openpyxl.load_workbook(XLSX_CAMPO, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    idx = {str(h): i for i, h in enumerate(rows[0])}
    g = lambda r, c: r[idx[c]]
    a_rows = []
    for r in rows[1:]:
        d = g(r, 'Data')
        if d is None:
            continue
        dd = d.date() if isinstance(d, datetime.datetime) else d
        if dd == datetime.date(2021, 6, 22) and str(g(r, 'Local')) \
                in LOCAIS_A:
            a_rows.append(r)
    assert a_rows, 'campaign of 22/06/2021 not found in the sheet'
    # frame check: the stations of the signature event must appear in
    # the spreadsheet at the same coordinates (within 1 m)
    xy_sheet = [(float(g(r, 'Xm')), float(g(r, 'Ym'))) for r in a_rows]
    for rx, ry in ev_cfg['2']['receivers_xy_m']:
        assert any(abs(rx - x) < 1.0 and abs(ry - y) < 1.0
                   for x, y in xy_sheet), ('station of event 2 not in the '
                                           'sheet', rx, ry)

    # --- aggregation per area ---
    out = dict(note='datum = model surface height + surveyed elevation '
                    '(the model z axis runs opposite to elevation), so '
                    'a perfect surface leaves one constant; area A is '
                    'read straight from the blast spreadsheet',
               por_area={})
    brutos, unicos = {}, {}
    n_excl_a = 0
    for r in a_rows:
        rx, ry = float(g(r, 'Xm')), float(g(r, 'Ym'))
        zm = g(r, 'Zm')
        if zm is None:
            continue
        if ry >= Y_EXCL or not (X_MIN_FULL <= rx <= X_MAX_FULL
                                and Y_MIN_FULL <= ry <= Y_MAX_FULL):
            n_excl_a += 1
            continue
        v = topo_at(rx, ry) + float(zm)
        brutos.setdefault('A', []).append(v)
        unicos.setdefault('A', {})[(str(g(r, 'REC')), round(rx, 1),
                                    round(ry, 1))] = v
    colares_a = {}
    for r in a_rows:
        loc = str(g(r, 'Local'))
        zd = g(r, 'Zd')
        if zd is None or loc in colares_a:
            continue
        sx, sy = float(g(r, 'Xd')), float(g(r, 'Yd'))
        colares_a[loc] = topo_at(sx, sy) + float(zd)
    for loc, v in colares_a.items():
        brutos.setdefault('A', []).append(v)
        unicos.setdefault('A', {})[('collar_' + loc, 0, 0)] = v
    if n_excl_a:
        print('area A: %d stations excluded (y>=%.0f or outside the '
              'domain)' % (n_excl_a, Y_EXCL))
    for crop, events in CROPS.items():
        area = AREA_DE[crop.split('_')[1]]
        for k in events:
            ev = ev_cfg[k]
            zs = ev.get('receivers_z_m') or []
            nomes = ev.get('receivers_names') or []
            for i, (rx, ry) in enumerate(ev['receivers_xy_m']):
                zm = zs[i] if i < len(zs) else None
                if zm is None:
                    continue
                v = topo_at(rx, ry) + zm
                brutos.setdefault(area, []).append(v)
                unicos.setdefault(area, {})[
                    (nomes[i] if i < len(nomes) else 'R%d' % i,
                     round(rx, 1), round(ry, 1))] = v
            if ev.get('collar_z_m') is not None:
                sx, sy = ev['source_xy_m']
                v = topo_at(sx, sy) + ev['collar_z_m']
                brutos.setdefault(area, []).append(v)
                unicos.setdefault(area, {})[('collar_' + k,
                                             round(sx, 1),
                                             round(sy, 1))] = v
    for area in sorted(brutos):
        b = np.array(brutos[area])
        u = np.array(list(unicos[area].values()))
        # split the count into unique stations and collars, which is
        # the counting rule quoted in the paper's table note
        n_col = sum(1 for k in unicos[area] if str(k[0]).startswith(
            'collar_'))
        out['por_area'][area] = dict(
            n_bruto=len(b), n_unico=len(u),
            n_estacoes=len(u) - n_col, n_collars=n_col,
            mediana=round(float(np.median(u)), 1),
            espalhamento=round(float(u.max() - u.min()), 1),
            espalhamento_bruto=round(float(b.max() - b.min()), 1))
        print('area %s: n_unique=%d (%d stations + %d collars) '
              'median=%.1f spread=%.1f m (raw n=%d, %.1f m)'
              % (area, len(u), len(u) - n_col, n_col, np.median(u),
                 u.max() - u.min(), len(b), b.max() - b.min()))
    todas = np.concatenate([np.array(list(unicos[a].values()))
                            for a in unicos])
    out['constante_global_mediana'] = round(float(np.median(todas)), 1)
    os.makedirs(os.path.join(RP.MODELS, 'data'), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
