#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
calibrate_alpha.py — Q per lithology proportional to Vs, anchored to the
measurement
============================================================================

Model: Qs_i = alfa · Vs_i (standard heuristic for weathered shallow rock),
Qp_i = 2·Qs_i. The anchor is the MEASURED SLOPE dt*/dd of the global law
t*(d) = kappa + (dt*/dd)·d (qef_filter.json) — not Q_ef, which embeds the
conventional v_ref=2500.

If the path t* is dominated by S (vertical PPV dominated by S/surface):
  t*_par = INT ds/(Vs·Qs) = (1/alfa) · INT ds/Vs² = (1/alfa)·S_par
with S_par = sum of f_i·L/Vs_i² (straight-path fractions per lithology,
0.5 m sampling on the crop's id model, air cells excluded).
Per pair: observed dt*/dd ~ t*_par/L => alfa = median(S_par/L) / (dt*/dd).

Anchor pairs: B–D with SD = d/sqrt(m) >= 10 (far-field, where the path
term dominates over kappa). Sensitivity: alfa per area with that area's
dt*/dd.

Extra (notes): dynamic E and nu from (Vp,Vs,rho) vs the operator's
internal static geotechnical table (not distributed).

Runs with plain Python + numpy (no container needed):
  python3 6.Viscoelastic_Analysis/stage1/calibrate_alpha.py
Writes only to
  6.Viscoelastic_Analysis/RESULTS/stage1/data/calibrate_alpha.json
============================================================================
"""
import csv
import json
import os
import re

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
# the built models now live under RESULTS/ of the model folder
DEV = os.path.join(PROJ, '2.Build_Models', 'RESULTS')
VF = os.path.join(PROJ, '5.Elastic_Analysis')
RES_REMOTO = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
OUT = os.path.join(VE, 'RESULTS', 'stage1', 'data')
os.makedirs(OUT, exist_ok=True)

# lithologies (the project notes, not distributed): id -> (abbrev, Vs, Vp, rho)
LITO = {1: ('L01', 2038.0, 3348.0, 2920.0),
        2: ('L02', 1987.0, 3188.0, 3320.0),
        3: ('L03', 1745.0, 2682.0, 3460.0),
        4: ('L04', 1866.0, 3053.0, 3220.0)}
# geotechnical table (PNG, internal use): material -> (E_est GPa, nu_est)
GEO_EST = {'L04': (20.0, 0.35, 'unit L04 (operator static table)'),
           'L03': (15.0, 0.28, 'unit L03 (operator static table)'),
           'L02': (60.0, 0.21, 'unit L02 (operator static table)'),
           'L01': (17.0, 0.22, 'unit L01 (operator static table, proxy)')}

MODEL_OF_EV = {}
for k in range(5, 11):
    MODEL_OF_EV['1911_F%02d' % k] = 'Model3D_1911'
for k in (1, 2, 3, 4, 5, 6, 8):
    MODEL_OF_EV['2023_F%d' % k] = 'Model3D_F%d' % k
AREA_OF_EV = {e: a for a, evs in
              {'W_1911': ['1911_F%02d' % k for k in range(5, 11)],
               'N_2023': ['2023_F1', '2023_F2', '2023_F3', '2023_F4',
                          '2023_F8'],
               'S_2023': ['2023_F5', '2023_F6']}.items() for e in evs}


def read_rsf3d(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    o = lambda k: float(re.findall(r'\bo%s=([-\d.eE+]+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))
    return arr, (o('1'), o('2'), o('3'))      # (Z,Y,X), origins (x,y,z)


def path_fracs(idvol, orig, p0, p1, ds=0.5):
    """straight-path p0->p1 fractions per lithology (air excluded)."""
    ox, oy, oz = orig
    nzz, nyy, nxx = idvol.shape
    L = float(np.linalg.norm(np.subtract(p1, p0)))
    n = max(2, int(L / ds))
    tt = np.linspace(0.0, 1.0, n)
    xyz = np.outer(1 - tt, p0) + np.outer(tt, p1)
    ix = np.clip(np.round(xyz[:, 0] - ox).astype(int), 0, nxx - 1)
    iy = np.clip(np.round(xyz[:, 1] - oy).astype(int), 0, nyy - 1)
    iz = np.clip(np.round(xyz[:, 2] - oz).astype(int), 0, nzz - 1)
    ids = idvol[iz, iy, ix].astype(int)
    rock = ids > 0
    if rock.sum() < 2:
        return None, L
    fr = {i: float(np.mean(ids[rock] == i)) for i in LITO}
    return fr, L


def main():
    leis = json.load(open(os.path.join(
        VF, 'RESULTS', 'data', 'qef_filter.json')))['leis']
    ev_cfg = json.load(open(os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')))['events']
    charge = {k: v.get('charge_kg') for k, v in ev_cfg.items()}

    # 1m/V pairs from the paper (canonical source of d and SD)
    pares = []
    seen = set()
    for r in csv.DictReader(open(os.path.join(
            VF, 'RESULTS', 'data', 'metrics_batch.csv'))):
        if r['config'] != '1m' or r['comp'] != 'V':
            continue
        ev = r['evkey']
        if ev not in MODEL_OF_EV:
            continue                       # area A outside the anchor
        key = (ev, r['station'])
        if key in seen:
            continue
        seen.add(key)
        pares.append(dict(ev=ev, st=r['station'], area=AREA_OF_EV[ev],
                          d=float(r['dist_m']), m=float(charge[ev]),
                          idx=int(r['station'][1:])))

    vols = {}
    geos = {}
    rows = []
    for p in pares:
        mdl = MODEL_OF_EV[p['ev']]
        if mdl not in vols:
            vols[mdl] = read_rsf3d(os.path.join(DEV, mdl,
                                                'model3d_id.rsf'))
        if p['ev'] not in geos:
            geos[p['ev']] = json.load(open(os.path.join(
                RES_REMOTO, p['ev'], 'geometry_effective.json')))
        geo = geos[p['ev']]
        src = (geo['source']['x_m'], geo['source']['y_m'],
               geo['source']['z_m'])
        rec = next(r for r in geo['receivers'] if r['idx'] == p['idx'])
        rc = (rec['x_m'], rec['y_m'], rec['z_m'])
        idvol, orig = vols[mdl]
        fr, L = path_fracs(idvol, orig, src, rc)
        if fr is None:
            continue
        S = sum(fr[i] / LITO[i][1] ** 2 for i in LITO)   # s²/m² per m
        sd = p['d'] / np.sqrt(p['m'])
        rows.append(dict(ev=p['ev'], st=p['st'], area=p['area'],
                         d=round(p['d'], 1), sd=round(float(sd), 1),
                         fr={LITO[i][0]: round(fr[i], 3) for i in LITO},
                         S_por_m=S))

    far = [r for r in rows if r['sd'] >= 10.0]
    slope_g = leis['GLOBAL']['dtstar_dd']
    alfa = float(np.median([r['S_por_m'] for r in far])) / slope_g
    qs = {LITO[i][0]: round(alfa * LITO[i][1], 1) for i in LITO}
    qp = {k: round(2 * v, 1) for k, v in qs.items()}
    print('alfa (global, %d far B–D pairs) = %.4e  ->  Qs = %s'
          % (len(far), alfa, qs))

    area_alfa = {}
    for area, lei_key in (('W_1911', 'W_1911'), ('N_2023', 'N_2023'),
                          ('S_2023', 'S_2023')):
        sel = [r for r in far if r['area'] == area]
        if len(sel) < 4 or leis[lei_key]['dtstar_dd'] <= 0:
            continue
        aa = float(np.median([r['S_por_m'] for r in sel])) \
            / leis[lei_key]['dtstar_dd']
        area_alfa[area] = dict(alfa=aa, n=len(sel),
                               qs_HF=round(aa * LITO[3][1], 1))
        print('  %s: alfa=%.4e (n=%d) -> Qs_HF=%.1f'
              % (area, aa, len(sel), aa * LITO[3][1]))

    # path fraction averages (far)
    fr_med = {LITO[i][0]: round(float(np.median(
        [r['fr'][LITO[i][0]] for r in far])), 3) for i in LITO}
    print('median path fractions (far):', fr_med)

    # dynamic vs static E (the project notes, not distributed)
    edyn = {}
    for i, (sig, vs, vp, rho) in LITO.items():
        mu = rho * vs ** 2
        E = mu * (3 * vp ** 2 - 4 * vs ** 2) / (vp ** 2 - vs ** 2) / 1e9
        nu = (vp ** 2 - 2 * vs ** 2) / (2 * (vp ** 2 - vs ** 2))
        eest, nuest, nome = GEO_EST[sig]
        edyn[sig] = dict(E_dyn_GPa=round(E, 1), nu_dyn=round(nu, 3),
                         E_est_GPa=eest, nu_est=nuest,
                         razao_E=round(E / eest, 2), ref=nome)
        print('%s: E_dyn=%.1f GPa (nu %.2f) vs E_est=%.1f (nu %.2f) '
              '-> ratio %.1f [%s]' % (sig, E, nu, eest, nuest,
                                      E / eest, nome))

    out = dict(ancora=dict(slope_global=slope_g,
                           n_far=len(far), alfa=alfa),
               Qs=qs, Qp=qp, area_alfa=area_alfa,
               fracoes_caminho_far=fr_med,
               E_dyn_vs_est=edyn, pares=rows)
    with open(os.path.join(OUT, 'calibrate_alpha.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ calibrate_alpha.json')


if __name__ == '__main__':
    main()
