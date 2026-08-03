#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
extract_slice2d.py — selection of pairs and vertical source→receiver
slices
============================================================================

For each selected pair (areas B/C/D; per area ~2 pairs SD<10, up to 3 in
10<=SD<30, 1 SD>=30; tiebreak = highest corr from the 1 m chain):

  1. vertical plane containing source and receiver, extended EXT m beyond
     each; 1 m sampling (nearest-neighbor on vp/vs/rho/id from the
     event's crop — coherent discrete lithology);
  2. air filled by vertically replicating the first rock below
     (datum via rock extension; NO free surface — sfviscoe2drec has no
     vacuum; the effect cancels out in the visco/elastic ratio);
  3. tau grids: tauo = 1/(2*pi*f0) constant; Qs(id) = alfa·Vs_litho,
     Qp = 2·Qs (calibrate_alpha.json); taup/s = tauo·(1+2/(Q−1));
     elastic twin uses taup=taus=tauo;
  4. par.json with source/receiver indices in the slice, t*_ray (integral
     ds/(Vs·Qs) along the straight in-plane ray) and t*_lei (global, with
     and without kappa).

Runs with plain Python + numpy (no container needed):
  python3 6.Viscoelastic_Analysis/stage1/extract_slice2d.py
Writes only to 6.Viscoelastic_Analysis/RESULTS/stage1/slices/.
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
OUTBASE = os.path.join(VE, 'RESULTS', 'stage1', 'slices')
CAL = os.path.join(VE, 'RESULTS', 'stage1', 'data',
                   'calibrate_alpha.json')
os.makedirs(OUTBASE, exist_ok=True)

EXT = 80          # m beyond the source and the receiver
F0 = 12.3
TAUO = 1.0 / (2.0 * np.pi * F0)
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}

MODEL_OF_EV = {}
for k in range(5, 11):
    MODEL_OF_EV['1911_F%02d' % k] = 'Model3D_1911'
for k in (1, 2, 3, 4, 5, 6, 8):
    MODEL_OF_EV['2023_F%d' % k] = 'Model3D_F%d' % k
AREA_OF_EV = {e: a for a, evs in
              {'B': ['1911_F%02d' % k for k in range(5, 11)],
               'C': ['2023_F1', '2023_F2', '2023_F3', '2023_F4',
                     '2023_F8'],
               'D': ['2023_F5', '2023_F6']}.items() for e in evs}


def read_rsf3d(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    o = lambda k: float(re.findall(r'\bo%s=([-\d.eE+]+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))
    return arr, (o('1'), o('2'), o('3'))


def write_rsf2d(path, arr_xz, d1=1.0, d2=1.0):
    nx, nz = arr_xz.shape
    binp = path + '@'
    arr_xz.astype('<f4').tofile(binp)
    with open(path, 'w') as f:
        f.write('extract_slice2d\n')
        f.write('in="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=%d d1=%g o1=0\n' % (nz, d1))
        f.write('n2=%d d2=%g o2=0\n' % (nx, d2))


def seleciona_pares():
    charge = {k: v.get('charge_kg') for k, v in json.load(open(
        os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')))['events'].items()}
    cand = []
    seen = set()
    for r in csv.DictReader(open(os.path.join(
            VF, 'RESULTS', 'data', 'metrics_batch.csv'))):
        if r['config'] != '1m' or r['comp'] != 'V':
            continue
        ev = r['evkey']
        if ev not in MODEL_OF_EV:
            continue
        key = (ev, r['station'])
        if key in seen:
            continue
        seen.add(key)
        d = float(r['dist_m'])
        sd = d / np.sqrt(float(charge[ev]))
        cand.append(dict(ev=ev, st=r['station'], area=AREA_OF_EV[ev],
                         d=d, sd=float(sd), corr=float(r['corr']),
                         idx=int(r['station'][1:])))
    sel = []
    for area in 'BCD':
        for lo, hi, nmax in ((0, 10, 2), (10, 30, 3), (30, 1e9, 1)):
            bin_ = sorted([c for c in cand if c['area'] == area
                           and lo <= c['sd'] < hi],
                          key=lambda c: -c['corr'])
            sel.extend(bin_[:nmax])
    return sel


def main():
    cal = json.load(open(CAL))
    alfa = cal['ancora']['alfa']
    leis = json.load(open(os.path.join(
        VF, 'RESULTS', 'data', 'qef_filter.json')))['leis']['GLOBAL']
    qs_of = {i: alfa * v for i, v in LITO_VS.items()}
    print('Qs per lithology:', {i: round(q, 1) for i, q in qs_of.items()})

    pares = seleciona_pares()
    print('%d pairs selected' % len(pares))
    vols = {}
    manifest = []
    for p in pares:
        ev = p['ev']
        mdl = MODEL_OF_EV[ev]
        if mdl not in vols:
            base = os.path.join(DEV, mdl)
            vols[mdl] = {k: read_rsf3d(os.path.join(
                base, 'model3d_%s.rsf' % k))
                for k in ('vel', 'vs', 'rho', 'id')}
        V = vols[mdl]
        geo = json.load(open(os.path.join(RES_REMOTO, ev,
                                          'geometry_effective.json')))
        src = geo['source']
        rec = next(r for r in geo['receivers'] if r['idx'] == p['idx'])
        sxy = np.array([src['x_m'], src['y_m']])
        rxy = np.array([rec['x_m'], rec['y_m']])
        dh = float(np.linalg.norm(rxy - sxy))
        u = (rxy - sxy) / dh
        ns = int(round(dh)) + 2 * EXT + 1
        base_xy = sxy - EXT * u

        idvol, orig = V['id']
        ox, oy, oz = orig
        nzz = idvol.shape[0]
        ss = np.arange(ns)
        xx = base_xy[0] + ss * u[0]
        yy = base_xy[1] + ss * u[1]
        ix = np.clip(np.round(xx - ox).astype(int), 0,
                     idvol.shape[2] - 1)
        iy = np.clip(np.round(yy - oy).astype(int), 0,
                     idvol.shape[1] - 1)

        sl = {}
        for k in ('vel', 'vs', 'rho', 'id'):
            arr = V[k][0]
            sl[k] = arr[:, iy, ix].T.copy()      # (ns, nz)
        # fill air (id==0) by replicating the first rock below
        for j in range(ns):
            col = sl['id'][j]
            rock = np.nonzero(col > 0)[0]
            if len(rock) == 0:
                sl['id'][j] = 3
                sl['vel'][j] = 2682.0
                sl['vs'][j] = 1745.0
                sl['rho'][j] = 3460.0
                continue
            k0 = rock[0]
            for k in ('vel', 'vs', 'rho', 'id'):
                sl[k][j, :k0] = sl[k][j, k0]

        ids = np.round(sl['id']).astype(int)
        qs = np.vectorize(lambda i: qs_of.get(i, qs_of[3]))(ids)
        qp = 2.0 * qs
        taus = TAUO * (1.0 + 2.0 / (qs - 1.0))
        taup = TAUO * (1.0 + 2.0 / (qp - 1.0))
        tauo = np.full_like(taus, TAUO)

        pdir = os.path.join(OUTBASE, '%s_%s' % (ev, p['st']))
        os.makedirs(pdir, exist_ok=True)
        write_rsf2d(os.path.join(pdir, 'vp.rsf'), sl['vel'])
        write_rsf2d(os.path.join(pdir, 'vs.rsf'), sl['vs'])
        write_rsf2d(os.path.join(pdir, 'rho.rsf'), sl['rho'])
        write_rsf2d(os.path.join(pdir, 'taup.rsf'), taup)
        write_rsf2d(os.path.join(pdir, 'taus.rsf'), taus)
        write_rsf2d(os.path.join(pdir, 'tauo.rsf'), tauo)

        is_, ir_ = EXT, EXT + int(round(dh))
        iz_s = int(np.clip(round(src['z_m'] - oz), 0, nzz - 1))
        iz_r = int(np.clip(round(rec['z_m'] - oz), 0, nzz - 1))

        # t*_ray: integral along the straight in-plane source->receiver ray
        nseg = max(2, int(2 * p['d']))
        tt = np.linspace(0.0, 1.0, nseg)
        rs = (1 - tt) * is_ + tt * ir_
        rz = (1 - tt) * iz_s + tt * iz_r
        seg = p['d'] / nseg
        jj = np.clip(np.round(rs).astype(int), 0, ns - 1)
        kk = np.clip(np.round(rz).astype(int), 0, sl['vs'].shape[1] - 1)
        ts_ray = float(np.sum(seg / (sl['vs'][jj, kk] * qs[jj, kk])))
        ts_lei = max(0.0, leis['kappa_s'] + leis['dtstar_dd'] * p['d'])
        ts_slope = leis['dtstar_dd'] * p['d']

        par = dict(ev=ev, st=p['st'], area=p['area'],
                   d3d=round(p['d'], 1), sd=round(p['sd'], 1),
                   corr_1m=p['corr'], ns=ns, nz=int(sl['vs'].shape[1]),
                   sx=is_, sz=iz_s, rx=ir_, rz=iz_r,
                   tstar_ray_ms=round(1e3 * ts_ray, 2),
                   tstar_lei_ms=round(1e3 * ts_lei, 2),
                   tstar_slope_ms=round(1e3 * ts_slope, 2),
                   frac_lito={str(i): round(float(np.mean(
                       ids[jj, kk] == i)), 3) for i in LITO_VS})
        with open(os.path.join(pdir, 'par.json'), 'w') as f:
            json.dump(par, f, indent=2)
        manifest.append(par)
        print('%s %s (area %s, d=%.0f m, SD=%.1f): slice %dx%d, '
              't*_ray=%.1f ms, t*_lei=%.1f ms'
              % (ev, p['st'], p['area'], p['d'], p['sd'], ns,
                 sl['vs'].shape[1], 1e3 * ts_ray, 1e3 * ts_lei))

    with open(os.path.join(OUTBASE, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print('✓ %d slices in %s' % (len(manifest), OUTBASE))


if __name__ == '__main__':
    main()
