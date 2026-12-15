#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
copy of the 1-m model with the INTERNAL interfaces shifted vertically
============================================================================

The elevation of the geological surfaces and of the surveyed collars
differ by up to 34.8 m. This script builds the models that measure how
much such an error matters. The interfaces are shifted by dz metres,
column by column, while the top of the rock (free surface, source and
receiver positions) and the air stay identical:

    new[k] = old[clip(k - dz, k0, NZ-1)]   for k >= k0 (rock)
    new[k] = old[k]                        for k <  k0 (air)

with k0 the first rock node of the column and z downwards (index 0 = top).
dz > 0 lowers the interfaces (the top unit thickens); dz < 0 raises them
(the bottom unit thickens). The four volumes (id, vel, vs, rho) share the
SAME index map, so properties stay constant per lithology.

Checks (abort): air is identical; properties stay constant per lithology;
dz = 0 gives volumes byte-identical to the original.

Output: 2.Build_Models/RESULTS/shifted/<model>__dz<sign><|dz|>/
Usage: python3 7.Viscoelastic_Simulations/10.shift_interfaces.py \
         --fino Model3D_F5 --dz -35,-10,0,10,35
============================================================================
"""
import argparse
import hashlib
import json
import os
import re
import shutil

import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

OUT = RP.SHIFTED
VOLS = ('id', 'vel', 'vs', 'rho')


def dims(hdr):
    txt = open(hdr).read()
    return [int(re.findall(r'\bn%d=(\d+)' % i, txt)[-1]) for i in (1, 2, 3)]


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def nome_dz(fino, dz):
    return '%s__dz%s%d' % (fino, 'm' if dz < 0 else 'p', abs(dz))


def desloca(fino, dz):
    src = os.path.join(RP.MODELS, fino)
    n1, n2, n3 = dims(os.path.join(src, 'model3d_id.rsf'))
    shp = (n3, n2, n1)                       # (NZ, NY, NX), z downwards
    vol = {v: np.fromfile(os.path.join(src, 'model3d_%s.rsf@' % v),
                          dtype=np.float32).reshape(shp) for v in VOLS}
    ar = vol['id'] == 0
    roc = ~ar
    k0 = np.argmax(roc, axis=0)              # first rock node
    tem = roc.any(axis=0)
    ks = np.arange(shp[0])[:, None, None]
    assert not (ar & (ks > k0[None]) & tem[None]).any(), 'air below the rock'
    idx = np.clip(ks - dz, k0[None], shp[0] - 1)
    idx = np.where(ks < k0[None], ks, idx)   # air: unchanged
    idx = np.broadcast_to(idx, shp)
    novo = {v: np.take_along_axis(a, idx, axis=0) for v, a in vol.items()}
    assert np.array_equal(novo['id'] == 0, ar), 'ar mudou'
    for v in ('vel', 'vs', 'rho'):
        for lab in np.unique(vol['id']):
            a = np.unique(vol[v][vol['id'] == lab])
            b = np.unique(novo[v][novo['id'] == lab])
            assert set(b) <= set(a), (v, lab)
    dst = os.path.join(OUT, nome_dz(fino, dz))
    os.makedirs(dst, exist_ok=True)
    for v in VOLS:
        shutil.copy(os.path.join(src, 'model3d_%s.rsf' % v), dst)
        np.ascontiguousarray(novo[v]).tofile(
            os.path.join(dst, 'model3d_%s.rsf@' % v))
    # top of the rock (SConstruct reads topo_L04 as the surface; unchanged by
    # construction). The internal topo_L01..L03 are not copied: they are not
    # read and would be inconsistent with the shift.
    for f in ('topo_L04.rsf', 'topo_L04.rsf@'):
        shutil.copy(os.path.join(src, f), dst)
    info = {}
    if os.path.exists(os.path.join(src, 'crop_info.json')):
        info = json.load(open(os.path.join(src, 'crop_info.json')))
    info['c5'] = dict(fino=fino, dz_m=dz, regra='internal interfaces '
                      'shifted by dz (z downwards); top of the rock fixed')
    fr = {int(l): round(float((novo['id'] == l).mean()), 4)
          for l in np.unique(novo['id'])}
    info['c5']['fracoes_id'] = fr
    json.dump(info, open(os.path.join(dst, 'crop_info.json'), 'w'),
              indent=1)
    if dz == 0:
        for v in VOLS:
            a = md5(os.path.join(src, 'model3d_%s.rsf@' % v))
            b = md5(os.path.join(dst, 'model3d_%s.rsf@' % v))
            assert a == b, 'dz=0 does not reproduce %s' % v
        print('  dz=0: the 4 volumes are byte-identical to the original ✓')
    print('✓ %s  id fractions %s' % (os.path.relpath(dst, RP.ROOT), fr))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fino', required=True)
    ap.add_argument('--dz', default='-35,-10,10,35')
    a = ap.parse_args()
    for dz in (int(x) for x in a.dz.split(',')):
        desloca(a.fino, dz)


if __name__ == '__main__':
    main()
