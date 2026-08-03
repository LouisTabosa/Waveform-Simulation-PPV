#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ab_alpha_half.py — Stage 4 (round 2, V2): robustness to α/2, tested
============================================================================

Re-runs cell C (F8, L25/dx25) visco_vm1 with α/2 (CFS estimator
envelope: factor 0.50) — tau by id-majority, same recipe — and
compares against the full-α cell: field corr (frozen chain),
Spearman PPV vs field (6 stations), and PPV far/near ratio.
Converts the "would leave every ordering intact" claim into a number.

Output: RESULTS/stage4/data/ab_alpha_half.json
Usage: 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage4/ab_alpha_half.py"
============================================================================
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, os.path.join(VE, 'stage3'))
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from stage0_futterman_loao import band_filter          # noqa: E402
from stf_transfer import load_field, corr_frozen       # noqa: E402
from analyze_f8_3d import read_rsf, on_field           # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E4 = os.path.join(VE, 'RESULTS', 'stage4')
BIN = os.path.join(VE, 'bin', 'sfewefd3d_visco_vac')
BASE = os.path.join(E3, 'runs', '2023_F8__L25dx25')
RUN = os.path.join(E3, 'runs', '2023_F8__L25dx25_alfa05')
MODELDIR = os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'upscaled',
                        'Model3D_F8', 'L25dx25')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
F0, DT, NT = 12.3, 1e-4, 15001
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}
FATOR = 0.5


def parse_hdr(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return dict((k, g(k)) for k in ('n1', 'd1', 'o1', 'n2', 'd2',
                                    'o2', 'n3', 'd3', 'o3'))


def write_rsf3d(name, arr_yxz, o, d):
    binp = os.path.join(RUN, 'RSFDATA', name + '.rsf@')
    arr_yxz.astype('<f4').tofile(binp)
    ny, nx, nz = arr_yxz.shape
    with open(os.path.join(RUN, name + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=%d\nd1=%g\no1=%g\n' % (nz, d[0], o[0]))
        f.write('n2=%d\nd2=%g\no2=%g\n' % (nx, d[1], o[1]))
        f.write('n3=%d\nd3=%g\no3=%g\n' % (ny, d[2], o[2]))


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    os.makedirs(os.path.join(RUN, 'RSFDATA'), exist_ok=True)
    for f in ('den_final.rsf', 'ccc.rsf', 'source.rsf',
              'receivers.rsf', 'wavelet.rsf'):
        shutil.copy(os.path.join(BASE, f), os.path.join(RUN, f))
    hdr = parse_hdr(os.path.join(MODELDIR, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    ids = np.round(np.fromfile(
        os.path.join(MODELDIR, 'model3d_id.rsf@'),
        dtype=np.float32).reshape(NZ, NY, NX)).astype(np.int8)
    cch = parse_hdr(os.path.join(BASE, 'ccc.rsf'))
    o = (cch['o1'], cch['o2'], cch['o3'])
    d = (cch['d1'], cch['d2'], cch['d3'])
    tso = 1.0 / (2.0 * np.pi * F0)
    alfa = FATOR * json.load(open(os.path.join(
        VE, 'RESULTS', 'stage1', 'data',
        'calibrate_alpha.json')))['ancora']['alfa']
    tep = np.full(ids.shape, tso, np.float32)
    tes = np.full(ids.shape, tso, np.float32)
    for lito, vs in LITO_VS.items():
        qs = alfa * vs
        m = ids == lito
        tes[m] = tso * (1.0 + 2.0 / (qs - 1.0))
        tep[m] = tso * (1.0 + 2.0 / (2.0 * qs - 1.0))
    tr = lambda a: np.ascontiguousarray(a.transpose(1, 2, 0))
    write_rsf3d('taup', tr(tep), o, d)
    write_rsf3d('taus', tr(tes), o, d)
    write_rsf3d('tauo', tr(np.full(ids.shape, tso, np.float32)), o, d)

    dat = os.path.join(RUN, 'dat_visco_vm1.rsf')
    need = True
    if os.path.exists(dat):
        try:
            need = read_rsf(dat).shape != (NT, 3, 6)
        except ValueError:
            pass
    if need:
        cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
               '%s den=den_final.rsf ccc=ccc.rsf sou=source.rsf '
               'rec=receivers.rsf wfl=wfl_dummy_a5.rsf dabc=y snap=n '
               'verb=n jdata=1 nb=30 nbell=5 ssou=y rhomin=0.01 '
               'vacmode=1 taup=%s/taup.rsf taus=%s/taus.rsf '
               'tauo=%s/tauo.rsf < wavelet.rsf > dat_visco_vm1.rsf'
               % (RUN, RUN, BIN, RUN, RUN, RUN))
        print('running visco_vm1 with alfa/2...')
        r = subprocess.run(['bash', '-lc', cmd], capture_output=True,
                           text=True)
        if r.returncode != 0:
            sys.exit('solver failed: %s' % r.stderr[-800:])

    # comparison: full-alfa cell vs alfa/2, both vs field
    evj = json.load(open(EVJSON))
    campo = load_field('2023_F8', evj)
    par3 = json.load(open(os.path.join(BASE, 'par3d.json')))
    dA = read_rsf(os.path.join(BASE, 'dat_visco_vm1.rsf'))
    dH = read_rsf(dat)
    fs = 1.0 / DT
    t3 = np.arange(NT) * DT
    rows, ppv_f = [], []
    ppv = {'full': [], 'meio': []}
    for j, r in enumerate(par3['receptores']):
        fd = next((f for f in campo.values()
                   if abs(r['x_m'] - f['xm']) < 1.0
                   and abs(r['y_m'] - f['ym']) < 1.0), None)
        if fd is None:
            continue
        row = dict(dist_m=round(r.get('dist3d_m', -1), 1))
        ppv_f.append(float(np.abs(fd['V']).max()))
        for tag, dd in (('full', dA), ('meio', dH)):
            v = band_filter(-np.gradient(dd[:, 0, j], DT), fs)
            xf, xs, fs2 = on_field(v, t3, fd)
            row['corr_' + tag] = round(corr_frozen(xf, xs, fs2), 3)
            ppv[tag].append(float(np.abs(v).max()))
        rows.append(row)
    far = max(range(len(rows)), key=lambda k: rows[k]['dist_m'])
    near = min(range(len(rows)), key=lambda k: rows[k]['dist_m'])
    out = dict(
        fator_alfa=FATOR, estacoes=rows,
        corr_campo_med=dict(
            full=round(float(np.median([r['corr_full']
                                        for r in rows])), 3),
            meio=round(float(np.median([r['corr_meio']
                                        for r in rows])), 3)),
        spearman=dict(full=round(spearman(ppv_f, ppv['full']), 3),
                      meio=round(spearman(ppv_f, ppv['meio']), 3)),
        dex_far_near=dict(
            full=round(float(np.log10((ppv['full'][far]
                                       / ppv['full'][near])
                                      / (ppv_f[far] / ppv_f[near]))),
                       3),
            meio=round(float(np.log10((ppv['meio'][far]
                                       / ppv['meio'][near])
                                      / (ppv_f[far] / ppv_f[near]))),
                       3)))
    print('alfa/2 vs alfa: corr field med %.3f vs %.3f | Spearman '
          '%.3f vs %.3f | dex far/near vs field %+.3f vs %+.3f'
          % (out['corr_campo_med']['meio'],
             out['corr_campo_med']['full'], out['spearman']['meio'],
             out['spearman']['full'], out['dex_far_near']['meio'],
             out['dex_far_near']['full']))
    os.makedirs(os.path.join(E4, 'data'), exist_ok=True)
    pj = os.path.join(E4, 'data', 'ab_alpha_half.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
