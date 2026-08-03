#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ab_tau_upscale.py — Stage 4: attenuation upscaling A/B (F8 L25dx25)
============================================================================

A (parity, used in the factorial): tau from the coarse ID (upscaler's
majority vote) -> Qs = alpha*Vs_tabulated per lithology — same recipe
as the 1 m case.
B (voxelwise): Qs = alpha*Vs_COARSE (model3d_vs.rsf volume, masked box
average) voxel by voxel; air (id=0) inert in both.

Runs B in runs/2023_F8__L25dx25_tauvox/ reusing den/ccc/source/
receivers/wavelet from cell A (headers copied; binaries shared) and
compares B vs A and each against the 1 m visco reference.

Output: RESULTS/stage4/data/ab_tau_upscale.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage4/ab_tau_upscale.py"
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
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from multires_analysis import read_rsf, velocity_3c  # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E4 = os.path.join(VE, 'RESULTS', 'stage4')
BIN = os.path.join(VE, 'bin', 'sfewefd3d_visco_vac')
BASE = os.path.join(E3, 'runs', '2023_F8__L25dx25')
RUN = os.path.join(E3, 'runs', '2023_F8__L25dx25_tauvox')
MODELDIR = os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'upscaled',
                        'Model3D_F8', 'L25dx25')
F0, DT, NT = 12.3, 1e-4, 15001


def parse_hdr(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return dict((k, g(k)) for k in ('n1', 'd1', 'o1', 'n2', 'd2', 'o2',
                                    'n3', 'd3', 'o3'))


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


def main():
    os.makedirs(os.path.join(RUN, 'RSFDATA'), exist_ok=True)
    for f in ('den_final.rsf', 'ccc.rsf', 'source.rsf',
              'receivers.rsf', 'wavelet.rsf'):
        shutil.copy(os.path.join(BASE, f), os.path.join(RUN, f))

    # ---- voxelwise tau from the coarse Vs ---------------------------
    hdr = parse_hdr(os.path.join(MODELDIR, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    vs = np.fromfile(os.path.join(MODELDIR, 'model3d_vs.rsf@'),
                     dtype=np.float32).reshape(NZ, NY, NX)
    ids = np.round(np.fromfile(
        os.path.join(MODELDIR, 'model3d_id.rsf@'),
        dtype=np.float32).reshape(NZ, NY, NX)).astype(np.int8)
    cch = parse_hdr(os.path.join(BASE, 'ccc.rsf'))
    o = (cch['o1'], cch['o2'], cch['o3'])
    d = (cch['d1'], cch['d2'], cch['d3'])
    assert (int(cch['n1']), int(cch['n2']),
            int(cch['n3'])) == (NZ, NX, NY), 'dims'
    tso = 1.0 / (2.0 * np.pi * F0)
    alfa = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage1', 'data',
        'calibrate_alpha.json')))['ancora']['alfa']
    rocha = ids > 0
    qs = alfa * vs
    assert float(qs[rocha].min()) > 2.0, 'Qs coarse <= 2 in rock'
    tes = np.full(vs.shape, tso, np.float32)
    tep = np.full(vs.shape, tso, np.float32)
    tes[rocha] = tso * (1.0 + 2.0 / (qs[rocha] - 1.0))
    tep[rocha] = tso * (1.0 + 2.0 / (2.0 * qs[rocha] - 1.0))
    stats = dict(qs_min=round(float(qs[rocha].min()), 2),
                 qs_med=round(float(np.median(qs[rocha])), 2),
                 qs_max=round(float(qs[rocha].max()), 2))
    print('tau voxelwise: Qs rock min/med/max = %(qs_min)s/'
          '%(qs_med)s/%(qs_max)s' % stats)
    tr = lambda a: np.ascontiguousarray(a.transpose(1, 2, 0))
    write_rsf3d('taup', tr(tep), o, d)
    write_rsf3d('taus', tr(tes), o, d)
    write_rsf3d('tauo', tr(np.full(vs.shape, tso, np.float32)), o, d)

    # ---- run B --------------------------------------------------------
    dat = os.path.join(RUN, 'dat_visco_vm1.rsf')
    need = True
    if os.path.exists(dat):
        try:
            need = read_rsf(dat)[0].shape != (NT, 3, 6)
        except ValueError:
            pass
    if need:
        cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
               '%s den=den_final.rsf ccc=ccc.rsf sou=source.rsf '
               'rec=receivers.rsf wfl=wfl_dummy_ab.rsf dabc=y snap=n '
               'verb=n jdata=1 nb=30 nbell=5 ssou=y rhomin=0.01 '
               'vacmode=1 taup=%s/taup.rsf taus=%s/taus.rsf '
               'tauo=%s/tauo.rsf < wavelet.rsf > dat_visco_vm1.rsf'
               % (RUN, RUN, BIN, RUN, RUN, RUN))
        print('running B (visco_vm1 voxelwise tau)...')
        r = subprocess.run(['bash', '-lc', cmd], capture_output=True,
                           text=True)
        if r.returncode != 0:
            sys.exit('solver failed: %s' % r.stderr[-800:])

    # ---- comparison ----------------------------------------------------
    fs = 1.0 / DT
    dA, _ = read_rsf(os.path.join(BASE, 'dat_visco_vm1.rsf'))
    dB, _ = read_rsf(dat)
    sel = [e['nome'] for e in json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data',
        'section_selection.json')))['escolha']['estacoes']]
    fino, _ = read_rsf(os.path.join(E3, 'runs', '2023_F8',
                                    'dat_visco_vm1.rsf'))
    par3g = json.load(open(os.path.join(BASE, 'par3d.json')))
    rows = []
    for i in range(dA.shape[2]):
        vA = velocity_3c(dA, DT, i)
        vB = velocity_3c(dB, DT, i)
        num = float(np.dot(vA[0], vB[0]))
        den = float(np.linalg.norm(vA[0]) * np.linalg.norm(vB[0]))
        rows.append(dict(
            idx=i, dist_m=round(par3g['receptores'][i].get(
                'dist3d_m', -1), 1),
            corr_BA=round(abs(num) / (den + 1e-30), 4),
            ppv_ratio_BA=round(float(np.abs(vB[0]).max()
                                     / (np.abs(vA[0]).max() + 1e-30)),
                               4)))
    out = dict(_comment='A=tau por id-majoritario (paridade 1 m); '
                        'B=tau voxelwise Qs=alfa*Vs_grosso; celula '
                        'F8 L25dx25; corr sem lag (mesma grade).',
               qs_voxel=stats, estacoes=rows,
               corr_BA_min=min(r['corr_BA'] for r in rows),
               ppv_ratio_BA_med=round(float(np.median(
                   [r['ppv_ratio_BA'] for r in rows])), 4))
    print('A/B: corr_BA min %.4f | PPV ratio B/A median %.4f'
          % (out['corr_BA_min'], out['ppv_ratio_BA_med']))
    os.makedirs(os.path.join(E4, 'data'), exist_ok=True)
    pj = os.path.join(E4, 'data', 'ab_tau_upscale.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
