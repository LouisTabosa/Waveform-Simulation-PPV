#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
06.prepare_signature_shot.py — inputs for the E2 3D visco run (STF anchor)
============================================================================

Inputs of the 3-D viscoelastic runs of event '2' (signature shot,
153 kg, Model3D crop 561x201x323):
1. den/ccc/source/receivers/wavelet via 4.Elastic_Simulations/batch_1m/SConstruct
   (EVENT=2, MODELDIR=2.Build_Models/RESULTS/Model3D, WAV=wav_stf_nt15001);
2. GEOMETRY CHECK against the elastic 1-m run
   (RESULTS/baseline_1m/2/geometry_effective.json): source and 7
   receivers identical (tol 1 cm) — aborts if they diverge;
3. taup/taus/tauo from model3d_id (same alfa/Qs law as the pilot studies).

Outputs: RESULTS/runs/2/{den_final,ccc,source,receivers,
        wavelet,taup,taus,tauo}.rsf + par3d.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 7.Viscoelastic_Simulations/06.prepare_signature_shot.py"
============================================================================
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

KIT = os.path.join(RP.ELASTIC_SIM, 'batch_1m')
MODELDIR = os.path.join(RP.MODELS, 'Model3D')
GEO_ART = os.path.join(RP.BASELINE_1M, '2', 'geometry_effective.json')
RUN = os.path.join(RP.VISCO_RUNS, '2')

EVENT = '2'
F0 = 12.3
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}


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
        f.write('n1=%d\nd1=%g\no1=%g\nlabel1="Z"\nunit1="km"\n'
                % (nz, d[0], o[0]))
        f.write('n2=%d\nd2=%g\no2=%g\nlabel2="X"\nunit2="km"\n'
                % (nx, d[1], o[1]))
        f.write('n3=%d\nd3=%g\no3=%g\nlabel3="Y"\nunit3="km"\n'
                % (ny, d[2], o[2]))


def main():
    os.makedirs(os.path.join(RUN, 'RSFDATA'), exist_ok=True)
    runs_dir = RP.VISCO_RUNS
    if not os.path.exists(os.path.join(runs_dir, 'events.json')):
        shutil.copy(RP.EVENTS_JSON,
                    os.path.join(runs_dir, 'events.json'))
    for suf in ('', '@'):
        dst = os.path.join(RUN, 'wav_stf_nt15001.rsf' + suf)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(RP.STF, 'wav_stf_nt15001.rsf' + suf),
                        dst)
    wl = os.path.join(RUN, 'wav_stf_nt15001.rsf')
    wtxt = re.sub(r'in="[^"]*"', 'in="%s@"' % wl, open(wl).read())
    open(wl, 'w').write(wtxt)

    alvos = ['den_final.rsf', 'ccc.rsf', 'source.rsf',
             'receivers.rsf', 'wavelet.rsf']
    if any(not os.path.exists(os.path.join(RUN, a)) for a in alvos):
        cmd = ('cd %s && scons -f %s EVENT=%s WAV=wav_stf_nt15001.rsf '
               'DT=0.0001 NT=15001 JSNAP=5000 MODELDIR=%s %s'
               % (RUN, os.path.join(KIT, 'SConstruct'), EVENT,
                  MODELDIR, ' '.join(alvos)))
        print('scons (batch_1m/SConstruct): EVENT=2, MODELDIR=Model3D')
        if subprocess.run(['bash', '-lc', cmd]).returncode != 0:
            sys.exit('scons failed')
    else:
        print('scons targets already exist — skipping')

    # ---- geometry check vs paper -------------------------------------
    g_new = json.load(open(os.path.join(RUN,
                                        'geometry_effective.json')))
    g_art = json.load(open(GEO_ART))
    s_n, s_a = g_new['source'], g_art['source']
    ok = all(abs(s_n[k] - s_a[k]) < 0.011 for k in ('x_m', 'y_m',
                                                    'z_m'))
    assert len(g_new['receivers']) == len(g_art['receivers']), \
        'number of receivers differs'
    for rn, ra in zip(g_new['receivers'], g_art['receivers']):
        ok &= all(abs(rn[k] - ra[k]) < 0.011
                  for k in ('x_m', 'y_m', 'z_m'))
    if not ok:
        sys.exit("GEOMETRY DIVERGES from the paper's 2 — aborting")
    print("geometry ✓ identical to the paper's 2 (source + %d rec)"
          % len(g_art['receivers']))

    # ---- tau ---------------------------------------------------------
    hdr = parse_hdr(os.path.join(MODELDIR, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    cch = parse_hdr(os.path.join(RUN, 'ccc.rsf'))
    o = (cch['o1'], cch['o2'], cch['o3'])
    d = (cch['d1'], cch['d2'], cch['d3'])
    assert (int(cch['n1']), int(cch['n2']),
            int(cch['n3'])) == (NZ, NX, NY), 'dims ccc vs model'
    idr = np.fromfile(os.path.join(MODELDIR, 'model3d_id.rsf@'),
                      dtype=np.float32)
    ids = np.round(np.ascontiguousarray(
        idr.reshape(NZ, NY, NX).transpose(1, 2, 0))).astype(np.int8)
    tso = 1.0 / (2.0 * np.pi * F0)
    alfa = json.load(open(os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')))['ancora']['alfa']
    tep = np.full(ids.shape, tso, np.float32)
    tes = np.full(ids.shape, tso, np.float32)
    for lito, vs in LITO_VS.items():
        qs = alfa * vs
        m = ids == lito
        tes[m] = tso * (1.0 + 2.0 / (qs - 1.0))
        tep[m] = tso * (1.0 + 2.0 / (2.0 * qs - 1.0))
    write_rsf3d('taup', tep, o, d)
    write_rsf3d('taus', tes, o, d)
    write_rsf3d('tauo', np.full(ids.shape, tso, np.float32), o, d)
    print('tau ✓ (id fractions: %s)'
          % {int(k): round(float((ids == k).mean()), 3)
             for k in (0, 1, 2, 3, 4)})

    par3 = dict(evento=EVENT, run_artigo='2', alfa=alfa,
                f0_hz=F0, tauo_s=tso, dt_s=1e-4, nt=15001, nb=30,
                nbell=5, rhomin=0.01, fonte=s_n,
                receptores=[dict(tipo='estacao', **r)
                            for r in g_new['receivers']])
    with open(os.path.join(RUN, 'par3d.json'), 'w') as f:
        json.dump(par3, f, indent=2, ensure_ascii=False)
    print('✓ par3d.json (%d receivers)' % len(g_new['receivers']))


if __name__ == '__main__':
    # --run-name: another directory in RESULTS/runs/
    if '--run-name' in sys.argv:
        RUN = os.path.join(RP.VISCO_RUNS, sys.argv[sys.argv.index('--run-name') + 1])
    main()
