#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
prepare_event_3d.py — Stage 3c: 3D visco inputs for an arbitrary event
============================================================================

Generalization of prepare_e2_3d for any batch event (e.g. the
anchors 1911_F06, area B, and 2023_F5, area D):
1. den/ccc/source/receivers/wavelet via the kit's OWN scons
   (EVENT=<ev>, MODELDIR from run_batch.sh, WAV=wav_stf_nt15001);
2. GEOMETRY CHECK against the paper's run
   (RESULTS/baseline_1m/<run>/geometry_effective.json): source and receivers
   identical (tol 1 cm) — aborts if they diverge;
3. taup/taus/tauo from the crop's model3d_id (same alfa/Qs law as
   Stages 1-3).

Outputs: RESULTS/stage3/runs/<EVENT>/{den_final,ccc,source,receivers,
        wavelet,taup,taus,tauo}.rsf + par3d.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/prepare_event_3d.py --event 1911_F06"

Window factorial (stage 4): --config <cfg> prepares the
COARSE grid mirroring run_multires.sh — 4.Simulations's SConstruct
(the kit's is older than PLACE/RES), MODELDIR=upscaled/<fine>/<cfg>
with PLACE=rock, or D10 = MODELDIR=<fine 1 m> RES=10 (pure decimation,
NO PLACE — legacy semantics of the paper); gate/geometry against
RESULTS/multires/<ev>__<cfg> (E2 = `2__<cfg>`); tau of the COARSE id
via the same alfa*Vs law (D10: fine id decimated [::10]). Run in
RESULTS/stage3/runs/<ev>__<cfg>/.
  "python3 6.Viscoelastic_Analysis/stage3/prepare_event_3d.py --event 2023_F8
   --config L25dx25"
============================================================================
"""
import argparse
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
KIT = os.path.join(PROJ, '4.Simulations', 'batch_1m')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
E3 = os.path.join(VE, 'RESULTS', 'stage3')

F0 = 12.3
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}

# the built models now live under RESULTS/ of the model folder
DEV = os.path.join(PROJ, '2.Build_Models', 'RESULTS')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
CONFIGS = ('L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10',
           'D10')


def fine_model_of(event):
    """name of the 1 m fine model (model_of from run_multires.sh)."""
    if event == '2':
        return 'Model3D'
    if event.startswith('1911_'):
        return 'Model3D_1911'
    return 'Model3D_F' + event.split('F')[-1]

# event -> (name of the paper's run in RESULTS/baseline_1m, MODELDIR)
# mirror of RUNS= from the kit's run_batch.sh
EVENTOS = {
    '2':        ('2', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D')),
    '1911_F05': ('1911_F05', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '1911_F06': ('1911_F06', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '1911_F07': ('1911_F07', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '1911_F08': ('1911_F08', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '1911_F09': ('1911_F09', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '1911_F10': ('1911_F10', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_1911')),
    '2023_F1':  ('2023_F1', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F1')),
    '2023_F2':  ('2023_F2', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F2')),
    '2023_F3':  ('2023_F3', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F3')),
    '2023_F4':  ('2023_F4', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F4')),
    '2023_F5':  ('2023_F5', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F5')),
    '2023_F6':  ('2023_F6', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F6')),
    '2023_F8':  ('2023_F8', os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'Model3D_F8')),
}


def parse_hdr(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return dict((k, g(k)) for k in ('n1', 'd1', 'o1', 'n2', 'd2', 'o2',
                                    'n3', 'd3', 'o3'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True, choices=sorted(EVENTOS))
    ap.add_argument('--modeldir', default=None,
                    help='overrides the MODELDIR from the map')
    ap.add_argument('--config', default=None, choices=CONFIGS,
                    help='coarse multi-res config (factorial)')
    a = ap.parse_args()
    event = a.event
    cfg = a.config
    run_art, modeldir = EVENTOS[event]
    if a.modeldir:
        modeldir = os.path.abspath(a.modeldir)
    if cfg:
        fine = fine_model_of(event)
        name = '%s__%s' % (event, cfg)
        ref_dir = os.path.join(MRES, name)
        assert os.path.isdir(ref_dir), 'no reference: %s' % ref_dir
        geo_art = os.path.join(ref_dir, 'geometry_effective.json')
        recmodel = os.path.join(ref_dir, 'rec_model.rsf')
        sconstruct = os.path.join(PROJ, '4.Simulations', 'SConstruct')
        if cfg == 'D10':
            scons_modeldir = os.path.join(DEV, fine)
            scons_extra = 'RES=10 NB=30'
        else:
            scons_modeldir = os.path.join(PROJ, '2.Build_Models', 'RESULTS', 'upscaled', fine,
                                          cfg)
            scons_extra = 'PLACE=rock NB=30'
        tau_modeldir = scons_modeldir
    else:
        name = event
        geo_art = os.path.join(LOTE, run_art,
                               'geometry_effective.json')
        recmodel = os.path.join(LOTE, run_art, 'rec_model.rsf')
        sconstruct = os.path.join(KIT, 'SConstruct')
        scons_modeldir = tau_modeldir = modeldir
        scons_extra = ''
    run = os.path.join(E3, 'runs', name)

    def write_rsf3d(name, arr_yxz, o, d):
        binp = os.path.join(run, 'RSFDATA', name + '.rsf@')
        arr_yxz.astype('<f4').tofile(binp)
        ny, nx, nz = arr_yxz.shape
        with open(os.path.join(run, name + '.rsf'), 'w') as f:
            f.write('in="%s"\n' % binp)
            f.write('data_format="native_float"\nesize=4\n'
                    'type="float"\n')
            f.write('n1=%d\nd1=%g\no1=%g\nlabel1="Z"\nunit1="km"\n'
                    % (nz, d[0], o[0]))
            f.write('n2=%d\nd2=%g\no2=%g\nlabel2="X"\nunit2="km"\n'
                    % (nx, d[1], o[1]))
            f.write('n3=%d\nd3=%g\no3=%g\nlabel3="Y"\nunit3="km"\n'
                    % (ny, d[2], o[2]))

    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    runs_dir = os.path.dirname(run)
    if not os.path.exists(os.path.join(runs_dir, 'events.json')):
        shutil.copy(os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json'),
                    os.path.join(runs_dir, 'events.json'))
    for suf in ('', '@'):
        dst = os.path.join(run, 'wav_stf_nt15001.rsf' + suf)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(KIT, 'wav_stf_nt15001.rsf' + suf),
                        dst)
    wl = os.path.join(run, 'wav_stf_nt15001.rsf')
    wtxt = re.sub(r'in="[^"]*"', 'in="%s@"' % wl, open(wl).read())
    open(wl, 'w').write(wtxt)

    alvos = ['den_final.rsf', 'ccc.rsf', 'source.rsf',
             'receivers.rsf', 'wavelet.rsf']
    if any(not os.path.exists(os.path.join(run, a_)) for a_ in alvos):
        cmd = ('cd %s && scons -f %s EVENT=%s WAV=wav_stf_nt15001.rsf '
               'DT=0.0001 NT=15001 JSNAP=5000 MODELDIR=%s %s%s'
               % (run, sconstruct, event, scons_modeldir,
                  (scons_extra + ' ') if scons_extra else '',
                  ' '.join(alvos)))
        print('scons: EVENT=%s, MODELDIR=%s %s'
              % (event, os.path.basename(scons_modeldir), scons_extra))
        if subprocess.run(['bash', '-lc', cmd]).returncode != 0:
            sys.exit('scons failed')
    else:
        print('scons targets already exist — skipping')

    # ---- geometry check vs paper -------------------------------------
    g_new = json.load(open(os.path.join(run,
                                        'geometry_effective.json')))
    g_art = json.load(open(geo_art))
    s_n, s_a = g_new['source'], g_art['source']
    ok = all(abs(s_n[k] - s_a[k]) < 0.011 for k in ('x_m', 'y_m',
                                                    'z_m'))
    assert len(g_new['receivers']) == len(g_art['receivers']), \
        'number of receivers differs'
    for rn, ra in zip(g_new['receivers'], g_art['receivers']):
        ok &= all(abs(rn[k] - ra[k]) < 0.011
                  for k in ('x_m', 'y_m', 'z_m'))
    if not ok:
        sys.exit("GEOMETRY DIVERGES from the paper's %s — aborting"
                 % run_art)
    print("geometry ✓ identical to the paper's %s (source + %d rec)"
          % (run_art, len(g_art['receivers'])))

    # ---- tau ---------------------------------------------------------
    hdr = parse_hdr(os.path.join(tau_modeldir, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    cch = parse_hdr(os.path.join(run, 'ccc.rsf'))
    o = (cch['o1'], cch['o2'], cch['o3'])
    d = (cch['d1'], cch['d2'], cch['d3'])
    idr = np.fromfile(os.path.join(tau_modeldir, 'model3d_id.rsf@'),
                      dtype=np.float32)
    id3 = idr.reshape(NZ, NY, NX)
    if cfg == 'D10':
        id3 = id3[::10, ::10, ::10]   # = sfwindow j1=j2=j3=10 (f=0)
    nz_e, ny_e, nx_e = id3.shape
    assert (int(cch['n1']), int(cch['n2']),
            int(cch['n3'])) == (nz_e, nx_e, ny_e), 'dims ccc vs model'
    ids = np.round(np.ascontiguousarray(
        id3.transpose(1, 2, 0))).astype(np.int8)
    tso = 1.0 / (2.0 * np.pi * F0)
    alfa = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage1', 'data',
        'calibrate_alpha.json')))['ancora']['alfa']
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

    par3 = dict(evento=event, run_artigo=run_art, config=cfg,
                recmodel=recmodel, dx_m=round(d[0] * 1000.0, 3),
                modeldir=os.path.basename(scons_modeldir), alfa=alfa,
                f0_hz=F0, tauo_s=tso, dt_s=1e-4, nt=15001, nb=30,
                nbell=5, rhomin=0.01, fonte=s_n,
                receptores=[dict(tipo='estacao', **r)
                            for r in g_new['receivers']])
    with open(os.path.join(run, 'par3d.json'), 'w') as f:
        json.dump(par3, f, indent=2, ensure_ascii=False)
    print('✓ par3d.json (%d receivers)' % len(g_new['receivers']))


if __name__ == '__main__':
    main()
