#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
05.prepare_event_3d.py — 3D visco inputs for an arbitrary event
============================================================================

Inputs of the 3-D viscoelastic runs of any event (06.prepare_signature_shot.py
does the same for event 2):
1. den/ccc/source/receivers/wavelet via 4.Elastic_Simulations/batch_1m/SConstruct
   (EVENT=<ev>, MODELDIR from 01.run_baseline_1m.sh, WAV=wav_stf_nt15001);
2. GEOMETRY CHECK against the elastic 1-m run
   (RESULTS/baseline_1m/<run>/geometry_effective.json): source and receivers
   identical (tol 1 cm) — aborts if they diverge;
3. taup/taus/tauo from the crop's model3d_id (same alfa/Qs law as
   the pilot studies).

Outputs: RESULTS/runs/<EVENT>/{den_final,ccc,source,receivers,
        wavelet,taup,taus,tauo}.rsf + par3d.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 7.Viscoelastic_Simulations/05.prepare_event_3d.py --event 1911_F06"

Resolution factorial: --config <cfg> prepares the
COARSE grid as 03.run_multires.sh does: 4.Elastic_Simulations/SConstruct,
MODELDIR=upscaled/<fine>/<cfg>
with PLACE=rock, or D10 = MODELDIR=<fine 1 m> RES=10 (pure decimation,
without PLACE); gate/geometry against
RESULTS/multires/<ev>__<cfg> (E2 = `2__<cfg>`); tau of the COARSE id
via the same alfa*Vs law (D10: fine id decimated [::10]). Run in
RESULTS/runs/<ev>__<cfg>/.
  "python3 7.Viscoelastic_Simulations/05.prepare_event_3d.py --event 2023_F8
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')
from event_inputs import (  # noqa: E402
    CONFIGS, DEV, EVENTOS, F0, KIT, LITO_VS, LOTE, MRES, fine_model_of,
    parse_hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True, choices=sorted(EVENTOS))
    ap.add_argument('--modeldir', default=None,
                    help='overrides the MODELDIR from the map')
    ap.add_argument('--config', default=None, choices=CONFIGS,
                    help='coarse multi-res config (factorial)')
    ap.add_argument('--fine-dir', default=None,
                    help='only with --config D10: directory of a perturbed '
                         'fine model (see 10.shift_interfaces.py)')
    ap.add_argument('--run-name', default=None,
                    help='name of the directory in RESULTS/runs/; omitted = '
                         '<event> or <event>__<config>')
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
        sconstruct = os.path.join(RP.ELASTIC_SIM, 'SConstruct')
        if cfg == 'D10':
            scons_modeldir = (os.path.abspath(a.fine_dir) if a.fine_dir
                              else os.path.join(DEV, fine))
            scons_extra = 'RES=10 NB=30'
        else:
            scons_modeldir = os.path.join(RP.UPSCALED, fine, cfg)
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
    assert not a.fine_dir or cfg == 'D10', '--fine-dir only with --config D10'
    if a.run_name:
        name = a.run_name
    run = os.path.join(RP.VISCO_RUNS, name)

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
        shutil.copy(RP.EVENTS_JSON,
                    os.path.join(runs_dir, 'events.json'))
    for suf in ('', '@'):
        dst = os.path.join(run, 'wav_stf_nt15001.rsf' + suf)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(RP.STF, 'wav_stf_nt15001.rsf' + suf),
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
