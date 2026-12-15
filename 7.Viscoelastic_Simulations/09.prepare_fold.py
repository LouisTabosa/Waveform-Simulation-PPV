#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
viscoelastic run of one LOAO fold, from the base run of the event
============================================================================

The base run RESULTS/runs/<event>/ is prepared by 05.prepare_event_3d.py
with the global alpha and F0. This script creates
RESULTS/runs/<event>__fold_<K>/ with:
  - the headers den_final, ccc, source, receivers and wavelet of the base,
    unchanged (they point to the binaries of the base, so the ~6 GB of
    ccc are not duplicated);
  - its OWN taup/taus/tauo, from the alpha and F0 of the fold
    (calibrate_alpha_per_fold.json);
  - the par3d.json of the base with alfa, f0_hz and tauo_s of the fold and
    the provenance (fold, base, sha256 of the calibration).
Geometry, elastic model, source and receivers are by construction those
of the base run: only the three relaxation-time files differ.

The formula tau(Q, F0) repeats that of 05.prepare_event_3d.py. The gate
checks the copy:
  --fold publicado   uses the global alpha and F0, writes to
                     RESULTS/runs/<event>__fold_publicado/ and ABORTS
                     unless the three tau binaries are byte-identical to
                     those of the base.

--config D10|L25dx25: the same for the coarse runs. The base becomes
RESULTS/runs/<event>__<config> and the output
RESULTS/runs/<event>__<config>__fold_<K>; tau comes from the coarse unit
ids exactly as in 05.prepare_event_3d.py --config.

Usage (container, 1 m):
  0.Environment/run_madagascar.sh "python3 \
      7.Viscoelastic_Simulations/09.prepare_fold.py \
      --event 1911_F05 --fold sem_B"
and then
  0.Environment/run_madagascar.sh "python3 \
      7.Viscoelastic_Simulations/07.run_event_3d.py \
      --event 1911_F05 --run-name 1911_F05__fold_sem_B --runs visco_vm1"
============================================================================
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

import event_inputs as PREP  # noqa: E402

CAL_PUB = os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')
CAL_LOAO = os.path.join(RP.VISCO_DATA, 'calibrate_alpha_per_fold.json')
COPIAR = ('den_final', 'ccc', 'source', 'receivers', 'wavelet')
CONFIGS = ('D10', 'L25dx25')
FOLDS = ('sem_B', 'sem_C', 'sem_D', 'BD', 'publicado')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def ultimo_in(hdr):
    """last in= of the header (same rule as read_rsf)."""
    return re.findall(r'in="([^"]+)"',
                      open(hdr, errors='ignore').read())[-1]


def binario_de(hdr):
    b = ultimo_in(hdr)
    if not os.path.isabs(b):
        b = os.path.join(os.path.dirname(os.path.abspath(hdr)), b)
    return b


def parametros(fold):
    if fold == 'publicado':
        alfa = json.load(open(CAL_PUB))['ancora']['alfa']
        return alfa, PREP.F0, dict(arquivo=CAL_PUB, sha256=sha256(CAL_PUB))
    j = json.load(open(CAL_LOAO))['folds'][fold]
    return j['alfa'], j['f0_hz'], dict(arquivo=CAL_LOAO,
                                       sha256=sha256(CAL_LOAO),
                                       treino=j['treino'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True, choices=sorted(PREP.EVENTOS))
    ap.add_argument('--fold', required=True, choices=FOLDS)
    ap.add_argument('--config', default=None, choices=CONFIGS,
                    help='coarse run (omitted = 1 m)')
    ap.add_argument('--base-run', default=None,
                    help='base directory in RESULTS/runs/ (test of a base '
                         'rebuilt with --run-name); omitted = default')
    a = ap.parse_args()
    cfg = a.config

    if a.base_run:
        base_nome = a.base_run
    elif cfg:
        base_nome = '%s__%s' % (a.event, cfg)
    else:
        base_nome = a.event
    base = os.path.join(RP.VISCO_RUNS, base_nome)
    par_b = json.load(open(os.path.join(base, 'par3d.json')))
    if par_b.get('config') != cfg:
        sys.exit('ABORT: base has config=%s, requested config=%s'
                 % (par_b.get('config'), cfg))
    for nome in COPIAR + ('taup', 'taus', 'tauo'):
        b = binario_de(os.path.join(base, nome + '.rsf'))
        if not os.path.exists(b):
            sys.exit('ABORT: base without the binary %s (run '
                     '05.prepare_event_3d.py first)' % b)

    alfa, f0, origem = parametros(a.fold)
    nome_run = '%s__fold_%s' % (base_nome, a.fold)
    run = os.path.join(RP.VISCO_RUNS, nome_run)
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)

    # ---- headers of the base, unchanged (absolute binaries of the base)
    for nome in COPIAR:
        src = os.path.join(base, nome + '.rsf')
        if not os.path.isabs(ultimo_in(src)):
            sys.exit('ABORT: %s has a relative in=' % src)
        shutil.copyfile(src, os.path.join(run, nome + '.rsf'))

    # ---- unit ids of the model (as read by 05.prepare_event_3d.py)
    _, modeldir = PREP.EVENTOS[a.event]
    if cfg == 'D10':
        modeldir = os.path.join(PREP.DEV, PREP.fine_model_of(a.event))
    elif cfg:
        modeldir = os.path.join(PREP.DEV, 'upscaled', PREP.fine_model_of(a.event), cfg)
    if cfg and os.path.basename(modeldir) != par_b['modeldir']:
        sys.exit('ABORT: model of tau (%s) differs from that of the base (%s)'
                 % (os.path.basename(modeldir), par_b['modeldir']))
    hdr = PREP.parse_hdr(os.path.join(modeldir, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    cch = PREP.parse_hdr(os.path.join(run, 'ccc.rsf'))
    o = (cch['o1'], cch['o2'], cch['o3'])
    d = (cch['d1'], cch['d2'], cch['d3'])
    idr = np.fromfile(os.path.join(modeldir, 'model3d_id.rsf@'),
                      dtype=np.float32)
    id3 = idr.reshape(NZ, NY, NX)
    if cfg == 'D10':
        id3 = id3[::10, ::10, ::10]   # = 05.prepare_event_3d.py --config D10
    nz_e, ny_e, nx_e = id3.shape
    assert (int(cch['n1']), int(cch['n2']),
            int(cch['n3'])) == (nz_e, nx_e, ny_e), 'dims ccc x model'
    ids = np.round(np.ascontiguousarray(
        id3.transpose(1, 2, 0))).astype(np.int8)

    def write_rsf3d(name, arr_yxz):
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

    # ---- tau: SAME formula as 05.prepare_event_3d.py
    tso = 1.0 / (2.0 * np.pi * f0)
    tep = np.full(ids.shape, tso, np.float32)
    tes = np.full(ids.shape, tso, np.float32)
    for lito, vs in PREP.LITO_VS.items():
        qs = alfa * vs
        m = ids == lito
        tes[m] = tso * (1.0 + 2.0 / (qs - 1.0))
        tep[m] = tso * (1.0 + 2.0 / (2.0 * qs - 1.0))
    write_rsf3d('taup', tep)
    write_rsf3d('taus', tes)
    write_rsf3d('tauo', np.full(ids.shape, tso, np.float32))

    par = dict(par_b)
    par.update(alfa=alfa, f0_hz=f0, tauo_s=tso)
    par['fold'] = dict(nome=a.fold, base_run=base_nome, calibracao=origem,
                       Qs={lito: round(alfa * vs, 3) for lito, vs
                           in PREP.LITO_VS.items()})
    with open(os.path.join(run, 'par3d.json'), 'w') as f:
        json.dump(par, f, indent=2, ensure_ascii=False)
    print('%s: alfa=%.6e F0=%.3f Hz tauo=%.6e s -> %s'
          % (a.fold, alfa, f0, tso, nome_run))

    # ---- gate: the fold "publicado" must reproduce the tau of the base
    if a.fold == 'publicado':
        ok = True
        for nome in ('taup', 'taus', 'tauo'):
            hb = sha256(binario_de(os.path.join(base, nome + '.rsf')))
            hn = sha256(binario_de(os.path.join(run, nome + '.rsf')))
            igual = hb == hn
            ok &= igual
            print('  %s: base %s | fold %s -> %s'
                  % (nome, hb[:12], hn[:12],
                     'IDÊNTICO' if igual else 'DIFERE'))
        for k in ('alfa', 'f0_hz', 'tauo_s'):
            if par_b[k] != par[k]:
                ok = False
                print('  par3d.%s differs: %r vs %r' % (k, par_b[k], par[k]))
        if not ok:
            sys.exit('ABORT: the published tau does not reproduce the base')
        print('GATE OK: the published tau is byte-identical to the base')


if __name__ == '__main__':
    main()
