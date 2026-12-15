#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
coarse grids with physical positions and a source bell of fixed width
============================================================================

For one reference event per sub-area (2, 1911_F06, 2023_F8, 2023_F5) and
each coarse configuration with push-down (L10dx10, L25dx10, L50dx10,
L25dx25, L50dx50), four variants with the elastic model and the
traction-free surface (elast_vm1):
  push        pushed-down positions and a 5-cell bell (as in the
              resolution factorial): the baseline of the variant;
  fis         source and receivers at the PHYSICAL positions of the 1-m
              grid (fine top + depth), without push-down. With vacmode=1
              the displacement is continuous across the surface, so a
              stencil that touches vacuum still reads the field of the
              neighbouring rock (with vacmode=0 it would read zeros);
  bell50      pushed-down positions, bell with a physical footprint of
              50 m (nbell = 50/dx); at dx=10 it equals push and is not run;
  fis_bell50  both corrections together.
Reading (18.geometry_control.py), against the nominal 1-m run:
  effect of placement on the coarse grid = fis    - push,
  effect of the bell                     = bell50 - push,
  what remains in fis_bell50             = resolution.
The 1-m complement is 11.place_sources_fine.py.

The coarse base is rebuilt from scratch in
RESULTS/runs/<event>__<config>__geobase/; the variants copy its headers.

Usage (container, minutes per run):
  0.Environment/run_madagascar.sh "python3 \
      7.Viscoelastic_Simulations/12.place_sources_coarse.py \
      --event 2023_F8 --roda"
  --configs L25dx25,L50dx50 restricts the list; without --roda it only
  prepares. With --roda, each base first passes the short gate
  (elast_vm0, 3001 steps) against the published coarse trace.
============================================================================
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

import placement as G  # noqa: E402

VARIANTES = ('push', 'fis', 'bell50', 'fis_bell50')


def nbell_fixo(dx):
    return max(1, int(round(G.BELL_FIXO_M / dx)))


def prepara_base(evento, cfg):
    nome = '%s__%s__geobase' % (evento, cfg)
    run = os.path.join(RP.VISCO_RUNS, nome)
    if not os.path.exists(os.path.join(run, 'par3d.json')):
        cmd = [sys.executable,
               os.path.join(RP.VISCO_SIM, '05.prepare_event_3d.py'),
               '--event', evento, '--config', cfg, '--run-name', nome]
        if subprocess.run(cmd, cwd=RP.ROOT).returncode != 0:
            sys.exit('preparation of base %s failed' % nome)
    return run


def variante(evento, cfg, var):
    dx = G.DX_DE[cfg]
    base = prepara_base(evento, cfg)
    par_b = json.load(open(os.path.join(base, 'par3d.json')))
    pos, bell = {'push': ('push', 5), 'fis': ('fis', 5),
                 'bell50': ('push', nbell_fixo(dx)),
                 'fis_bell50': ('fis', nbell_fixo(dx))}[var]
    if var == 'bell50' and bell == 5:
        print('%s %s: bell50 = push at dx=%g (nbell=5), not run'
              % (evento, cfg, dx))
        return None
    if var == 'fis_bell50' and bell == 5:
        print('%s %s: fis_bell50 = fis at dx=%g, not run'
              % (evento, cfg, dx))
        return None
    if pos == 'push':
        fonte = [par_b['fonte'][k] for k in ('x_m', 'y_m', 'z_m')]
        recs = [[r[k] for k in ('x_m', 'y_m', 'z_m')]
                for r in par_b['receptores']]
    else:
        gf = G.geo_fina(evento)
        fonte = G.xyz(gf['source'])
        recs = [G.xyz(r) for r in gf['receivers']]
        assert len(recs) == len(par_b['receptores'])
    den = G.Densidade(os.path.join(base, 'den_final.rsf'))
    diag = dict(fonte_prof_sob_sup_grossa_m=den.profundidade_ar(*fonte),
                fonte_estencil_em_rocha=den.em_rocha(*fonte),
                receptores=[dict(prof_sob_sup_grossa_m=den.profundidade_ar(*r),
                                 estencil_em_rocha=den.em_rocha(*r))
                            for r in recs])
    nome = '%s__%s__geo_%s' % (evento, cfg, var)
    run = os.path.join(RP.VISCO_RUNS, nome)
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    G.copia_cabecalhos(base, run)
    G.escreve_pontos(run, fonte, recs)
    par = dict(par_b)
    par['nbell'] = bell
    par['fonte'] = dict(x_m=fonte[0], y_m=fonte[1], z_m=fonte[2])
    par['receptores'] = [dict(tipo='estacao', idx=i, x_m=r[0], y_m=r[1],
                              z_m=r[2]) for i, r in enumerate(recs)]
    par['geo'] = dict(campanha='C4', tipo='grossa', variante=var,
                      posicao=pos, nbell=bell, pegada_sino_m=bell * dx,
                      base_run=os.path.basename(base), **diag)
    G.salva_par3d(run, par)
    fora = sum(not r['estencil_em_rocha'] for r in diag['receptores'])
    print('%s: nbell=%d (%g m), position %s; stencil touching vacuum: '
          'source %s, %d of %d receivers'
          % (nome, bell, bell * dx, pos,
             'no' if diag['fonte_estencil_em_rocha'] else 'YES',
             fora, len(recs)))
    return nome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True, choices=sorted(G.PREP.EVENTOS))
    ap.add_argument('--configs', default=','.join(G.CONFIGS_GEO))
    ap.add_argument('--variantes', default=','.join(VARIANTES))
    ap.add_argument('--roda', action='store_true',
                    help='runs elast_vm1 for each prepared variant')
    a = ap.parse_args()
    nomes = []
    for cfg in a.configs.split(','):
        for var in a.variantes.split(','):
            n = variante(a.event, cfg, var)
            if n:
                nomes.append(n)
    if a.roda:
        # gate: the rebuilt base reproduces the published trace of the coarse
        # grid (short elast_vm0, corr >= 0.999)
        for cfg in a.configs.split(','):
            nb = '%s__%s__geobase' % (a.event, cfg)
            cmd = [sys.executable,
                   os.path.join(RP.VISCO_SIM, '07.run_event_3d.py'),
                   '--event', a.event, '--run-name', nb, '--runs', 'gate']
            if subprocess.run(cmd, cwd=RP.ROOT).returncode != 0:
                sys.exit('gate of base %s failed' % nb)
        for n in nomes:
            cmd = [sys.executable,
                   os.path.join(RP.VISCO_SIM, '07.run_event_3d.py'),
                   '--event', a.event, '--run-name', n,
                   '--runs', 'elast_vm1']
            if subprocess.run(cmd, cwd=RP.ROOT).returncode != 0:
                sys.exit('run %s failed' % n)


if __name__ == '__main__':
    main()
