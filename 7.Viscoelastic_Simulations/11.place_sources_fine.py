#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
1-m run with the source and receiver positions of the coarse grids
============================================================================

Isolates the effect of PLACEMENT in the coarsening: the 1-m model and the
physics are those of the base run; only source and receivers move to
where the coarse grids put them (pushed down until the trilinear stencil
is in rock: median 5, 12.5 and 25 m at dx = 10, 25 and 50 m).

The configurations of an event are grouped by the position of the coarse
SOURCE (the source is only pushed down at dx = 25 and 50 m):
  s0   source at its nominal position; receivers of every configuration
       without source push-down (the three with dx=10) in one run;
  s12  source pushed down 12.5 m (L25dx25);
  s25  source pushed down 25 m (L50dx50);
  <g>b the configuration of group <g> whose coarse source has another
       elevation (event 2: L25dx25, 5 m above that of dx=10), on its own.
Each group is ONE run (receivers are cheap). par3d.json keeps, for each
receiver, its configuration and station of origin.

On the 1-m grid the coarse position may fall in air (the coarse surface
does not coincide with the fine one): the point moves down in steps of
0.5 m until the stencil is in rock, and the extra shift is recorded.

Creates RESULTS/runs/<base>__geo_<group>/ with the headers of the base and
its own source and receivers. Run it afterwards with the elastic model
and the traction-free surface:
  07.run_event_3d.py --event <base> --run-name <base>__geo_<group>
      --runs elast_vm1

Usage (container): 0.Environment/run_madagascar.sh "python3 \
  7.Viscoelastic_Simulations/11.place_sources_fine.py \
  --event 2023_F8 --grupo s0"
  --lista only prints the groups and push-downs, and writes nothing.
============================================================================
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

import placement as G  # noqa: E402

GRUPOS = {'s0': 0.0, 's12': 12.5, 's25': 25.0}


def grupos_do_evento(evento):
    """groups by source push-down and, within it, by source POSITION: the
    nominal elevation of the coarse source may change with dx (event 2:
    L25dx25 has its source 5 m above those of dx=10); the configuration
    whose source does not coincide with the group goes to '<group>b'."""
    out, fonte_de = {}, {}
    for cfg in G.CONFIGS_GEO:
        g = G.geo_grossa(evento, cfg)
        push = float(g['source'].get('pushed_m', 0.0))
        nome = min(GRUPOS, key=lambda k: abs(GRUPOS[k] - push))
        assert abs(GRUPOS[nome] - push) < 0.6, (evento, cfg, push)
        f = G.xyz(g['source'])
        if nome in fonte_de and not np.allclose(f, fonte_de[nome],
                                                atol=0.011):
            nome += 'b'
            assert nome not in fonte_de or np.allclose(
                f, fonte_de[nome], atol=0.011), (evento, cfg, f)
        fonte_de.setdefault(nome, f)
        out.setdefault(nome, []).append(cfg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True, choices=sorted(G.PREP.EVENTOS))
    ap.add_argument('--grupo', help='s0, s12, s25 (or <group>b: see --lista)')
    ap.add_argument('--lista', action='store_true')
    ap.add_argument('--base-dir', default=None,
                    help='directory in RESULTS/runs/ with the 1-m model binaries '
                         '(default: the published base); the run is still '
                         'named <base>__geo_<group>')
    a = ap.parse_args()
    grupos = grupos_do_evento(a.event)
    if a.lista or not a.grupo:
        for k in sorted(grupos):
            print('%s: %s' % (k, ', '.join(grupos[k])))
            for cfg in grupos[k]:
                g = G.geo_grossa(a.event, cfg)
                print('   %-8s source +%.1f m | receivers %s'
                      % (cfg, g['source'].get('pushed_m', 0.0),
                         [r.get('pushed_m', 0.0) for r in g['receivers']]))
        return
    if a.grupo not in grupos:
        sys.exit('%s: group %s is empty (configurations: %s)'
                 % (a.event, a.grupo, grupos))
    cfgs = grupos[a.grupo]

    base_nome = a.event
    base = os.path.join(RP.VISCO_RUNS, a.base_dir or base_nome)
    par_b = json.load(open(os.path.join(base, 'par3d.json')))
    if par_b.get('config') is not None:
        sys.exit('ABORT: the base must be the 1-m run')
    den = G.Densidade(os.path.join(base, 'den_final.rsf'))

    # source: the same in every configuration of the group
    fontes = [G.xyz(G.geo_grossa(a.event, c)['source']) for c in cfgs]
    for f in fontes[1:]:
        assert np.allclose(f, fontes[0], atol=0.011), (cfgs, fontes)
    fx, fy, fz = fontes[0]
    fz_1m, df = den.empurra(fx, fy, fz)
    fonte = [fx, fy, fz_1m]

    recs, origem, extra = [], [], []
    for cfg in cfgs:
        for k, r in enumerate(G.geo_grossa(a.event, cfg)['receivers']):
            x, y, z = G.xyz(r)
            z2, dz = den.empurra(x, y, z)
            recs.append([x, y, z2])
            origem.append(dict(config=cfg, estacao=k,
                               empurrao_grosso_m=r.get('pushed_m', 0.0),
                               empurrao_extra_1m=round(dz, 2),
                               prof_sob_sup_1m=round(
                                   den.profundidade_ar(x, y, z2), 2)))
            extra.append(dz)

    nome_run = '%s__geo_%s' % (base_nome, a.grupo)
    run = os.path.join(RP.VISCO_RUNS, nome_run)
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    G.copia_cabecalhos(base, run)
    G.escreve_pontos(run, fonte, recs)

    par = dict(par_b)
    par['fonte'] = dict(x_m=fonte[0], y_m=fonte[1], z_m=fonte[2])
    par['receptores'] = [dict(tipo='estacao_grossa', idx=i, x_m=r[0],
                              y_m=r[1], z_m=r[2])
                         for i, r in enumerate(recs)]
    par['geo'] = dict(campanha='C4', tipo='posicoes_grossas_a_1m',
                      grupo=a.grupo, configs=cfgs, base_run=a.base_dir or base_nome,
                      fonte_empurrao_grosso_m=GRUPOS[a.grupo.rstrip('b')],
                      fonte_empurrao_extra_1m=round(df, 2),
                      receptores=origem)
    G.salva_par3d(run, par)
    print('%s: %d receivers of %s; source +%.1f m (coarse) +%.1f m '
          '(extra at 1 m); extra at the receivers: max %.1f m'
          % (nome_run, len(recs), ', '.join(cfgs), GRUPOS[a.grupo.rstrip('b')], df,
             max(extra)))


if __name__ == '__main__':
    main()
