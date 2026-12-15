#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
geometry control: cost of coarsening split into placement, source bell
and resolution

Reference of each event: the nominal elast_vm1 at 1 m
(RESULTS/runs/<event>/dat_elast_vm1.rsf). Same processing as the
resolution factorial: band velocity (velocity_3c), apparent t* by spectral
ratio (qshift.tstar_sr), lagged correlation (corr_lag) and PPV ratio, per
station, vertical component.

Cells per (event, configuration), all elast_vm1:
  coarse push / fis / bell50 / fis_bell50   (12.place_sources_coarse.py)
  1 m with the positions of the configuration (11.place_sources_fine.py)
Decomposition (medians over the stations, apparent t* in ms):
  total               = push
  posicionamento_1m   = 1 m with coarse positions  (fine resolution)
  posicionamento_gros = push - fis                 (on the coarse grid)
  sino                = push - bell50              (zero at dx=10)
  resolucao           = fis_bell50 (or fis at dx=10): what remains with
                        physical positions and a bell of fixed footprint.

Cells without results are skipped.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')

import placement as G                                  # noqa: E402
from loao_chain import read_rsf             # noqa: E402
from multires import velocity_3c               # noqa: E402
from multires_visco import corr_lag            # noqa: E402
from qshift import tstar_sr                            # noqa: E402

EVENTOS = ('2', '1911_F06', '2023_F8', '2023_F5')
VARS = ('push', 'fis', 'bell50', 'fis_bell50')
DT = 1e-4
TAG = 'dat_elast_vm1.rsf'


def dat(run):
    p = os.path.join(RP.VISCO_RUNS, run, TAG)
    if not os.path.exists(p):
        return None
    try:
        d, dt = read_rsf(p)
    except (ValueError, OSError):
        return None
    return d


def metricas(ref, k_ref, obs, k_obs):
    fs = 1.0 / DT
    vb = velocity_3c(ref, DT, k_ref)[0]
    vo = velocity_3c(obs, DT, k_obs)[0]
    ts = tstar_sr(vb, vo, fs)
    c, _ = corr_lag(vb, vo, fs)
    return dict(tstar_app_ms=None if ts is None else round(1e3 * ts, 2),
                corr=round(float(c), 4),
                ppv_razao=round(float(np.abs(vo).max() /
                                      (np.abs(vb).max() + 1e-30)), 4))


def mediana(linhas, chave='tstar_app_ms'):
    v = [r[chave] for r in linhas if r.get(chave) is not None]
    return round(float(np.median(v)), 2) if v else None


def main():
    out = {}
    for ev in EVENTOS:
        base = ev
        ref = dat(base)
        if ref is None:
            print('%s: no nominal 1-m elast_vm1 in runs/%s; skipping'
                  % (ev, base))
            continue
        # stations only (the 1-m base may carry extra dense receivers)
        par_ref = json.load(open(os.path.join(RP.VISCO_RUNS, base, 'par3d.json')))
        nr = sum(r.get('tipo') == 'estacao' for r in par_ref['receptores'])
        # 1 m with coarse positions: index (configuration, station) -> trace
        fino, invalidas = {}, {}
        for g in ('s0', 's0b', 's12', 's12b', 's25', 's25b'):
            run = '%s__geo_%s' % (base, g)
            d = dat(run)
            if d is None:
                continue
            par = json.load(open(os.path.join(RP.VISCO_RUNS, run, 'par3d.json')))
            # the coarse source fell in AIR at 1 m and was pushed only to the
            # edge of the rock (5-node bell over air: PPV ~45x): not a valid
            # control of position
            extra = par['geo']['fonte_empurrao_extra_1m']
            if extra > 0:
                for c in par['geo']['configs']:
                    invalidas[c] = extra
                print('%s: %s left out (coarse source in air at 1 m, +%.1f m)'
                      % (ev, par['geo']['configs'], extra))
                continue
            for j, o in enumerate(par['geo']['receptores']):
                fino[(o['config'], o['estacao'])] = (d, j)
        out[ev] = {}
        for cfg in G.CONFIGS_GEO:
            cel = {}
            for var in VARS:
                d = dat('%s__%s__geo_%s' % (ev, cfg, var))
                if d is None:
                    continue
                cel[var] = [dict(estacao=k, **metricas(ref, k, d, k))
                            for k in range(nr)]
            linhas = []
            for k in range(nr):
                if (cfg, k) in fino:
                    d, j = fino[(cfg, k)]
                    linhas.append(dict(estacao=k,
                                       **metricas(ref, k, d, j)))
            if linhas:
                cel['posicoes_1m'] = linhas
            if not cel:
                continue
            med = {v: mediana(cel[v]) for v in cel}
            dec = {}
            if 'push' in med:
                dec['total'] = med['push']
                if 'fis' in med:
                    dec['posicionamento_grossa'] = round(
                        med['push'] - med['fis'], 2)
                if 'bell50' in med:
                    dec['sino'] = round(med['push'] - med['bell50'], 2)
                elif G.DX_DE[cfg] == 10.0:
                    dec['sino'] = 0.0
            if 'posicoes_1m' in med:
                dec['posicionamento_1m'] = med['posicoes_1m']
            res = med.get('fis_bell50', med.get('fis')
                          if G.DX_DE[cfg] == 10.0 else None)
            if res is not None:
                dec['resolucao'] = res
            out[ev][cfg] = dict(estacoes=cel, tstar_med_ms=med,
                                decomposicao_ms=dec)
            if cfg in invalidas:
                out[ev][cfg]['posicoes_1m_invalida'] = dict(
                    motivo='coarse source in air at 1 m',
                    fonte_empurrao_extra_1m=invalidas[cfg])
            print('%-9s %-8s %s' % (ev, cfg, json.dumps(dec)))
    d = RP.ANALYSIS_DATA
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'geometry_control.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('-> %s' % os.path.join(d, 'geometry_control.json'))


if __name__ == '__main__':
    main()
