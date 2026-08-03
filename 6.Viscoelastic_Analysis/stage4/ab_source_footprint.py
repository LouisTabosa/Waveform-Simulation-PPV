#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ab_source_footprint.py — Stage 4: numerical dispersion or source
footprint?
============================================================================

Coarse grids show an apparent t*, a band deficit measured against the
1-m reference of the same tier, that grows as the grid coarsens. The
natural reading is numerical dispersion, which the points-per-
wavelength criterion prices. But the Gaussian source bell is defined in
CELLS (nbell=5), so its physical width also scales with the grid
spacing: 5 m at dx=1, 50 m at dx=10, 125 m at dx=25, 250 m at dx=50.
Two mechanisms therefore ride the grid spacing together and the
factorial alone cannot separate them.

This control separates them by holding the bell at a fixed PHYSICAL
width while the grid coarsens. It re-runs one anchor event (2023_F8)
ELASTICALLY (vacmode=0, the same reference the paper's screening tier
uses) in six cells:

  L25dx10_bell5  dx=10, nbell=5 (footprint  50 m; standard, cross-check)
  L25dx10_bell1  dx=10, nbell=1 (footprint  10 m)
  L25dx25_bell5  dx=25, nbell=5 (footprint 125 m; standard, cross-check)
  L25dx25_bell2  dx=25, nbell=2 (footprint  50 m, same as dx=10 standard)
  L50dx50_bell5  dx=50, nbell=5 (footprint 250 m; standard, cross-check)
  L50dx50_bell1  dx=50, nbell=1 (footprint  50 m)

The three cells with a 50-m footprint give the grid effect at constant
source width, across spacings where the points-per-wavelength ratio
falls from 17.5 to 7.0 to 3.5.

Readout: apparent t* (qshift.tstar_sr) of each cell against the paper's
1-m elastic reference (rec_model in RESULTS/baseline_1m), under the same chain
the factorial uses (velocity_3c + station pairing). Decomposition:

  bell at dx=10        = t*(bell5) - t*(bell1)           [same grid]
  grid alone 10 -> 25  = t*(dx25_bell2) - t*(dx10_bell5) [50-m footprint]
  grid alone 25 -> 50  = t*(dx50_bell1) - t*(dx25_bell2) [50-m footprint]
  bell at dx=25        = t*(dx25_bell5) - t*(dx25_bell2) [same grid]
  bell at dx=50        = t*(dx50_bell5) - t*(dx50_bell1) [same grid]

Cross-check: the standard (bell5) cells must reproduce the apparent t*
of the factorial (corpus_factorial_metrics.csv, evkey 2023_F8, elastic
tier), station by station.

Output: RESULTS/stage4/data/ab_source_footprint.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage4/ab_source_footprint.py"
============================================================================
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from stage0_futterman_loao import read_rsf             # noqa: E402
from multires_analysis import velocity_3c               # noqa: E402
from analyze_multires_visco import corr_lag, par_estacoes  # noqa: E402
from qshift import tstar_sr                            # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E4 = os.path.join(VE, 'RESULTS', 'stage4')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
BIN = os.path.join(VE, 'bin', 'sfewefd3d_visco_vac')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
EV = '2023_F8'
DT, NT, NR = 1e-4, 15001, 6
CELLS = (('L25dx10', 5), ('L25dx10', 1),
         ('L25dx25', 5), ('L25dx25', 2),
         ('L50dx50', 5), ('L50dx50', 1))
DX_OF = {'L25dx10': 10.0, 'L25dx25': 25.0, 'L50dx50': 50.0}
INPUTS = ('den_final.rsf', 'ccc.rsf', 'source.rsf',
          'receivers.rsf', 'wavelet.rsf')


def roda_celula(cfg, nb):
    base = os.path.join(E3, 'runs', '%s__%s' % (EV, cfg))
    run = os.path.join(E3, 'runs', '%s__%s_bell%d' % (EV, cfg, nb))
    dat = os.path.join(run, 'dat_elast.rsf')
    if os.path.exists(dat):
        try:
            if read_rsf(dat)[0].shape == (NT, 3, NR):
                print('[%s_bell%d] already done, skipping' % (cfg, nb))
                return run
        except (ValueError, IndexError):
            pass
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    for f in INPUTS:
        shutil.copy(os.path.join(base, f), os.path.join(run, f))
    cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
           '%s den=den_final.rsf ccc=ccc.rsf sou=source.rsf '
           'rec=receivers.rsf wfl=wfl_dummy_bell.rsf dabc=y snap=n '
           'verb=n jdata=1 nb=30 nbell=%d ssou=y rhomin=0.01 '
           'vacmode=0 < wavelet.rsf > dat_elast.rsf'
           % (run, run, BIN, nb))
    print('[%s_bell%d] running elastic (nbell=%d)...' % (cfg, nb, nb))
    r = subprocess.run(['bash', '-lc', cmd], capture_output=True,
                       text=True)
    if r.returncode != 0:
        sys.exit('solver falhou em %s_bell%d: %s'
                 % (cfg, nb, r.stderr[-800:]))
    return run


def main():
    # the paper's 1-m elastic reference (the same one the factorial uses)
    par3_fino = json.load(open(os.path.join(E3, 'runs', EV,
                                            'par3d.json')))
    art = os.path.join(LOTE, par3_fino.get('run_artigo', EV))
    rec_fino, dt_f = read_rsf(os.path.join(art, 'rec_model.rsf'))
    geo_fino = json.load(open(os.path.join(
        art, 'geometry_effective.json')))['receivers']
    fs = 1.0 / DT

    # factorial cross-check: elastic apparent t* per station (F8)
    fat = {}
    csvp = os.path.join(E5, 'data', 'corpus_fatorial_metrics.csv')
    if os.path.exists(csvp):
        for r in csv.DictReader(open(csvp)):
            if (r['evkey'] == EV and r['tier'] == 'elast'
                    and r['config'] in DX_OF
                    and r.get('tstar_app_ms')):
                fat.setdefault(r['config'], {})[r['station']] = \
                    float(r['tstar_app_ms'])

    out = dict(evento=EV, celulas={})
    med = {}
    for cfg, nb in CELLS:
        run = roda_celula(cfg, nb)
        dat, _ = read_rsf(os.path.join(run, 'dat_elast.rsf'))
        geo_g = json.load(open(os.path.join(
            MRES, '%s__%s' % (EV, cfg),
            'geometry_effective.json')))['receivers']
        par3_g = json.load(open(os.path.join(
            E3, 'runs', '%s__%s' % (EV, cfg), 'par3d.json')))
        rows = []
        for rb, rc in par_estacoes(geo_fino, geo_g):
            jg = next((j for j, r in enumerate(par3_g['receptores'])
                       if abs(r['x_m'] - rc['x_m']) < 0.011
                       and abs(r['y_m'] - rc['y_m']) < 0.011), None)
            if jg is None:
                continue
            vb = velocity_3c(rec_fino, dt_f, rb['idx'])
            vg = velocity_3c(dat, DT, jg)
            ts = tstar_sr(vb[0], vg[0], fs)
            c, _ = corr_lag(vb[0], vg[0], fs)
            rows.append(dict(
                station='R%02d' % rc['idx'],
                dist_m=round(rc['dist3d_m'], 1),
                tstar_app_ms=round(1e3 * ts, 2)
                if ts is not None else None,
                corr_vs1m=round(c, 3),
                ppv_ratio_raw=round(float(
                    np.abs(vg[0]).max()
                    / (np.abs(vb[0]).max() + 1e-30)), 4),
                tstar_fatorial_ms=fat.get(cfg, {}).get(
                    'R%02d' % rc['idx'])))
        tss = [r['tstar_app_ms'] for r in rows
               if r['tstar_app_ms'] is not None]
        key = '%s_bell%d' % (cfg, nb)
        med[key] = float(np.median(tss))
        out['celulas'][key] = dict(
            nbell=nb, pegada_m=nb * DX_OF[cfg],
            estacoes=rows,
            tstar_app_ms_med=round(med[key], 1))
        print('[%s] t*_app med %.1f ms (n=%d)'
              % (key, med[key], len(tss)))

    out['decomposicao_ms'] = dict(
        sino_dx10=round(med['L25dx10_bell5'] - med['L25dx10_bell1'], 1),
        grade_10a25_pegada50m=round(
            med['L25dx25_bell2'] - med['L25dx10_bell5'], 1),
        grade_25a50_pegada50m=round(
            med['L50dx50_bell1'] - med['L25dx25_bell2'], 1),
        grade_10a50_pegada50m=round(
            med['L50dx50_bell1'] - med['L25dx10_bell5'], 1),
        sino_dx25=round(med['L25dx25_bell5'] - med['L25dx25_bell2'], 1),
        sino_dx50=round(med['L50dx50_bell5'] - med['L50dx50_bell1'], 1),
        total_dx25_bell5=round(med['L25dx25_bell5'], 1),
        total_dx50_bell5=round(med['L50dx50_bell5'], 1),
        residual_dx10_bell1=round(med['L25dx10_bell1'], 1))
    out['pegada_fixa_50m_ms'] = {
        'dx10': round(med['L25dx10_bell5'], 1),
        'dx25': round(med['L25dx25_bell2'], 1),
        'dx50': round(med['L50dx50_bell1'], 1)}
    print('decomposition:', json.dumps(out['decomposicao_ms']))
    os.makedirs(os.path.join(E4, 'data'), exist_ok=True)
    pj = os.path.join(E4, 'data', 'ab_source_footprint.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
