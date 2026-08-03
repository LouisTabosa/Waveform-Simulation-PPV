#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
feasibility_screening.py — Stage 3: feasibility screening of the viscoelastic tier
============================================================================

1) F8: do the paper's headline metrics improve with visco?
   - Spearman of the PPV V ranking (6 stations) per twin vs field;
   - decay exponent b (log10 PPV vs log10 d) per twin vs field;
   - far/near ratio (PPV(546 m)/PPV(47 m)) per twin vs field.
2) Corpus: crop→padded cells→predicted RAM/time table to run the
   visco locally (anchors measured on F8: RSS 14,6 GB and 0,342/0,808
   steps/s for visco/elast at 88,4 M padded cells; limit 18 GB).

Outputs: RESULTS/stage3/data/feasibility_screening.json (+ prints)
Usage: 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/feasibility_screening.py"
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from analyze_f8_3d import read_rsf                           # noqa: E402
from stage0_futterman_loao import band_filter                # noqa: E402
from stf_transfer import load_field                          # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
RUN = os.path.join(E3, 'runs', '2023_F8')
KIT = os.path.join(PROJ, '4.Simulations', 'batch_1m')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
DT = 1e-4
TAGS = ('elast_vm0', 'visco_vm0', 'elast_vm1', 'visco_vm1')

# measured anchors (F8, log_stage3.txt)
F8_PAD = (359 + 60) * (627 + 60) * (247 + 60)     # padded cells
SPS_V, SPS_E = 0.342, 0.808                        # steps/s
RAM_V_F8 = 14.6                                    # GB measured
LIM_GB = 18.0


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    out = {}
    # ---- 1. paper's metrics on F8 ------------------------------------
    par3 = json.load(open(os.path.join(RUN, 'par3d.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data',
        'section_selection.json')))['escolha']
    nomes = [e['nome'] for e in sel['estacoes']]
    d = np.array([par3['receptores'][i]['dist3d_m'] for i in range(6)])
    campo = load_field('2023_F8', json.load(open(EVJSON)))
    ppv_f = np.array([np.abs(campo[n]['V']).max() for n in nomes])
    fs = 1.0 / DT

    res1 = dict(estacoes=nomes, dist_m=d.tolist(),
                ppv_campo_mmps=[round(float(x), 3) for x in ppv_f])
    bf, _ = np.polyfit(np.log10(d), np.log10(ppv_f), 1), None
    print("F8 — paper's metrics (PPV V, 6 stations):")
    print('  field : b=%.2f  far/near=%.4f' % (bf[0],
                                               ppv_f[-1] / ppv_f[0]))
    res1['campo'] = dict(b=round(float(bf[0]), 2),
                         far_near=round(float(ppv_f[-1] / ppv_f[0]), 4))
    for t in TAGS:
        dat = read_rsf(os.path.join(RUN, 'dat_%s.rsf' % t))
        ppv = np.array([np.abs(band_filter(-np.gradient(
            dat[:, 0, i], DT), fs)).max() for i in range(6)])
        rho = spearman(ppv_f, ppv)
        b = float(np.polyfit(np.log10(d), np.log10(ppv), 1)[0])
        fn = float(ppv[-1] / ppv[0])
        res1[t] = dict(spearman=round(rho, 3), b=round(b, 2),
                       far_near=round(fn, 4),
                       dex_far_near_vs_campo=round(float(np.log10(
                           fn / (ppv_f[-1] / ppv_f[0]))), 3))
        print('  %-9s: rho=%.3f  b=%.2f  far/near=%.4f '
              '(dex vs field %+0.3f)'
              % (t, rho, b, fn, res1[t]['dex_far_near_vs_campo']))
    out['f8_ranking'] = res1

    # ---- 2. corpus table ---------------------------------------------
    runs_txt = open(os.path.join(KIT, 'run_batch.sh')).read()
    trios = re.findall(r'"([\w]+)\|([\w]+)\|([\w./]+)"', runs_txt)
    trios.append(('2', '2', 'Model3D'))
    print('\nCorpus — local 3D visco prediction (limit %.0f GB):'
          % LIM_GB)
    print('  %-10s %-13s %11s %6s %6s %7s %7s %s'
          % ('event', 'crop', 'dims', 'RAMv', 'RAMe', 'h_visco',
             'h_elast', 'GO?'))
    tab = []
    vistos = set()
    for name, event, mdir in trios:
        if event in vistos:
            continue
        vistos.add(event)
        for base in (os.path.join(PROJ, '2.Build_Models', mdir),
                     os.path.join(KIT, mdir)):
            hp = os.path.join(base, 'model3d_vel.rsf')
            if os.path.exists(hp):
                break
        txt = open(hp).read()
        g = lambda k: int(re.findall(r'\b%s=(\d+)' % k, txt)[-1])
        nx, ny, nz = g('n1'), g('n2'), g('n3')
        pad = (nz + 60) * (nx + 60) * (ny + 60)
        ram_v = RAM_V_F8 * pad / F8_PAD
        ram_e = ram_v * 28.0 / 44.0
        h_v = 15001 / (SPS_V * F8_PAD / pad) / 3600.0
        h_e = 15001 / (SPS_E * F8_PAD / pad) / 3600.0
        go = 'GO' if ram_v <= LIM_GB else 'NO-GO (RAM)'
        tab.append(dict(evento=event, crop=mdir,
                        dims='%dx%dx%d' % (nx, ny, nz),
                        ram_visco_gb=round(ram_v, 1),
                        ram_elast_gb=round(ram_e, 1),
                        h_visco=round(h_v, 1), h_elast=round(h_e, 1),
                        go=go))
        print('  %-10s %-13s %11s %6.1f %6.1f %7.1f %7.1f %s'
              % (event, mdir, tab[-1]['dims'], ram_v, ram_e, h_v,
                 h_e, go))
    hv = sum(r['h_visco'] for r in tab if r['go'] == 'GO'
             and r['evento'] != '2')
    he = sum(r['h_elast'] for r in tab if r['go'] == 'GO'
             and r['evento'] != '2')
    print('  total batch (GO only, without E2): visco %d h; v+e pair %d h'
          % (round(hv), round(hv + he)))
    out['corpus'] = dict(tabela=tab,
                         total_h_visco_go=round(hv, 1),
                         total_h_par_go=round(hv + he, 1))

    pj = os.path.join(E3, 'data', 'feasibility_screening.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
