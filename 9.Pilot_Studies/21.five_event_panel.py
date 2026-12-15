#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
21.five_event_panel.py — 3D visco vs field for 1911_F06 and
2023_F5
============================================================================

Part B of 17.analyze_reference_event.py for the other reference events: the
standard chain (load_field + on_field + corr_frozen) comparing
- elast (vm0)   = the paper's rec_model (== elast_vm0)
- visco_vm1     = viscoelastic run (runs/<ev>/dat_visco_vm1.rsf)
Sanity: the elast corr must reproduce metrics_batch (config 1m, V).

Output: RESULTS/data/five_event_panel.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/21.five_event_panel.py"
============================================================================
"""
import csv
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')

from loao_chain import band_filter, centroid      # noqa: E402
from stf_transfer import load_field, corr_frozen             # noqa: E402
from reference_event import read_rsf, on_field                 # noqa: E402

LOTE = RP.BASELINE_1M
EVJSON = RP.EVENTS_JSON
DT = 1e-4
EVENTOS = ('1911_F06', '2023_F5')


def main():
    evj = json.load(open(EVJSON))
    fs = 1.0 / DT
    corr_art = {}
    for r in csv.DictReader(open(os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv'))):
        if r['comp'] == 'V' and r['config'] == '1m':
            corr_art[(r['evkey'], r['serial'])] = float(r['corr'])

    out = {}
    for ev in EVENTOS:
        run = os.path.join(RP.VISCO_RUNS, ev)
        par3 = json.load(open(os.path.join(run, 'par3d.json')))
        nomes = evj['events'][ev]['receivers_names']
        assert len(nomes) == len(par3['receptores']), 'names x rec'
        d_el = read_rsf(os.path.join(LOTE, par3['run_artigo'],
                                     'rec_model.rsf'))
        d_vi = read_rsf(os.path.join(run, 'dat_visco_vm1.rsf'))
        t3 = np.arange(d_el.shape[0]) * DT
        campo = load_field(ev, evj)

        def vee(dat, i):                         # V = -vz, band 2-40
            return band_filter(-np.gradient(dat[:, 0, i], DT), fs)

        rows, dsan = [], []
        for i, nome in enumerate(nomes):
            fd = campo.get(nome)
            row = dict(estacao=nome,
                       dist3d_m=par3['receptores'][i].get('dist3d_m'),
                       corr_artigo=corr_art.get((ev, nome)),
                       razao_ppv_v1v0=round(float(
                           np.abs(vee(d_vi, i)).max() /
                           np.abs(vee(d_el, i)).max()), 3))
            if fd is not None:
                for dat, key in ((d_el, 'elast'), (d_vi, 'visco_v1')):
                    xf, xs, fs2 = on_field(vee(dat, i), t3, fd)
                    row['corr_' + key] = round(
                        corr_frozen(xf, xs, fs2), 3)
                    row['fc_' + key] = round(centroid(xs, fs2), 2)
                row['fc_field'] = round(centroid(xf, fs2), 2)
                if row['corr_artigo'] is not None:
                    dsan.append(abs(row['corr_elast']
                                    - row['corr_artigo']))
            rows.append(row)
            print('%s %s (d=%s m): corr paper=%s elast=%s '
                  'visco_v1=%s | ratio v1/v0=%.3f | fc %s/%s/%s'
                  % (ev, nome, row['dist3d_m'], row.get('corr_artigo'),
                     row.get('corr_elast'), row.get('corr_visco_v1'),
                     row['razao_ppv_v1v0'], row.get('fc_elast'),
                     row.get('fc_visco_v1'), row.get('fc_field')))
        com = [r for r in rows if 'corr_visco_v1' in r]
        med_e = float(np.median([r['corr_elast'] for r in com]))
        med_v = float(np.median([r['corr_visco_v1'] for r in com]))
        ganha = sum(r['corr_visco_v1'] > r['corr_elast'] for r in com)
        out[ev] = dict(
            estacoes=rows, n_campo=len(com),
            corr_med_elast=round(med_e, 3),
            corr_med_visco_v1=round(med_v, 3),
            visco_ganha=int(ganha),
            sanidade_med=round(float(np.median(dsan)), 3)
            if dsan else None)
        print('%s: median corr elast %.3f -> visco_v1 %.3f | visco '
              'wins %d/%d | sanity |Δ| med %.3f'
              % (ev, med_e, med_v, ganha, len(com),
                 out[ev]['sanidade_med'] or -1))

    with open(os.path.join(RP.PILOT_DATA, 'five_event_panel.json'),
              'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ five_event_panel.json')


if __name__ == '__main__':
    main()
