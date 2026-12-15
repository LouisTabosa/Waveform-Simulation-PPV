#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
22.multires_visco.py — window factorial on the PHYSICAL tier
============================================================================

6-config × 4-anchor factorial, TWO tiers per cell:
  elast = PAPER runs (coarse RESULTS/multires vs 1 m RESULTS/baseline_1m),
          recomputed with the SAME recipe as 5.Elastic_Analysis/05.multires_analysis.py
          (parity checked against the paper's CSV) + apparent t*;
  visco = viscoelastic runs (7.Viscoelastic_Simulations/RESULTS/runs/<ev>__<cfg>/dat_visco_vm1 vs
          the local 1 m visco reference).
Metrics per cell×tier:
  - ppv_ratio_raw (V) per station → A_insitu = median (in-situ
    re-anchoring) → ppv_norm; error = median|ppv_norm−1|; IQR spread;
  - corr_V vs its own 1 m reference (optimal lag ±0.1 s, non-demeaned
    cosine — multires_analysis recipe) + delay_ms + dfc_hz;
  - APPARENT t* of the window: tstar_sr(V_1m, V_coarse) per station
    (qshift, 4-30 band, 5% water) — quantifies the upscaling's
    "incidental low-pass" in BOTH tiers;
  - field corr (standard chain): visco computed here; elast read from
    the paper's metrics_batch.csv;
  - cost: elast = paper's sim_time.json; visco = queue log.
F8: the fine visco reference is the 132-rec line with stations at
PROJECTED positions on the section — offset logged (proj_offset_m) as
a caveat.

Structure of the output:
  configs, eventos, celas{"<ev>__<cfg>": {n_par, proj_offset_m_max,
  visco{A_insitu, erro_ppv_norm_pct_med, disp_iqr_pct, corr_V_med,
  atraso_ms_med, dfc_hz_med, tstar_app_ms_med, corr_campo_med,
  custo_s}, elast{idem}, estacoes[...]}}, agregado{"<cfg>":{visco{...},
  elast{...}}}, paridade_elast{max_dcorr, max_dppv, n}, faltantes[...]

Output: RESULTS/data/multires_visco.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/22.multires_visco.py"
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
RP.need('multires', 'visco')
from multires import read_rsf, velocity_3c  # noqa: E402
from reference_event import on_field  # noqa: E402
from stf_transfer import load_field, corr_frozen  # noqa: E402
from loao_chain import band_filter  # noqa: E402
from multires_visco import (  # noqa: E402
    CONFIGS, DT, EVENTOS, EVJSON, LOTE, MRES, RUN_ART, RUN_LOCAL,
    fecha_tier, med, metricas_par, par_estacoes)


def main():
    evj = json.load(open(EVJSON))
    fs = 1.0 / DT
    os.makedirs(RP.PILOT_DATA, exist_ok=True)

    # field corr of the elastic tier per config: paper's metrics_batch
    corr_art = {}
    for r in csv.DictReader(open(os.path.join(RP.ELASTIC_DATA, 'metrics_batch.csv'))):
        if r['comp'] == 'V':
            corr_art[(r['evkey'], r['config'],
                      r['serial'])] = float(r['corr'])

    # parity with the paper's CSV (same recipe → Δ ~ rounding)
    art_csv = {}
    for r in csv.DictReader(open(os.path.join(RP.ELASTIC_DATA, 'multires_analysis.csv'))):
        if r.get('corr_V'):
            art_csv[(r['evkey'], r['config'], r['station'])] = (
                float(r['corr_V']), float(r['ppv_ratio_raw']))

    sel_nomes = [e['nome'] for e in json.load(open(os.path.join(RP.PILOT_DATA, 'section_selection.json')))['escolha']['estacoes']]

    out = dict(_schema='multires_visco v1',
               configs=list(CONFIGS), eventos=list(EVENTOS),
               celas={}, agregado={}, faltantes=[],
               paridade_elast=dict(max_dcorr=0.0, max_dppv=0.0, n=0))
    t3 = np.arange(15001) * DT

    for ev in EVENTOS:
        # fine references
        rec_fino_a, dt_a = read_rsf(os.path.join(LOTE, RUN_ART[ev],
                                                 'rec_model.rsf'))
        geo_fino = json.load(open(os.path.join(
            LOTE, RUN_ART[ev],
            'geometry_effective.json')))['receivers']
        run_loc = os.path.join(RP.VISCO_RUNS, RUN_LOCAL[ev])
        rec_fino_v, _ = read_rsf(os.path.join(run_loc,
                                              'dat_visco_vm1.rsf'))
        par3_fino = json.load(open(os.path.join(run_loc,
                                                'par3d.json')))
        campo = load_field(ev, evj)

        # serial per fine receiver of the paper (coordinate <1 m)
        serial_de = {}
        for rb in geo_fino:
            for s, fd in campo.items():
                if (abs(rb['x_m'] - fd['xm']) < 1.0
                        and abs(rb['y_m'] - fd['ym']) < 1.0):
                    serial_de[rb['idx']] = s

        for cfg in CONFIGS:
            name = '%s__%s' % (ev, cfg)
            run_g = os.path.join(RP.VISCO_RUNS, name)
            dat_gv = os.path.join(run_g, 'dat_visco_vm1.rsf')
            ref_g = os.path.join(MRES, name)
            rec_gro_a, _ = read_rsf(os.path.join(ref_g,
                                                 'rec_model.rsf'))
            geo_gro = json.load(open(os.path.join(
                ref_g, 'geometry_effective.json')))['receivers']
            tem_visco = False
            if os.path.exists(dat_gv):
                par3_g = json.load(open(os.path.join(run_g,
                                                     'par3d.json')))
                try:                       # run in progress => partial
                    rec_gro_v, _ = read_rsf(dat_gv)
                    tem_visco = rec_gro_v.shape == (
                        15001, 3, len(par3_g['receptores']))
                except ValueError:
                    pass
            if not tem_visco:
                out['faltantes'].append(name)

            rows, offmax = [], None
            for rb, rc in par_estacoes(geo_fino, geo_gro):
                serial = serial_de.get(rb['idx'])
                row = dict(serial=serial or 'R%02d' % rb['idx'],
                           dist_m=round(rb.get('dist3d_m', -1), 1))
                vb = velocity_3c(rec_fino_a, dt_a, rb['idx'])
                vc = velocity_3c(rec_gro_a, dt_a, rc['idx'])
                row['elast'] = metricas_par(vb, vc, fs)
                row['elast']['corr_campo'] = corr_art.get(
                    (ev, cfg, serial))
                if tem_visco:
                    # fine visco index: F8 = line 132 (selection);
                    # others = same order as the elastic 1-m run
                    if ev == '2023_F8':
                        jf = (sel_nomes.index(serial)
                              if serial in sel_nomes else None)
                        if jf is not None:
                            rf = par3_fino['receptores'][jf]
                            off = float(np.hypot(
                                rf['x_m'] - rb['x_m'],
                                rf['y_m'] - rb['y_m']))
                            offmax = max(offmax or 0.0, off)
                            row['proj_offset_m'] = round(off, 1)
                    else:
                        jf = rb['idx']
                    jg = next((j for j, r in
                               enumerate(par3_g['receptores'])
                               if abs(r['x_m'] - rc['x_m']) < 0.011
                               and abs(r['y_m'] - rc['y_m']) < 0.011),
                              None)
                    if jf is not None and jg is not None:
                        vbv = velocity_3c(rec_fino_v, DT, jf)
                        vcv = velocity_3c(rec_gro_v, DT, jg)
                        row['visco'] = metricas_par(vbv, vcv, fs)
                        fd = campo.get(serial)
                        if fd is not None:
                            xf, xs, fs2 = on_field(
                                band_filter(-np.gradient(
                                    rec_gro_v[:, 0, jg], DT), fs),
                                t3, fd)
                            row['visco']['corr_campo'] = round(
                                corr_frozen(xf, xs, fs2), 3)
                rows.append(row)
                # elastic parity vs the paper's CSV
                k = (ev, cfg, 'R%02d' % rb['idx'])
                if k in art_csv:
                    pc, pp = art_csv[k]
                    pe = out['paridade_elast']
                    pe['max_dcorr'] = max(
                        pe['max_dcorr'],
                        abs(row['elast']['corr_V'] - pc))
                    pe['max_dppv'] = max(
                        pe['max_dppv'],
                        abs(row['elast']['ppv_ratio_raw'] - pp))
                    pe['n'] += 1

            cel = dict(n_par=len(rows), proj_offset_m_max=offmax,
                       elast=fecha_tier(rows, 'elast'),
                       visco=fecha_tier(rows, 'visco'),
                       estacoes=rows)
            # costs
            st = os.path.join(ref_g, 'sim_time.json')
            if cel['elast'] is not None and os.path.exists(st):
                cel['elast']['custo_s'] = round(json.load(
                    open(st))['elapsed_s'], 1)
            lg = os.path.join(run_g, 'log_run.txt')
            if cel['visco'] is not None and os.path.exists(lg):
                m = re.findall(r'dat_visco_vm1\] DONE in (\d+) s',
                               open(lg, errors='ignore').read())
                cel['visco']['custo_s'] = float(m[-1]) if m else None
            out['celas'][name] = cel
            v = cel['visco'] or {}
            print('%s: elast corr %.3f err %s%% t*app %s ms | visco '
                  'corr %s err %s%% t*app %s ms corr_field %s'
                  % (name, cel['elast']['corr_V_med'],
                     cel['elast']['erro_ppv_norm_pct_med'],
                     cel['elast']['tstar_app_ms_med'],
                     v.get('corr_V_med'), v.get('erro_ppv_norm_pct_med'),
                     v.get('tstar_app_ms_med'), v.get('corr_campo_med')))

    for cfg in CONFIGS:
        agg = {}
        for tier in ('elast', 'visco'):
            cels = [out['celas']['%s__%s' % (ev, cfg)].get(tier)
                    for ev in EVENTOS]
            cels = [c for c in cels if c]
            if not cels:
                continue
            agg[tier] = {k: med([c.get(k) for c in cels])
                         for k in ('erro_ppv_norm_pct_med',
                                   'disp_iqr_pct', 'corr_V_med',
                                   'dfc_hz_med', 'tstar_app_ms_med',
                                   'corr_campo_med', 'custo_s')}
        out['agregado'][cfg] = agg

    pe = out['paridade_elast']
    pe['max_dcorr'] = round(pe['max_dcorr'], 4)
    pe['max_dppv'] = round(pe['max_dppv'], 4)
    print('elast parity vs paper CSV: n=%d, max|Δcorr|=%.4f, '
          'max|Δppv_ratio|=%.4f' % (pe['n'], pe['max_dcorr'],
                                    pe['max_dppv']))
    if out['faltantes']:
        print('visco cells still without dat: %s'
              % ', '.join(out['faltantes']))

    pj = os.path.join(RP.PILOT_DATA, 'multires_visco.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
