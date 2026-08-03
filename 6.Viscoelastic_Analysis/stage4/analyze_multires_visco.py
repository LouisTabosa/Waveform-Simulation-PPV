#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_multires_visco.py — Stage 4: window factorial on the PHYSICAL tier
============================================================================

6-config × 4-anchor factorial, TWO tiers per cell:
  elast = PAPER runs (coarse RESULTS/multires vs 1 m RESULTS/baseline_1m),
          recomputed with the SAME recipe as multires_analysis.py
          (parity checked against the paper's CSV) + apparent t*;
  visco = new runs (RESULTS/stage3/runs/<ev>__<cfg>/dat_visco_vm1 vs
          the local 1 m visco reference).
Metrics per cell×tier (paper recipe + plan extensions):
  - ppv_ratio_raw (V) per station → A_insitu = median (in-situ
    re-anchoring) → ppv_norm; error = median|ppv_norm−1|; IQR spread;
  - corr_V vs its own 1 m reference (optimal lag ±0.1 s, non-demeaned
    cosine — multires_analysis recipe) + delay_ms + dfc_hz;
  - APPARENT t* of the window: tstar_sr(V_1m, V_coarse) per station
    (qshift, 4-30 band, 5% water) — quantifies the upscaling's
    "incidental low-pass" in BOTH tiers;
  - field corr (frozen chain): visco computed here; elast read from
    the paper's metrics_batch.csv (REUSE, not reinvented);
  - cost: elast = paper's sim_time.json; visco = queue log.
F8: the fine visco reference is the 132-rec line with stations at
PROJECTED positions on the section — offset logged (proj_offset_m) as
a caveat.

FROZEN SCHEMA "stage4/multires_visco v1" (contract-first):
  configs, eventos, celas{"<ev>__<cfg>": {n_par, proj_offset_m_max,
  visco{A_insitu, erro_ppv_norm_pct_med, disp_iqr_pct, corr_V_med,
  atraso_ms_med, dfc_hz_med, tstar_app_ms_med, corr_campo_med,
  custo_s}, elast{idem}, estacoes[...]}}, agregado{"<cfg>":{visco{...},
  elast{...}}}, paridade_elast{max_dcorr, max_dppv, n}, faltantes[...]

Output: RESULTS/stage4/data/multires_visco.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage4/analyze_multires_visco.py"
============================================================================
"""
import csv
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
sys.path.insert(0, os.path.join(VE, 'stage3'))
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, VF)
sys.path.insert(0, VE)
from multires_analysis import read_rsf, velocity_3c, centroid  # noqa: E402
from qshift import tstar_sr                                   # noqa: E402
from analyze_f8_3d import on_field                            # noqa: E402
from stf_transfer import load_field, corr_frozen              # noqa: E402
from stage0_futterman_loao import band_filter                 # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E4 = os.path.join(VE, 'RESULTS', 'stage4')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
DT = 1e-4
CONFIGS = ('L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10',
           'D10')
EVENTOS = ('2', '1911_F06', '2023_F5', '2023_F8')
RUN_ART = {'2': '2', '1911_F06': '1911_F06',
           '2023_F5': '2023_F5', '2023_F8': '2023_F8'}
RUN_LOCAL = {'2': '2', '1911_F06': '1911_F06',
             '2023_F5': '2023_F5', '2023_F8': '2023_F8'}


def corr_lag(xb, xc, fs, lag_s=0.1):
    """multires_analysis recipe: optimal lag ±lag_s, |.| cosine."""
    nlag = int(lag_s * fs)
    cc = np.correlate(xb, xc, 'full')
    mid = len(xb) - 1
    sl = slice(mid - nlag, mid + nlag + 1)
    krel = int(np.argmax(np.abs(cc[sl]))) - nlag
    xcs = np.roll(xc, krel)
    c = float(abs(np.dot(xb, xcs)) /
              (np.linalg.norm(xb) * np.linalg.norm(xcs) + 1e-30))
    return c, krel


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.median(xs)), 4) if xs else None


def par_estacoes(geo_fino, geo_grosso):
    """[(idx_fino, idx_grosso)] by coordinate <1 m (paper recipe)."""
    pares = []
    for rb in geo_fino:
        rc = next((r for r in geo_grosso
                   if abs(r['x_m'] - rb['x_m']) < 1.0
                   and abs(r['y_m'] - rb['y_m']) < 1.0), None)
        if rc is not None:
            pares.append((rb, rc))
    return pares


def metricas_par(vb, vc, fs):
    """metrics fine(b) x coarse(c) for a pair of 3C traces."""
    ppv_b, ppv_c = float(np.abs(vb[0]).max()), float(np.abs(vc[0]).max())
    c, krel = corr_lag(vb[0], vc[0], fs)
    ts = tstar_sr(vb[0], vc[0], fs)          # >0: coarse more attenuated
    return dict(ppv_ratio_raw=round(ppv_c / (ppv_b + 1e-30), 4),
                corr_V=round(c, 3),
                atraso_ms=round(1000.0 * krel / fs, 1),
                dfc_hz=round(centroid(vc[0], fs) - centroid(vb[0], fs),
                             2),
                tstar_app_ms=round(1000.0 * ts, 2)
                if ts is not None else None)


def fecha_tier(rows, chave):
    """A_insitu + ppv_norm + aggregates of one tier in a cell."""
    rr = [r[chave] for r in rows if r.get(chave)]
    if not rr:
        return None
    A = float(np.median([x['ppv_ratio_raw'] for x in rr]))
    for x in rr:
        x['ppv_norm'] = round(x['ppv_ratio_raw'] / A, 4)
    normas = [x['ppv_norm'] for x in rr]
    return dict(A_insitu=round(A, 4),
                erro_ppv_norm_pct_med=round(float(np.median(
                    [abs(n - 1.0) for n in normas])) * 100.0, 1),
                disp_iqr_pct=round(float(np.subtract(
                    *np.percentile(normas, [75, 25]))) * 100.0, 1),
                corr_V_med=med([x['corr_V'] for x in rr]),
                atraso_ms_med=med([x['atraso_ms'] for x in rr]),
                dfc_hz_med=med([x['dfc_hz'] for x in rr]),
                tstar_app_ms_med=med([x['tstar_app_ms'] for x in rr]),
                corr_campo_med=med([x.get('corr_campo')
                                    for x in rr]))


def main():
    evj = json.load(open(EVJSON))
    fs = 1.0 / DT
    os.makedirs(os.path.join(E4, 'data'), exist_ok=True)

    # field corr of the elastic tier per config: paper's metrics_batch
    corr_art = {}
    for r in csv.DictReader(open(os.path.join(
            VF, 'RESULTS', 'data', 'metrics_batch.csv'))):
        if r['comp'] == 'V':
            corr_art[(r['evkey'], r['config'],
                      r['serial'])] = float(r['corr'])

    # parity with the paper's CSV (same recipe → Δ ~ rounding)
    art_csv = {}
    for r in csv.DictReader(open(os.path.join(
            VF, 'RESULTS', 'data', 'multires_analysis.csv'))):
        if r.get('corr_V'):
            art_csv[(r['evkey'], r['config'], r['station'])] = (
                float(r['corr_V']), float(r['ppv_ratio_raw']))

    sel_nomes = [e['nome'] for e in json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data',
        'section_selection.json')))['escolha']['estacoes']]

    out = dict(_schema='stage4/multires_visco v1',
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
        run_loc = os.path.join(E3, 'runs', RUN_LOCAL[ev])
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
            run_g = os.path.join(E3, 'runs', name)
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
                    # others = same order as the paper (gate 1.00000)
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
            lg = os.path.join(run_g, 'log_stage3.txt')
            if cel['visco'] is not None and os.path.exists(lg):
                m = re.findall(r'dat_visco_vm1\] CONCLU.DO em (\d+) s',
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

    pj = os.path.join(E4, 'data', 'multires_visco.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
