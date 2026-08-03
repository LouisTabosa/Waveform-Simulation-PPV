#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
compare_dx.py — Stage 2: dx=1 m vs dx=0.5 m mesh convergence
============================================================================

Compares the PRODUCTION twins (vacmode=1) on the two grids (dx=1,
dt=1e-4 vs dx=0.5, dt=5e-5; same physics, same resampled STF, 30 m
sponge):

  - per station: corr (V trace, 2-40 band, dx05 resampled to 1e-4)
    and PPV ratio dx05/dx1 (elast and visco);
  - dense line: PPV(s) on both grids + visco/elast ratio on both;
  - verdict: median and maximum deviation of PPV and of the ratio (dex).

Outputs: RESULTS/stage2/data/compare_dx.json
         RESULTS/stage2/figs/compare_dx.png

Usage: 0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage2/compare_dx.py"
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, VE)
from stage0_futterman_loao import band_filter                # noqa: E402

S1 = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
S05 = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8_dx05')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)


def read_dat(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d3 = float(re.findall(r'\bd3=([-\d.eE+]+)', txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return (np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'),
                                                   g('1')), d3)


def main():
    par1 = json.load(open(os.path.join(S1, 'par.json')))
    dats = {}
    for dx, base in (('dx1', S1), ('dx05', S05)):
        for tw in ('elast_v1', 'visco_v1'):
            dats[(dx, tw)] = read_dat(os.path.join(base,
                                                   'dat_%s.rsf' % tw))
    n_est = par1['n_estacoes']
    recs = par1['receptores']

    def vee(key, i):
        d, dt = dats[key]
        v = -np.gradient(d[:, 0, i], dt)
        return band_filter(v, 1.0 / dt), dt

    # ---- stations ------------------------------------------------------
    est = []
    for i in range(n_est):
        row = dict(estacao=recs[i]['nome'])
        for tw in ('elast_v1', 'visco_v1'):
            v1, dt1 = vee(('dx1', tw), i)
            v5, dt5 = vee(('dx05', tw), i)
            t1 = np.arange(len(v1)) * dt1
            v5r = np.interp(t1, np.arange(len(v5)) * dt5, v5)
            cc = float(np.corrcoef(v1, v5r)[0, 1])
            rp = float(np.abs(v5r).max() / np.abs(v1).max())
            row['corr_' + tw] = round(cc, 4)
            row['ppv05_ppv1_' + tw] = round(rp, 3)
        r1 = row['ppv05_ppv1_visco_v1'] / row['ppv05_ppv1_elast_v1']
        row['dex_razao'] = round(float(np.log10(r1)), 3)
        est.append(row)
        print('%s: corr e/v = %.4f/%.4f | PPV05/PPV1 e/v = %.3f/%.3f | '
              'Δratio = %+.3f dex'
              % (row['estacao'], row['corr_elast_v1'],
                 row['corr_visco_v1'], row['ppv05_ppv1_elast_v1'],
                 row['ppv05_ppv1_visco_v1'], row['dex_razao']))

    # ---- dense line ---------------------------------------------------
    dens_i = [i for i, m in enumerate(recs) if m['tipo'] == 'densa']
    s_arr, ppv, raz = [], {k: [] for k in ('e1', 'v1', 'e5', 'v5')}, {}
    for i in dens_i:
        m = recs[i]
        if abs(m['along_m']) < 20:
            continue
        s_arr.append(m['along_m'])
        for key, tag in (('e1', ('dx1', 'elast_v1')),
                         ('v1', ('dx1', 'visco_v1')),
                         ('e5', ('dx05', 'elast_v1')),
                         ('v5', ('dx05', 'visco_v1'))):
            v, _ = vee(tag, i)
            ppv[key].append(float(np.abs(v).max()))
    s_arr = np.array(s_arr)
    for k in ppv:
        ppv[k] = np.array(ppv[k])
    raz1 = ppv['v1'] / ppv['e1']
    raz5 = ppv['v5'] / ppv['e5']
    dexppv_e = np.log10(ppv['e5'] / ppv['e1'])
    dexppv_v = np.log10(ppv['v5'] / ppv['v1'])
    dexraz = np.log10(raz5 / raz1)

    res = dict(
        estacoes=est,
        linha_densa=dict(
            med_abs_dex_ppv_elast=round(float(np.median(
                np.abs(dexppv_e))), 3),
            med_abs_dex_ppv_visco=round(float(np.median(
                np.abs(dexppv_v))), 3),
            max_abs_dex_ppv=round(float(np.max(np.abs(
                np.r_[dexppv_e, dexppv_v]))), 3),
            med_abs_dex_razao=round(float(np.median(np.abs(dexraz))), 3),
            max_abs_dex_razao=round(float(np.max(np.abs(dexraz))), 3)))
    pj = os.path.join(OUT_DADOS, 'compare_dx.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    ld = res['linha_densa']
    print('dense line: |dex PPV| med e/v = %.3f/%.3f (max %.3f); '
          '|dex ratio| med = %.3f (max %.3f)'
          % (ld['med_abs_dex_ppv_elast'], ld['med_abs_dex_ppv_visco'],
             ld['max_abs_dex_ppv'], ld['med_abs_dex_razao'],
             ld['max_abs_dex_razao']))
    print('✓ %s' % pj)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    a1.loglog(s_arr, ppv['e1'], 'k-', lw=1, label='elast dx=1')
    a1.loglog(s_arr, ppv['e5'], 'k--', lw=1, label='elast dx=0.5')
    a1.loglog(s_arr, ppv['v1'], 'r-', lw=1, label='visco dx=1')
    a1.loglog(s_arr, ppv['v5'], 'r--', lw=1, label='visco dx=0.5')
    a1.set_ylabel('raw PPV V (FD units)')
    a1.legend(fontsize=8)
    a1.set_title('Mesh convergence — section 2023_F8 (vacmode=1)')
    a2.semilogx(s_arr, raz1, 'm-', lw=1, label='ratio v/e dx=1')
    a2.semilogx(s_arr, raz5, 'm--', lw=1, label='ratio v/e dx=0.5')
    a2.set_xlabel('s (m)')
    a2.set_ylabel('visco/elast')
    a2.legend(fontsize=8)
    fig.tight_layout()
    pf = os.path.join(OUT_FIGS, 'compare_dx.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
