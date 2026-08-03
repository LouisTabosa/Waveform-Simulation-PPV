#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
ratio_vs_futterman.py — Stage 2: SECTION visco/elastic ratio vs the 1D
Futterman prediction, station by station
============================================================================

Closes the loop with Stage 0/1: in the 2.5D section with topography and
surface waves, is the visco/elastic PPV ratio still the 1D t* operator?

Per station (two surface modes: vm0 = 3D family, vm1 = physical):
  r_FD      = PPV_V(visco)/PPV_V(elast), 2-40 Hz band;
  r_futt    = PPV(elast ⊗ Futterman(t*))/PPV(elast), with
              t*_lei  = kappa_s + (dt*/dd)·d   (GLOBAL law, qef_filter)
              t*_ray  = integral ds/(Vs·Qs) along the straight IN-SECTION
                        ray;
  versions NORMALIZED by the source plateau (median of the ratio on the
  dense line at 25-80 m) — the source-side factor (V2) is not path and
  Futterman does not model it.

Outputs: RESULTS/stage2/data/ratio_vs_futterman.json
         RESULTS/stage2/figs/ratio_vs_futterman.png

Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage2/ratio_vs_futterman.py"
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
sys.path.insert(0, VE)
from stage0_futterman_loao import band_filter                # noqa: E402

SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)
QEF = os.path.join(PROJ, '5.Elastic_Analysis',
                   'RESULTS', 'data', 'qef_filter.json')
DT = 1e-4


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    n3 = int((re.findall(r'\bn3=(\d+)', txt) or ['1'])[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(n3, g('2'), g('1'))


# source: validate_homogeneous.py / qef_filter.py — minimum-phase Futterman
def futterman_min_phase(nfft, fs, tstar):
    f_full = np.fft.fftfreq(nfft, 1.0 / fs)
    lnA = -np.pi * np.abs(f_full) * tstar
    cep = np.fft.ifft(lnA).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def apply_filter(x, fs, tstar):
    n = int(2 ** np.ceil(np.log2(len(x) * 2)))
    Fm = futterman_min_phase(n, fs, tstar)
    return np.fft.irfft(np.fft.rfft(x, n) * Fm)[:len(x)]


def main():
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data', 'section_selection.json')))['escolha']
    leis = json.load(open(QEF))['leis']['GLOBAL']
    fs = 1.0 / DT
    zsrc = par['fonte']['z_grid_m']
    xsrc = par['fonte']['x_grid_m']
    s0 = par['s_range_m'][0]

    # grids for t*_ray in-section (1 m)
    # write_rsf saves n1=z, n2=x -> reshape (1, nx, nz)[0] = (nx, nz)
    vsg = read_rsf(os.path.join(SEC, 'vs.rsf'))[0]
    idg = read_rsf(os.path.join(SEC, 'id.rsf'))[0]
    oz = par['oz_m']
    alfa = par['alfa']
    LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}
    qs_of = {i: alfa * v for i, v in LITO_VS.items()}

    # topo (z index of the 1st rock) per column — to clamp the ray
    ktopo = np.array([np.nonzero(np.round(idg[j]) > 0)[0][0]
                      if (np.round(idg[j]) > 0).any() else 0
                      for j in range(idg.shape[0])])

    def tstar_ray(xr, zr):
        """straight ray CLAMPED below the topo (on a downward slope the
        straight segment would pass through AIR; the physical path
        hugs the surface — uses the local cap, length of the straight
        segment)."""
        d = float(np.hypot(xr - xsrc, zr - zsrc))
        nseg = max(2, int(2 * d))
        tt = np.linspace(0.0, 1.0, nseg)
        xs = xsrc + tt * (xr - xsrc)
        zs = zsrc + tt * (zr - zsrc)
        jj = np.clip(np.round(xs).astype(int), 0, vsg.shape[0] - 1)
        kk = np.clip(np.round(zs - oz).astype(int), 0, vsg.shape[1] - 1)
        kk = np.maximum(kk, ktopo[jj] + 1)          # clamp below the topo
        kk = np.clip(kk, 0, vsg.shape[1] - 1)
        ids = np.round(idg[jj, kk]).astype(int)
        vs = vsg[jj, kk]
        qs = np.vectorize(lambda i: qs_of.get(i, qs_of[3]))(ids)
        m = vs > 0
        seg = d / nseg
        return float(np.sum(seg / (vs[m] * qs[m]))), d

    dats = {vm: {t: read_rsf(os.path.join(SEC, 'dat_%s.rsf' % tag))
                 for t, tag in (('e', 'elast' + suf), ('v', 'visco' + suf))}
            for vm, suf in (('vm0', ''), ('vm1', '_v1'))}

    # source plateau per mode (dense line 25-80 m)
    recs = par['receptores']
    plato = {}
    for vm in ('vm0', 'vm1'):
        rr = []
        for i, m in enumerate(recs):
            if m['tipo'] != 'densa' or not (25 <= m['along_m'] <= 80):
                continue
            ve = band_filter(-np.gradient(dats[vm]['e'][:, 0, i], DT), fs)
            vv = band_filter(-np.gradient(dats[vm]['v'][:, 0, i], DT), fs)
            rr.append(np.abs(vv).max() / np.abs(ve).max())
        plato[vm] = float(np.median(rr))
    print('source plateaus: vm0=%.3f vm1=%.3f' % (plato['vm0'],
                                                  plato['vm1']))

    out = []
    for i, e in enumerate(sel['estacoes']):
        xr, zr = e['along_m'] - s0, e['z_secao_m']
        ts_ray, d_ray = tstar_ray(xr, zr)
        ts_lei = max(0.0, leis['kappa_s'] + leis['dtstar_dd'] * d_ray)
        row = dict(estacao=e['nome'], d_m=round(d_ray, 1),
                   tstar_ray_ms=round(1e3 * ts_ray, 2),
                   tstar_lei_ms=round(1e3 * ts_lei, 2))
        for vm in ('vm0', 'vm1'):
            xe = band_filter(-np.gradient(dats[vm]['e'][:, 0, i], DT), fs)
            xv = band_filter(-np.gradient(dats[vm]['v'][:, 0, i], DT), fs)
            r_fd = float(np.abs(xv).max() / np.abs(xe).max())
            # Futterman applied to the section's OWN elastic trace
            xe_raw = -np.gradient(dats[vm]['e'][:, 0, i], DT)
            r_f = {}
            for nm, ts in (('lei', ts_lei), ('ray', ts_ray)):
                xf = band_filter(apply_filter(xe_raw, fs, ts), fs)
                r_f[nm] = float(np.abs(xf).max() / np.abs(xe).max())
            row['r_fd_' + vm] = round(r_fd, 3)
            row['r_futt_lei_' + vm] = round(r_f['lei'], 3)
            row['r_futt_ray_' + vm] = round(r_f['ray'], 3)
            row['dex_vs_lei_norm_' + vm] = round(float(
                np.log10((r_fd / plato[vm]) / r_f['lei'])), 3)
            row['dex_vs_ray_norm_' + vm] = round(float(
                np.log10((r_fd / plato[vm]) / r_f['ray'])), 3)
        out.append(row)
        print('%s d=%3.0f t*ray=%5.1f t*lei=%5.1f | vm1: FD=%.3f '
              'FD/plateau=%.3f futt_lei=%.3f futt_ray=%.3f | dex(lei)=%+.3f'
              % (row['estacao'], d_ray, row['tstar_ray_ms'],
                 row['tstar_lei_ms'], row['r_fd_vm1'],
                 row['r_fd_vm1'] / plato['vm1'], row['r_futt_lei_vm1'],
                 row['r_futt_ray_vm1'], row['dex_vs_lei_norm_vm1']))

    res = dict(_comment=('razão visco/elástico da seção vs Futterman 1D. '
                         'Normalização pelo platô de fonte (linha densa '
                         '25-80 m) porque o fator do lado da fonte (V2) '
                         'não é caminho.'),
               plato_fonte=plato, estacoes=out,
               mediana_dex_lei_vm1=round(float(np.median(
                   [x['dex_vs_lei_norm_vm1'] for x in out])), 3),
               mediana_dex_ray_vm1=round(float(np.median(
                   [x['dex_vs_ray_norm_vm1'] for x in out])), 3),
               max_abs_dex_ray_vm1=round(float(np.max(np.abs(
                   [x['dex_vs_ray_norm_vm1'] for x in out]))), 3))
    pj = os.path.join(OUT_DADOS, 'ratio_vs_futterman.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)
    print('median dex vs lei (vm1, norm.): %+.3f | vs ray: %+.3f '
          '(max |dex| ray %.3f)'
          % (res['mediana_dex_lei_vm1'], res['mediana_dex_ray_vm1'],
             res['max_abs_dex_ray_vm1']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    dd = [x['d_m'] for x in out]
    ax.plot(dd, [x['r_fd_vm1'] / plato['vm1'] for x in out], 'ro-',
            label='FD vm1 / source plateau (%.2f)' % plato['vm1'])
    ax.plot(dd, [x['r_fd_vm0'] / plato['vm0'] for x in out], 'rs--',
            alpha=0.5, label='FD vm0 / plateau (%.2f)' % plato['vm0'])
    ax.plot(dd, [x['r_futt_ray_vm1'] for x in out], 'k^-',
            label='Futterman(t*_ray in-section)')
    ax.plot(dd, [x['r_futt_lei_vm1'] for x in out], 'bv-',
            label='Futterman(t*_lei global)')
    for x in out:
        ax.annotate(x['estacao'], (x['d_m'], x['r_fd_vm1'] /
                                   plato['vm1']),
                    fontsize=7, xytext=(3, 4), textcoords='offset points')
    ax.set_xlabel('in-section source→station distance (m)')
    ax.set_ylabel('PPV V ratio (path; source plateau removed)')
    ax.set_title('2.5D Section 2023_F8 — visco/elastic ratio vs '
                 '1D Futterman operator')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)
    fig.tight_layout()
    pf = os.path.join(OUT_FIGS, 'ratio_vs_futterman.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
