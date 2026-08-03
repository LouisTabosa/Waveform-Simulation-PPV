#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
run_analyze_pairs.py — 2D differential protocol: {elastic, visco} per pair
============================================================================

For each slice in RESULTS/stage1/slices/ (extract_slice2d.py):
  - runs the ELASTIC twin (taup=taus=tauo) and the VISCO twin (Q per
    lithology) with sfviscoe2drec: same mesh, same empirical STF
    (wav_stf_nt15001.rsf), srcmode=0 (sigma_zz), nb=30, dt=1e-4,
    nt=15001, single receiver at the real position;
  - differential metrics (ratios only — never absolute 2D amplitude):
      R_PPV = max|v_visco| / max|v_elast|          (Vz and Vx)
      t*_FD = slope of ln|Xv/Xe| at 4-30 Hz         (paper's recipe)
      delta_fc = visco centroid − elastic centroid
  - 1D predictions over the elastic FD trace (causal Futterman filter):
      R_futt(t*_ray)   — straight ray with per-lithology Q
      R_futt(t*_lei)   — measured global law t*(d) (Stage 0 used this)
  - gate 1→2 question: R_PPV(FD) ≈ R_futt(t*_lei) within ±30%?
    (if yes, the 2D heterogeneous path adds nothing beyond the
     1D filter => Stage 2 (custom 3D) unnecessary for PPV)

Usage (container):
  0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage1/run_analyze_pairs.py"
Writes only to 6.Viscoelastic_Analysis/RESULTS/stage1/.
============================================================================
"""
import json
import os
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from validate_homogeneous import (read_rsf, tstar_fit,      # noqa: E402
                              apply_filter, TAUO)

VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
BIN = os.path.join(VE, 'bin', 'sfviscoe2drec')
WAV = os.path.join(PROJ, '3.Source_STF', 'RESULTS', 'wav_stf_nt15001.rsf')
FAT = os.path.join(VE, 'RESULTS', 'stage1', 'slices')
OUT = os.path.join(VE, 'RESULTS', 'stage1')
DT, NT, NB = 1e-4, 15001, 30
BAND = (4.0, 30.0)


def ensure_wav_local():
    """copy of the STF with an ABSOLUTE in= (the original uses a relative
    in=, which RSF resolves against the cwd, not against the header)."""
    import re
    dst = os.path.join(OUT, 'data', 'wav_stf_local.rsf')
    if os.path.exists(dst):
        return dst
    txt = open(WAV, errors='ignore').read()
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(WAV), binf)
    n1 = int(re.findall(r'\bn1=(\d+)', txt)[-1])
    dat = np.fromfile(binf, dtype='<f4')[:n1]
    dat.astype('<f4').tofile(dst + '@')
    with open(dst, 'w') as f:
        f.write('wav local\nin="%s"\n' % os.path.abspath(dst + '@'))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=%d d1=%g o1=0\nn2=1\n' % (n1, DT))
    return dst


def centroid(x, fs):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1.0 / fs)
    m = (fr >= 1) & (fr <= 60)
    return float(np.sum(fr[m] * X[m]) / (np.sum(X[m]) + 1e-30))


def run_one(pdir, par, elastico):
    tag = 'el' if elastico else 'vi'
    vz_p = os.path.join(pdir, 'Vz_%s.rsf' % tag)
    if os.path.exists(vz_p) and 'in="' in open(vz_p,
                                               errors='ignore').read():
        return
    taup = os.path.join(pdir, 'tauo.rsf' if elastico else 'taup.rsf')
    taus = os.path.join(pdir, 'tauo.rsf' if elastico else 'taus.rsf')
    env = dict(os.environ)
    env['DATAPATH'] = pdir + os.sep
    cmd = ('%s < %s/vp.rsf vs=%s/vs.rsf rho=%s/rho.rsf taup=%s '
           'taus=%s tauo=%s/tauo.rsf wav=%s nb=%d nt=%d dt=%g '
           'srcmode=0 sx=%d sz=%d nr=1 rx=%d rz=%d verb=n '
           '> %s wavx=%s/Vx_%s.rsf'
           % (BIN, pdir, pdir, pdir, taup, taus, pdir,
              ensure_wav_local(), NB, NT, DT,
              par['sx'], par['sz'], par['rx'], par['rz'],
              vz_p, pdir, tag))
    subprocess.run(cmd, shell=True, check=True, env=env)


def main():
    fs = 1.0 / DT
    manifest = json.load(open(os.path.join(FAT, 'manifest.json')))
    rows = []
    for par in manifest:
        pdir = os.path.join(FAT, '%s_%s' % (par['ev'], par['st']))
        run_one(pdir, par, elastico=True)
        run_one(pdir, par, elastico=False)
        ze = read_rsf(os.path.join(pdir, 'Vz_el.rsf'))[0]
        zv = read_rsf(os.path.join(pdir, 'Vz_vi.rsf'))[0]
        xe = read_rsf(os.path.join(pdir, 'Vx_el.rsf'))[0]
        xv = read_rsf(os.path.join(pdir, 'Vx_vi.rsf'))[0]
        assert np.isfinite(ze).all() and np.isfinite(zv).all(), par
        r_ppv_z = float(np.max(np.abs(zv)) / np.max(np.abs(ze)))
        r_ppv_x = float(np.max(np.abs(xv)) / np.max(np.abs(xe)))
        ts_fd = float(tstar_fit(ze, zv, fs, band=BAND)[0])
        dfc = centroid(zv, fs) - centroid(ze, fs)
        preds = {}
        for nome, ts_ms in (('ray', par['tstar_ray_ms']),
                            ('lei', par['tstar_lei_ms']),
                            ('slope', par['tstar_slope_ms'])):
            zf = apply_filter(ze, fs, 1e-3 * ts_ms)
            preds[nome] = float(np.max(np.abs(zf))
                                / np.max(np.abs(ze)))
        rows.append(dict(par, r_ppv_z=round(r_ppv_z, 4),
                         r_ppv_x=round(r_ppv_x, 4),
                         tstar_fd_ms=round(1e3 * ts_fd, 2),
                         dfc_hz=round(dfc, 2),
                         r_futt_ray=round(preds['ray'], 4),
                         r_futt_lei=round(preds['lei'], 4),
                         r_futt_slope=round(preds['slope'], 4)))
        r = rows[-1]
        print('%s %s  SD %5.1f d %4.0f | R_PPV %.3f (x %.3f) | '
              't* FD %5.2f ray %5.2f lei %5.2f ms | futt ray %.3f '
              'lei %.3f' % (par['ev'], par['st'], par['sd'], par['d3d'],
                            r['r_ppv_z'], r['r_ppv_x'],
                            r['tstar_fd_ms'], par['tstar_ray_ms'],
                            par['tstar_lei_ms'], r['r_futt_ray'],
                            r['r_futt_lei']))

    # aggregates: FD vs 1D filter (gate 1→2) and per SD bin
    dex = lambda a, b: np.log10(np.array(a) / np.array(b))
    d_lei = dex([r['r_ppv_z'] for r in rows],
                [r['r_futt_lei'] for r in rows])
    d_ray = dex([r['r_ppv_z'] for r in rows],
                [r['r_futt_ray'] for r in rows])
    within = float(np.mean(np.abs(d_lei) <= np.log10(1.3)))
    agg = dict(
        n=len(rows),
        fd_vs_futt_lei=dict(med_dex=round(float(np.median(d_lei)), 3),
                            max_abs_dex=round(float(np.max(
                                np.abs(d_lei))), 3),
                            frac_within_30pct=round(within, 2)),
        fd_vs_futt_ray=dict(med_dex=round(float(np.median(d_ray)), 3)),
        r_ppv_near=round(float(np.median(
            [r['r_ppv_z'] for r in rows if r['sd'] < 10])), 3),
        r_ppv_far=round(float(np.median(
            [r['r_ppv_z'] for r in rows if r['sd'] >= 10])), 3))
    print('\nFD vs Futterman(t*_lei): median %+.3f dex, max |%.3f| '
          'dex, %d%% within ±30%%'
          % (agg['fd_vs_futt_lei']['med_dex'],
             agg['fd_vs_futt_lei']['max_abs_dex'], 100 * within))
    print('R_PPV median: near %.3f | far %.3f'
          % (agg['r_ppv_near'], agg['r_ppv_far']))

    with open(os.path.join(OUT, 'data', 'pair_differential.json'),
              'w') as f:
        json.dump(dict(pares=rows, agregados=agg), f, indent=2,
                  ensure_ascii=False)
    print('✓ pair_differential.json')

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    sds = [r['sd'] for r in rows]
    ax.semilogx(sds, [r['r_ppv_z'] for r in rows], 'o',
                label='FD visco/elastic (Vz)')
    ax.semilogx(sds, [r['r_futt_lei'] for r in rows], 's', mfc='none',
                label='Futterman t*(d) global law')
    ax.semilogx(sds, [r['r_futt_ray'] for r in rows], '^', mfc='none',
                label='Futterman t* ray (per-litho Q)')
    ax.axvline(10, color='k', ls=':', lw=1)
    ax.set_xlabel('SD = d/√m (m kg$^{-1/2}$)')
    ax.set_ylabel('PPV ratio visco/elastic')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title('Differential 2D pilot: does 1D t*(d) predict the '
                 'viscoelastic PPV effect?')
    ax = axes[1]
    ax.plot([r['tstar_ray_ms'] for r in rows],
            [r['tstar_fd_ms'] for r in rows], 'o')
    lim = [0, max(r['tstar_ray_ms'] for r in rows) * 1.25]
    ax.plot(lim, lim, 'k--', lw=1)
    ax.set_xlabel('t* ray prediction (ms)')
    ax.set_ylabel('t* measured from FD ratio (ms)')
    ax.grid(alpha=0.3)
    ax.set_title('Path-integrated t* vs FD')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figs', 'pair_differential.png'),
                dpi=150)
    print('✓ pair_differential.png')


if __name__ == '__main__':
    main()
