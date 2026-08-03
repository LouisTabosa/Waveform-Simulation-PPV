#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
figures_f8_3d.py — Stage 3: detailed figures of the 2023_F8 3D twins
============================================================================

Complements the single panel from analyze_f8_3d.py with 5 dedicated
figures (no new simulation; uses dat_* from the queue + field + JSONs
already ready):

 1. _ondas     : V waveforms field × elast vm0 (paper) × visco vm1,
                 per station (alignment and corr from the FROZEN CHAIN;
                 normalized traces — absolute amplitude is arbitrary);
 2. _ppv       : PPV vs distance — 4 twins (dense line) + stations +
                 FIELD (synthetic scaled by median global far-field
                 factor, like the escala_global from the 2.5D);
 3. _espectros : amplitude spectra per station (field × elast ×
                 visco vm1, common window of the frozen chain);
 4. _gather    : time sections of the dense line (elast vm1 × visco vm1,
                 same clip) — attenuation visible in the gather;
 5. _tstar_q   : t*(d) of the twins (SR/CFS 3D, SR 2.5D, t*_ray) + fitted
                 laws -> Q_ef panel per estimator.

Outputs: RESULTS/stage3/figs/analyze_f8_3d_{ondas,ppv,espectros,gather,
        tstar_q}.png + data/figures_f8_3d.json (scale, laws, Q)
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/figures_f8_3d.py"
============================================================================
"""
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from analyze_f8_3d import read_rsf, on_field                 # noqa: E402
from stage0_futterman_loao import band_filter                # noqa: E402
from stf_transfer import load_field                          # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
RUN = os.path.join(E3, 'runs', '2023_F8')
SEC2 = os.path.join(VE, 'RESULTS', 'stage2')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
FIGS = os.path.join(E3, 'figs')
DT = 1e-4
V_REF = 2500.0
TAGS = ('elast_vm0', 'visco_vm0', 'elast_vm1', 'visco_vm1')
COR = dict(elast_vm0='0.45', visco_vm0='tab:orange',
           elast_vm1='tab:blue', visco_vm1='tab:red')
ROT = dict(elast_vm0='elast vm0 (paper)', visco_vm0='visco vm0',
           elast_vm1='elast vm1', visco_vm1='visco vm1 (physical)')


def corr_shift(xf, xs, fs):
    """corr_frozen from stf_transfer, ALSO returning the
    shifted/polarized trace for plotting."""
    if np.max(np.abs(xs)) == 0:
        return 0.0, xs
    nref = int(0.06 * fs)
    xc = np.correlate(xf, xs, 'full')
    mid = len(xs) - 1
    sl = slice(mid - nref, mid + nref + 1)
    k = int(np.argmax(np.abs(xc[sl]))) - nref
    xs2 = np.roll(xs, k)
    if k > 0:
        xs2[:k] = 0.0
    elif k < 0:
        xs2[k:] = 0.0
    c = float(np.dot(xf, xs2) / (np.linalg.norm(xf)
                                 * np.linalg.norm(xs2) + 1e-30))
    if c < 0:
        return -c, -xs2
    return c, xs2


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    par3 = json.load(open(os.path.join(RUN, 'par3d.json')))
    recs = par3['receptores']
    fonte = par3['fonte']
    fs = 1.0 / DT
    dats = {t: read_rsf(os.path.join(RUN, 'dat_%s.rsf' % t))
            for t in TAGS}
    nt = dats['elast_vm0'].shape[0]
    t3 = np.arange(nt) * DT

    def vee(tag, i):
        return band_filter(-np.gradient(dats[tag][:, 0, i], DT), fs)

    sel = json.load(open(os.path.join(
        SEC2, 'data', 'section_selection.json')))['escolha']
    nomes = [e['nome'] for e in sel['estacoes']]
    campo = load_field(par3['evento'], json.load(open(EVJSON)))
    dens = [(i, m) for i, m in enumerate(recs) if m['tipo'] == 'densa']
    s_all = np.array([m['along_m'] for _, m in dens])

    def dist3(m):
        return float(np.sqrt((m['x_m'] - fonte['x_m']) ** 2 +
                             (m['y_m'] - fonte['y_m']) ** 2 +
                             (m['z_m'] - fonte['z_m']) ** 2))

    d_dens = np.array([dist3(m) for _, m in dens])
    d_est = np.array([recs[i]['dist3d_m'] for i in range(6)])
    out = {}

    # ================= 1. waveforms ====================================
    fig, axes = plt.subplots(6, 1, figsize=(11.5, 13), sharex=True)
    for k, nome in enumerate(nomes):
        ax = axes[k]
        fd = campo[nome]
        linhas = []
        for tag in ('elast_vm0', 'visco_vm1'):
            xf, xs, fsf = on_field(vee(tag, k), t3, fd)
            c, xsh = corr_shift(xf, xs, fsf)
            linhas.append((tag, c, xf, xsh, fsf))
        _, _, xf0, _, fsf0 = linhas[0]
        ax.plot(np.arange(len(xf0)) / fsf0,
                xf0 / (np.abs(xf0).max() + 1e-30), 'k', lw=0.9,
                label='field V')
        for (tag, c, _, xsh, fsf), off in zip(linhas, (-1.6, -3.2)):
            ax.plot(np.arange(len(xsh)) / fsf,
                    xsh / (np.abs(xsh).max() + 1e-30) + off,
                    color=COR[tag], lw=0.9,
                    label='%s (corr %.2f)' % (ROT[tag], c))
        ax.set_ylabel('%s\nd=%.0f m' % (nome, d_est[k]), fontsize=8)
        ax.set_yticks([])
        ax.legend(fontsize=7, loc='upper right', ncol=3)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel('t (s) — field clock (frozen chain window; '
                        'normalized traces)')
    axes[0].set_title('2023_F8 — V waveforms: field × paper elastic '
                      '× viscoelastic (physical surface)')
    fig.tight_layout()
    p1 = os.path.join(FIGS, 'analyze_f8_3d_ondas.png')
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print('✓ %s' % p1)

    # ================= 2. PPV vs distance ==============================
    ppv_d = {t: np.array([np.abs(vee(t, i)).max() for i, _ in dens])
             for t in TAGS}
    ppv_e = {t: np.array([np.abs(vee(t, i)).max() for i in range(6)])
             for t in TAGS}
    ppv_campo = np.array([np.abs(campo[n]['V']).max() for n in nomes])
    far = d_est >= 100
    esc = float(np.median(ppv_campo[far] /
                          ppv_e['visco_vm1'][far]))
    out['escala_global_mmps'] = esc
    mo = np.argsort(d_dens)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 8.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    for t in TAGS:
        a1.loglog(d_dens[mo], esc * ppv_d[t][mo], '-', color=COR[t],
                  lw=1.1, label=ROT[t])
    a1.loglog(d_est, ppv_campo, 'k*', ms=12, label='field (PPV V)')
    for t in ('elast_vm0', 'visco_vm1'):
        a1.loglog(d_est, esc * ppv_e[t], 'o', color=COR[t], ms=5,
                  mfc='none')
    a1.set_ylabel('PPV V (mm/s; synthetic × global scale %.3g)' % esc)
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3, which='both')
    a1.set_title('2023_F8 — PPV vs distance: 3D twins + field '
                 '(median global far-field scale, as in the 2.5D)')
    for vm in ('vm0', 'vm1'):
        a2.semilogx(d_dens[mo],
                    (ppv_d['visco_' + vm] / ppv_d['elast_' + vm])[mo],
                    '-', color=COR['visco_' + vm], lw=1.2,
                    label='v/e ratio ' + vm)
    a2.axhline(1.0, color='0.6', lw=0.8)
    a2.set_xlabel('source-receiver 3D distance (m)')
    a2.set_ylabel('visco/elast')
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, which='both')
    fig.tight_layout()
    p2 = os.path.join(FIGS, 'analyze_f8_3d_ppv.png')
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print('✓ %s (global scale = %.3g)' % (p2, esc))

    # ================= 3. spectra =======================================
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    for k, nome in enumerate(nomes):
        ax = axes.ravel()[k]
        fd = campo[nome]
        curvas = {}
        for tag in ('elast_vm0', 'visco_vm1'):
            xf, xs, fsf = on_field(vee(tag, k), t3, fd)
            nf = int(2 ** np.ceil(np.log2(2 * len(xf))))
            fr = np.fft.rfftfreq(nf, 1.0 / fsf)
            curvas[tag] = (fr, np.abs(np.fft.rfft(
                xs * np.hanning(len(xs)), nf)))
        F = np.abs(np.fft.rfft(xf * np.hanning(len(xf)), nf))
        ax.plot(fr, F / F.max(), 'k', lw=1.2, label='field')
        for tag, (frt, A) in curvas.items():
            ax.plot(frt, A / A.max(), color=COR[tag], lw=1.0,
                    label=ROT[tag])
        ax.set_xlim(0, 30)
        ax.set_title('%s (d=%.0f m)' % (nome, d_est[k]), fontsize=9)
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7)
        if k >= 3:
            ax.set_xlabel('f (Hz)')
        if k % 3 == 0:
            ax.set_ylabel('|A(f)| normalized')
    fig.suptitle('2023_F8 — V spectra per station (frozen chain '
                 'window): visco removes high f, but the field is '
                 '4,8–7,5 Hz — SOURCE gap', fontsize=10)
    fig.tight_layout()
    p3 = os.path.join(FIGS, 'analyze_f8_3d_espectros.png')
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    print('✓ %s' % p3)

    # ================= 4. dense line gather =============================
    mpos = s_all >= 25
    idx_pos = [i for (i, m), keep in zip(dens, mpos) if keep]
    s_pos = s_all[mpos]
    G = {}
    for t in ('elast_vm1', 'visco_vm1'):
        G[t] = np.array([vee(t, i) for i in idx_pos]).T   # (nt, ns)
    clip = np.percentile(np.abs(G['elast_vm1']), 97)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    for ax, t in zip(axes, ('elast_vm1', 'visco_vm1')):
        ax.imshow(G[t], aspect='auto', cmap='seismic',
                  vmin=-clip, vmax=clip,
                  extent=[s_pos[0], s_pos[-1], t3[-1], 0])
        ax.set_xlabel('s (m)')
        ax.set_title(ROT[t])
        ax.set_ylim(1.2, 0.0)
    axes[0].set_ylabel('t (s)')
    fig.suptitle('2023_F8 — dense line (V, band 2-40 Hz, SAME clip): '
                 'coda and surface attenuation with distance',
                 fontsize=10)
    fig.tight_layout()
    p4 = os.path.join(FIGS, 'analyze_f8_3d_gather.png')
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    print('✓ %s' % p4)

    # ================= 5. t*(d) and Q_ef ================================
    ana = json.load(open(os.path.join(E3, 'data',
                                      'analyze_f8_3d.json')))['tstar']
    q25 = json.load(open(os.path.join(SEC2, 'data',
                                      'q_sr_vs_cfs.json')))['gemeos']
    s_q3 = np.array(ana['s_m'])
    d_q3 = np.interp(s_q3, s_all[np.argsort(s_all)],
                     d_dens[np.argsort(s_all)])
    s_q2 = np.array(q25['refs']['s_m'])
    d_q2 = np.array(q25['refs']['d_m'])
    ray = np.array(q25['refs']['tstar_ray_ms'], float)
    nn = lambda v: np.array([np.nan if x is None else x for x in v])

    series = [('SR 3D vm1', d_q3, nn(ana['sr_vm1']), 'tab:red', 'o'),
              ('CFS 3D vm1', d_q3, nn(ana['cfs_vm1']), 'tab:blue', 's'),
              ('SR 2.5D vm1', d_q2,
               nn(q25['curvas']['vm1']['sr']), 'orange', '^')]
    leis = {}
    for rot, dd, tt_ms, cor, mk in series + [('t*_ray', d_q2, ray,
                                              'k', None)]:
        m = (dd >= 100) & np.isfinite(tt_ms)
        c1, c0 = np.polyfit(dd[m], 1e-3 * tt_ms[m], 1)
        leis[rot] = dict(kappa_ms=round(1e3 * c0, 2),
                         dtstar_dd=float(c1),
                         Q_ef=round(1.0 / (c1 * V_REF), 1)
                         if c1 > 0 else None, n=int(m.sum()))
    out['leis_tstar_d'] = leis

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2),
                                 gridspec_kw=dict(width_ratios=[2, 1]))
    a1.plot(d_q2, ray, 'k-', lw=1.8, label='t*_ray (imposed medium)')
    xx = np.linspace(100, 600, 20)
    for rot, dd, tt_ms, cor, mk in series:
        a1.plot(dd, tt_ms, mk, color=cor, ms=3.5, alpha=0.45)
        L = leis[rot]
        a1.plot(xx, L['kappa_ms'] + 1e3 * L['dtstar_dd'] * xx, '-',
                color=cor, lw=1.6,
                label='%s: Q=%s' % (rot, L['Q_ef']))
    a1.set_xlabel('3D distance (m)')
    a1.set_ylabel('t* (ms)')
    a1.set_ylim(-8, 45)
    a1.set_title('t*(d) of the twins — group window (laws at d>=100 m)')
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)

    rotulos = ['t*_ray'] + [r for r, *_ in series]
    qq = [leis[r]['Q_ef'] for r in rotulos]
    cores = ['k', 'tab:red', 'tab:blue', 'orange']
    a2.bar(np.arange(len(rotulos)), qq, 0.6, color=cores)
    for i, q in enumerate(qq):
        a2.text(i, q + 0.2, '%.1f' % q, ha='center', fontsize=9)
    a2.set_xticks(np.arange(len(rotulos)))
    a2.set_xticklabels(rotulos, fontsize=7, rotation=20)
    a2.set_ylabel('Q_ef (v_ref = 2500 m/s)')
    a2.set_title('Q_ef per estimator')
    a2.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    p5 = os.path.join(FIGS, 'analyze_f8_3d_tstar_q.png')
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    print('✓ %s' % p5)
    for r in rotulos:
        L = leis[r]
        print('  law %-12s: kappa=%5.1f ms dt*/dd=%.2e -> Q_ef=%s '
              '(n=%d)' % (r, L['kappa_ms'], L['dtstar_dd'], L['Q_ef'],
                          L['n']))

    with open(os.path.join(E3, 'data', 'figures_f8_3d.json'),
              'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ figures_f8_3d.json')


if __name__ == '__main__':
    main()
