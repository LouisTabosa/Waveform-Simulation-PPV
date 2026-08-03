#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_section25d.py — Stage 2: production analysis of the 2023_F8
section
============================================================================

Consumes the PRODUCTION twins (vacmode=1, physical surface) and delivers:

  1. PPV(s) on the dense line, 2.5D-corrected (line→point):
     - GEOMETRIC regime = decay of the elastic twin;
     - INELASTIC regime = visco/elastic ratio (independent of the
       correction);
     - field PPV from the 6 stations overlaid (single global scale).
  2. Seismograms per station: field (V, Long) vs visco vs elastic
     (2-40 Hz band from the frozen chain; envelope alignment).
  3. Spectra per station + fc centroids (field vs twins).
  4. Wavefield snapshots (wfl, uz) with topography.

Outputs: RESULTS/stage2/data/analyze_section25d.json
         RESULTS/stage2/figs/{secao_ppv_s,secao_sismogramas,
                              secao_espectros,secao_snapshots}.png

Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage2/analyze_section25d.py"
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, VE)
from correct25d import corrige_25d, c_ef_envelope            # noqa: E402
from stage0_futterman_loao import (load_field_for,           # noqa: E402
                                   band_filter, centroid)

SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)
PROJ = os.path.abspath(os.path.join(VE, '..'))
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')

DT = 1e-4
TAG_E, TAG_V = 'elast_v1', 'visco_v1'     # production = vacmode 1


def read_dat(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))


def read_wfl(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    d4 = float(re.findall(r'\bd4=([-\d.eE+]+)', txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    a = np.fromfile(binf, dtype='<f4').reshape(
        g('4'), g('3'), g('2'), g('1'))       # (nt, comp, x, z)
    return a, d4


def alinha(a, b, fs, busca_s=1.0):
    """lag of b relative to a via envelope (xcorr), returns shifted b."""
    n = min(len(a), len(b))
    ea = np.abs(np.fft.ifft(np.fft.fft(a[:n]) * 0 + np.fft.fft(a[:n])))
    # simple envelope: |hilbert| via analytic signal
    def env(x):
        nf = int(2 ** np.ceil(np.log2(2 * len(x))))
        X = np.fft.fft(x, nf)
        h = np.zeros(nf)
        h[0] = 1
        h[1:nf // 2] = 2
        h[nf // 2] = 1
        return np.abs(np.fft.ifft(X * h)[:len(x)])
    ea, eb = env(a[:n]), env(b[:n])
    nb = int(busca_s * fs)
    cc = np.correlate(ea, eb, 'full')
    mid = n - 1
    sl = cc[mid - nb:mid + nb + 1]
    lag = int(np.argmax(sl)) - nb
    out = np.zeros_like(b[:n])
    if lag >= 0:
        out[lag:] = b[:n - lag]
    else:
        out[:n + lag] = b[-lag:n]
    return out, lag


def main():
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data', 'section_selection.json')))['escolha']
    de = read_dat(os.path.join(SEC, 'dat_%s.rsf' % TAG_E))
    dv = read_dat(os.path.join(SEC, 'dat_%s.rsf' % TAG_V))
    nt = de.shape[0]
    fs = 1.0 / DT
    t = np.arange(nt) * DT
    zsrc = par['fonte']['z_grid_m']
    recs = par['receptores']
    n_est = par['n_estacoes']

    # ---- field (frozen chain) -------------------------------------
    ev_cfg = json.load(open(EVJSON))
    campo = load_field_for(par['evento'], ev_cfg)

    # ---- PPV(s) on the dense line ----------------------------------------
    dens = [(i, m) for i, m in enumerate(recs) if m['tipo'] == 'densa']
    s_arr, ppv_e, ppv_v = [], [], []
    for i, m in dens:
        r = float(np.hypot(m['along_m'], m['z_secao_m'] - zsrc))
        if r < 20:
            continue
        ve = -np.gradient(de[:, 0, i], DT)
        vv = -np.gradient(dv[:, 0, i], DT)
        cef = c_ef_envelope(ve, DT, r)
        ve25 = band_filter(corrige_25d(ve, DT, r, cef), fs)
        vv25 = band_filter(corrige_25d(vv, DT, r, cef), fs)
        s_arr.append(m['along_m'])
        ppv_e.append(float(np.abs(ve25).max()))
        ppv_v.append(float(np.abs(vv25).max()))
    s_arr = np.array(s_arr)
    ppv_e = np.array(ppv_e)
    ppv_v = np.array(ppv_v)
    razao = ppv_v / ppv_e

    # ---- stations: 2.5D synthetic vs field ----------------------------
    est_out = []
    tracos = {}
    for i in range(n_est):
        e = sel['estacoes'][i]
        nome = e['nome']
        r = e['dist3d_m']
        ve = -np.gradient(de[:, 0, i], DT)
        vv = -np.gradient(dv[:, 0, i], DT)
        re_ = np.gradient(de[:, 1, i], DT)
        rv_ = np.gradient(dv[:, 1, i], DT)
        cef = c_ef_envelope(ve, DT, r)
        sV_e = band_filter(corrige_25d(ve, DT, r, cef), fs)
        sV_v = band_filter(corrige_25d(vv, DT, r, cef), fs)
        sR_e = band_filter(corrige_25d(re_, DT, r, cef), fs)
        sR_v = band_filter(corrige_25d(rv_, DT, r, cef), fs)
        reg = campo.get(nome)
        row = dict(estacao=nome, r_m=r, c_ef=round(cef, 1),
                   ppv_syn_V_elast=float(np.abs(sV_e).max()),
                   ppv_syn_V_visco=float(np.abs(sV_v).max()),
                   razao_visco_elast_V=round(float(
                       np.abs(sV_v).max() / np.abs(sV_e).max()), 3),
                   fc_syn_elast=round(centroid(sV_e, fs), 2),
                   fc_syn_visco=round(centroid(sV_v, fs), 2))
        if reg is not None:
            fsf = reg['fs']
            tf = reg['t'] - reg['t'][0]
            interp = lambda x: np.interp(tf, t, x, left=0.0, right=0.0)
            iV_v, iV_e = interp(sV_v), interp(sV_e)
            iR_v = interp(sR_v)
            fV = reg['V']
            aV_v, lag_v = alinha(fV, iV_v, fsf)
            aV_e, _ = alinha(fV, iV_e, fsf)
            aR_v, _ = alinha(reg['Lg'], iR_v, fsf)
            ccRv = np.corrcoef(reg['Lg'], aR_v)[0, 1]
            row.update(
                ppv_field_V=float(np.abs(fV).max()),
                ppv_field_R=float(np.abs(reg['Lg']).max()),
                corr_V_visco=round(float(np.corrcoef(fV, aV_v)[0, 1]), 3),
                corr_V_elast=round(float(np.corrcoef(fV, aV_e)[0, 1]), 3),
                corr_R_visco=round(float(abs(ccRv)), 3),
                lag_s=round(lag_v / fsf, 3),
                fc_field=round(centroid(fV, fsf), 2),
                escala_V_visco=float(np.abs(fV).max() /
                                     np.abs(sV_v).max()),
                escala_V_elast=float(np.abs(fV).max() /
                                     np.abs(sV_e).max()))
            tracos[nome] = (tf, fV, aV_v, aV_e, fsf)
        est_out.append(row)

    com_campo = [x for x in est_out if 'escala_V_visco' in x]
    esc_v = float(np.median([x['escala_V_visco'] for x in com_campo]))
    esc_e = float(np.median([x['escala_V_elast'] for x in com_campo]))
    for x in com_campo:
        x['residuo_V_visco'] = round(x['escala_V_visco'] / esc_v, 3)
        x['residuo_V_elast'] = round(x['escala_V_elast'] / esc_e, 3)

    out = dict(
        _comment=('Produção 2.5D (vacmode=1). PPV em unidades do FD '
                  'x correção 2.5D; comparação com campo via escala '
                  'global única por gêmeo (mediana das estações).'),
        tags=dict(elast=TAG_E, visco=TAG_V),
        escala_global_V=dict(visco=esc_v, elast=esc_e),
        estacoes=est_out,
        linha_densa=dict(s_m=s_arr.tolist(),
                         ppv_elast=ppv_e.tolist(),
                         ppv_visco=ppv_v.tolist(),
                         razao_visco_elast=razao.tolist()))
    pj = os.path.join(OUT_DADOS, 'analyze_section25d.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)

    # ================== figures ==================
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # (1) PPV(s)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    a1.loglog(s_arr, esc_e * ppv_e, 'k-', lw=1.2,
              label='elastic ×%.3g (geometric+conversions)' % esc_e)
    a1.loglog(s_arr, esc_v * ppv_v, 'r-', lw=1.2,
              label='visco ×%.3g (+inelastic, Qs 11.5–13.4)' % esc_v)
    for x in com_campo:
        a1.loglog(x['r_m'], x['ppv_field_V'], 'b^', ms=8)
    a1.loglog([], [], 'b^', label='field (V, 6 stations)')
    a1.set_ylabel('PPV V (mm/s, single global scale)')
    a1.legend(fontsize=8)
    a1.set_title('2.5D Section 2023_F8 — PPV along the surface')
    a2.semilogx(s_arr, razao, 'm-', lw=1.2)
    a2.set_ylabel('visco/elastic')
    a2.set_xlabel('s along the section (m)')
    a2.axhline(1.0, color='0.6', lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, 'secao_ppv_s.png'), dpi=150)

    # (2) V seismograms per station
    if tracos:
        fig, axs = plt.subplots(len(tracos), 1, figsize=(11, 2 * len(tracos)),
                                sharex=True, squeeze=False)
        for ax, (nome, (tf, fV, aV_v, aV_e, fsf)) in zip(
                axs[:, 0], tracos.items()):
            nrm = np.abs(fV).max()
            ax.plot(tf, fV / nrm, 'b', lw=0.7, label='field V')
            ax.plot(tf, esc_v * aV_v / nrm, 'r', lw=0.7, alpha=0.8,
                    label='visco 2.5D × scale')
            ax.plot(tf, esc_e * aV_e / nrm, 'k', lw=0.6, alpha=0.5,
                    label='elastic 2.5D × scale')
            x = next(x for x in com_campo if x['estacao'] == nome)
            ax.set_ylabel(nome, fontsize=8)
            ax.text(0.99, 0.9, 'corr visco=%.2f elast=%.2f'
                    % (x['corr_V_visco'], x['corr_V_elast']),
                    ha='right', va='top', transform=ax.transAxes,
                    fontsize=7)
        axs[0, 0].legend(fontsize=7, ncol=3)
        axs[-1, 0].set_xlabel('t (s)')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIGS, 'secao_sismogramas.png'), dpi=150)

    # (3) V spectra per station
    if tracos:
        fig, axs = plt.subplots(2, 3, figsize=(12, 6), squeeze=False)
        for ax, (nome, (tf, fV, aV_v, aV_e, fsf)) in zip(
                axs.ravel(), tracos.items()):
            def spec(x, fs_):
                X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                fr = np.fft.rfftfreq(len(x), 1.0 / fs_)
                return fr, X
            fr, Xf = spec(fV, fsf)
            _, Xv = spec(esc_v * aV_v, fsf)
            _, Xe = spec(esc_e * aV_e, fsf)
            m = (fr >= 1) & (fr <= 60)
            ax.plot(fr[m], Xf[m] / Xf[m].max(), 'b', lw=0.8, label='field')
            ax.plot(fr[m], Xv[m] / Xf[m].max(), 'r', lw=0.8, label='visco')
            ax.plot(fr[m], Xe[m] / Xf[m].max(), 'k', lw=0.6, alpha=0.6,
                    label='elastic')
            x = next(x for x in com_campo if x['estacao'] == nome)
            ax.set_title('%s (fc field %.1f | visco %.1f | el %.1f Hz)'
                         % (nome, x['fc_field'], x['fc_syn_visco'],
                            x['fc_syn_elast']), fontsize=8)
        axs[0, 0].legend(fontsize=7)
        for ax in axs[-1]:
            ax.set_xlabel('f (Hz)')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIGS, 'secao_espectros.png'), dpi=150)

    # (4) uz snapshots (visco, production)
    wflp = os.path.join(SEC, 'wfl_%s.rsf' % TAG_V)
    if os.path.exists(wflp):
        w, dts = read_wfl(wflp)
        idsec, _ = None, None
        idp = os.path.join(SEC, 'id.rsf')
        txt = open(idp, errors='ignore').read()
        g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
        binf = re.findall(r'in="([^"]+)"', txt)[-1]
        ids = np.fromfile(binf, dtype='<f4').reshape(g('2'), g('1'))
        oz = par['oz_m']
        s0 = par['s_range_m'][0]
        topo = np.array([oz + np.nonzero(ids[j] > 0)[0][0]
                         for j in range(ids.shape[0])])
        ss = s0 + np.arange(ids.shape[0])
        frames = [k for k in (2, 4, 6, 9, 12, 16) if k < w.shape[0]]
        fig, axs = plt.subplots(len(frames), 1,
                                figsize=(11, 2.2 * len(frames)),
                                sharex=True, squeeze=False)
        for ax, k in zip(axs[:, 0], frames):
            uz = w[k, 0].T                       # (z, x)
            clip = np.percentile(np.abs(uz), 99.5) + 1e-30
            ax.imshow(uz, cmap='seismic', vmin=-clip, vmax=clip,
                      aspect='auto',
                      extent=[s0, s0 + ids.shape[0] - 1,
                              oz + uz.shape[0] - 1, oz])
            ax.plot(ss, topo, 'k-', lw=0.7)
            for e in sel['estacoes']:
                ax.plot(e['along_m'], e['z_secao_m'], 'kv', ms=4)
            ax.plot(0, zsrc, 'k*', ms=8)
            ax.set_ylabel('t=%.2f s' % (k * dts), fontsize=8)
        axs[-1, 0].set_xlabel('s (m)')
        axs[0, 0].set_title('u_z visco (vacmode=1) — topography and stations')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIGS, 'secao_snapshots.png'), dpi=140)

    print('✓ figures in %s' % OUT_FIGS)
    print('global scale V: visco %.3g | elast %.3g' % (esc_v, esc_e))
    for x in com_campo:
        print('  %s r=%3.0f: corrV visco=%.2f elast=%.2f  '
              'residual=%.2f  ratioV/E=%.3f  fc %s/%s/%s'
              % (x['estacao'], x['r_m'], x['corr_V_visco'],
                 x['corr_V_elast'], x['residuo_V_visco'],
                 x['razao_visco_elast_V'], x['fc_field'],
                 x['fc_syn_visco'], x['fc_syn_elast']))


if __name__ == '__main__':
    main()
