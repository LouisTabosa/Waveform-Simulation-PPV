#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
stf_visco_e2.py — Stage 3b: empirical STF (elastic chain) vs STF
                  deconvolved from the VISCOELASTIC chain (E2, anchor)
============================================================================

Question: once the path physics (Q + the
traction-free surface) enters the synthetic Green function, does the
implicit source correction G_i(f) = |Field_i|/|Synt_i| at the anchor
event E2 become SMALLER and MORE CONSISTENT across stations? If so,
the paper's empirical STF was absorbing path — and the visco chain
improves the estimate of the source itself.

PRE-REGISTERED CRITERIA (set before seeing the numbers):
  C1 consistency  : cv = median_f[std_stations(ln G)] at 2–30 Hz;
                    visco <= 0.8 x elastic  => clear improvement;
  C2 magnitude    : boost 3–8/10–20 Hz of the median G closer to 1
                    in the visco (required correction smaller/more
                    plausible);
  C3 out-of-sample: median G from E2 applied to F8 (linear prediction,
                    zero re-simulation): median Δcorr > 0 in the visco
                    chain and larger than the elastic analog.

Chains: ELAST = paper's rec_model (2, vm0) — the chain that
generated the empirical STF; VISCO = dat_visco_vm1 (ours); ELAST_V1 =
dat_elast_vm1 (surface × Q attribution). All with the SAME STF
injected => G compares only the assumed PATH.

Outputs: RESULTS/stage3/data/stf_visco_e2.json
        RESULTS/stage3/figs/stf_visco_e2.png
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/stf_visco_e2.py"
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
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from analyze_f8_3d import read_rsf, on_field                 # noqa: E402
from stage0_futterman_loao import band_filter                # noqa: E402
from stf_transfer import (load_field, syn_V_on_field,        # noqa: E402
                          corr_frozen)

E3 = os.path.join(VE, 'RESULTS', 'stage3')
RUNE2 = os.path.join(E3, 'runs', '2')
RUNF8 = os.path.join(E3, 'runs', '2023_F8')
ART = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
SEC2 = os.path.join(VE, 'RESULTS', 'stage2')
DT = 1e-4
AGUA = 0.05
FRC = np.linspace(0.0, 60.0, 601)          # grade comum de f


def smooth1hz(A, df):
    k = max(1, int(round(1.0 / df)))
    return np.convolve(A, np.ones(k) / k, mode='same')


def g_of_pair(xf, xs, fs):
    """G(f)=|field|/|synth| on the common grid (Hanning, 1 Hz smooth,
    water 5% of synth in the 2-40 band; outside becomes NaN)."""
    n = int(2 ** np.ceil(np.log2(2 * max(len(xf), len(xs)))))
    F = np.abs(np.fft.rfft(xf * np.hanning(len(xf)), n))
    S = np.abs(np.fft.rfft(xs * np.hanning(len(xs)), n))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    df = fr[1] - fr[0]
    F, S = smooth1hz(F, df), smooth1hz(S, df)
    G = F / (S + AGUA * S.max())
    Gc = np.interp(FRC, fr, G)
    m40 = (fr >= 2) & (fr <= 40)
    ok = np.interp(FRC, fr, (S > AGUA * S[m40].max()).astype(float))
    Gc[ok < 0.5] = np.nan
    return Gc


def min_phase_from_mag(mag_rfft, nfft):
    mag_full = np.zeros(nfft)
    mag_full[:nfft // 2 + 1] = np.log(np.maximum(mag_rfft, 1e-12))
    mag_full[nfft // 2 + 1:] = mag_full[1:nfft // 2][::-1]
    cep = np.fft.ifft(mag_full).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def aplica_G(x, fs, Gmed):
    n = int(2 ** np.ceil(np.log2(2 * len(x))))
    fr = np.fft.rfftfreq(n, 1.0 / fs)
    Gi = np.interp(fr, FRC, np.nan_to_num(Gmed, nan=Gmed[
        np.isfinite(Gmed)][-1]), left=Gmed[np.isfinite(Gmed)][0],
        right=Gmed[np.isfinite(Gmed)][-1])
    Fm = min_phase_from_mag(Gi, n)
    return np.fft.irfft(np.fft.rfft(x, n) * Fm, n)[:len(x)]


def cv_boost(Gs):
    """cv = median_f of the std between stations of ln G (2-30 Hz);
    boost = median(G_med 3-8)/median(G_med 10-20)."""
    Ga = np.array(Gs)
    Gmed = np.nanmedian(Ga, axis=0)
    m = (FRC >= 2) & (FRC <= 30) & np.isfinite(Gmed)
    cv = float(np.nanmedian(np.nanstd(np.log(Ga[:, m] + 1e-12),
                                      axis=0)))
    b1 = (FRC >= 3) & (FRC <= 8) & np.isfinite(Gmed)
    b2 = (FRC >= 10) & (FRC <= 20) & np.isfinite(Gmed)
    boost = float(np.nanmedian(Gmed[b1]) / np.nanmedian(Gmed[b2]))
    return Gmed, cv, boost


def main():
    ev_cfg = json.load(open(EVJSON))
    campo2 = load_field('2', ev_cfg)
    geo = json.load(open(os.path.join(ART, '2',
                                      'geometry_effective.json')))
    fs3 = 1.0 / DT

    tem_visco = os.path.exists(os.path.join(RUNE2, 'dat_visco_vm1.rsf'))
    tem_ev1 = os.path.exists(os.path.join(RUNE2, 'dat_elast_vm1.rsf'))
    cadeias = ['elast']
    dats = {}
    if tem_visco:
        dats['visco'] = read_rsf(os.path.join(RUNE2,
                                              'dat_visco_vm1.rsf'))
        cadeias.append('visco')
    if tem_ev1:
        dats['elast_v1'] = read_rsf(os.path.join(RUNE2,
                                                 'dat_elast_vm1.rsf'))
        cadeias.append('elast_v1')
    print('available chains: %s' % cadeias)
    t3 = np.arange(15001) * DT

    def vee_run(tag, idx):
        return band_filter(-np.gradient(dats[tag][:, 0, idx], DT), fs3)

    # ---- G per station and chain (E2) ----------------------------------
    Gs = {c: [] for c in cadeias}
    pares = {c: [] for c in cadeias}
    seriais = []
    for serial, fd in campo2.items():
        try:
            xf, xs, fsf = syn_V_on_field('2', serial, campo2)
        except StopIteration:
            continue
        r = next(r for r in geo['receivers']
                 if abs(r['x_m'] - fd['xm']) < 1.0
                 and abs(r['y_m'] - fd['ym']) < 1.0)
        seriais.append(dict(serial=serial, idx=r['idx'],
                            dist=r['dist3d_m']))
        Gs['elast'].append(g_of_pair(xf, xs, fsf))
        pares['elast'].append((xf, xs, fsf))
        for c in cadeias[1:]:
            xf2, xs2, fsf2 = on_field(vee_run(c, r['idx']), t3, fd)
            Gs[c].append(g_of_pair(xf2, xs2, fsf2))
            pares[c].append((xf2, xs2, fsf2))
    print('E2 stations with field/synthetic pair: %d' % len(seriais))

    res = dict(_comment=__doc__.split('CRITÉRIOS')[0].strip(),
               estacoes=seriais, criterios={})
    Gmed = {}
    for c in cadeias:
        Gmed[c], cv, boost = cv_boost(Gs[c])
        res[c] = dict(cv_lnG_2_30=round(cv, 3),
                      boost_3_8_vs_10_20=round(boost, 2))
        print('%-9s: cv(lnG)=%.3f (×%.2f)  boost 3-8/10-20=×%.2f'
              % (c, cv, np.exp(cv), boost))

    # in-sample E2: corr before/after applying the chain's median G
    for c in cadeias:
        antes, depois = [], []
        for xf, xs, fsf in pares[c]:
            antes.append(corr_frozen(xf, xs, fsf))
            depois.append(corr_frozen(xf, aplica_G(xs, fsf, Gmed[c]),
                                      fsf))
        res[c]['corr_med_antes'] = round(float(np.median(antes)), 3)
        res[c]['corr_med_G'] = round(float(np.median(depois)), 3)
        print('%-9s: corr E2 median %.3f -> %.3f (in-sample, ceiling)'
              % (c, res[c]['corr_med_antes'], res[c]['corr_med_G']))

    # ---- C3 out-of-sample: G from E2 applied to F8 ---------------------
    campo8 = load_field('2023_F8', ev_cfg)
    sel = json.load(open(os.path.join(
        SEC2, 'data', 'section_selection.json')))['escolha']
    nomes8 = [e['nome'] for e in sel['estacoes']]
    oos = {}
    f8dats = {'elast': read_rsf(os.path.join(RUNF8,
                                             'dat_elast_vm0.rsf'))}
    if tem_visco:
        f8dats['visco'] = read_rsf(os.path.join(RUNF8,
                                                'dat_visco_vm1.rsf'))
    for c in f8dats:
        rows = []
        for i, nome in enumerate(nomes8):
            fd = campo8.get(nome)
            if fd is None:
                continue
            v = band_filter(-np.gradient(f8dats[c][:, 0, i], DT), fs3)
            xf, xs, fsf = on_field(v, t3, fd)
            c0 = corr_frozen(xf, xs, fsf)
            c1 = corr_frozen(xf, aplica_G(xs, fsf, Gmed[c]), fsf)
            rows.append(dict(estacao=nome, corr=round(c0, 3),
                             corr_G_E2=round(c1, 3),
                             dcorr=round(c1 - c0, 3)))
        dmed = float(np.median([r['dcorr'] for r in rows]))
        oos[c] = dict(casos=rows, dcorr_med=round(dmed, 3),
                      n_melhora=sum(r['dcorr'] > 0 for r in rows))
        print('OOS F8 [%s]: Δcorr med %+0.3f (%d/%d improve)'
              % (c, dmed, oos[c]['n_melhora'], len(rows)))
    res['oos_f8'] = oos

    # ---- pre-registered verdict ---------------------------------------
    if tem_visco:
        c1 = res['visco']['cv_lnG_2_30'] <= 0.8 * \
            res['elast']['cv_lnG_2_30']
        bE = abs(np.log(res['elast']['boost_3_8_vs_10_20']))
        bV = abs(np.log(res['visco']['boost_3_8_vs_10_20']))
        c2 = bV < bE
        c3 = (oos['visco']['dcorr_med'] > 0 and
              oos['visco']['dcorr_med'] > oos['elast']['dcorr_med'])
        res['criterios'] = dict(
            C1_consistencia=bool(c1), C2_magnitude=bool(c2),
            C3_oos=bool(c3),
            veredicto=('MELHORA SIGNIFICATIVA' if (c1 + c2 + c3) >= 2
                       else 'INCONCLUSIVO/NEGATIVO'))
        print('\nCriteria: C1(cv)=%s C2(boost)=%s C3(oos)=%s -> %s'
              % (c1, c2, c3, res['criterios']['veredicto']))

    pj = os.path.join(E3, 'data', 'stf_visco_e2.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)

    # ---- figure ---------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ncol = 1 + len(cadeias)
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol, 4.6))
    axes = np.atleast_1d(axes)
    cores = dict(elast='0.4', visco='tab:red', elast_v1='tab:blue')
    for k, c in enumerate(cadeias):
        ax = axes[k]
        for gi in Gs[c]:
            ax.semilogy(FRC, gi, lw=0.6, alpha=0.5)
        ax.semilogy(FRC, Gmed[c], 'k', lw=2)
        ax.set_xlim(0, 40)
        ax.set_title('G(f) — chain %s (cv %.2f, boost ×%.1f)'
                     % (c, res[c]['cv_lnG_2_30'],
                        res[c]['boost_3_8_vs_10_20']), fontsize=9)
        ax.set_xlabel('f (Hz)')
        ax.grid(alpha=0.3)
    ax = axes[-1]
    # paper's STF vs re-deconvolved STF (applies G_med to the STF itself)
    wav = read_rsf(os.path.join(RUNE2, 'wav_stf_nt15001.rsf')).ravel()
    nfw = int(2 ** np.ceil(np.log2(2 * len(wav))))
    frw = np.fft.rfftfreq(nfw, DT)
    W0 = np.abs(np.fft.rfft(wav, nfw))
    ax.plot(frw, W0 / W0.max(), color='0.4', lw=1.4,
            label='empirical STF (elastic chain)')
    for c in cadeias[1:]:
        wnew = aplica_G(wav, fs3, Gmed[c])
        Wn = np.abs(np.fft.rfft(wnew, nfw))
        ax.plot(frw, Wn / Wn.max(), color=cores[c], lw=1.4,
                label='re-deconvolved (%s)' % c)
    ax.set_xlim(0, 40)
    ax.set_xlabel('f (Hz)')
    ax.set_title('|STF(f)| normalized', fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pf = os.path.join(E3, 'figs', 'stf_visco_e2.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
