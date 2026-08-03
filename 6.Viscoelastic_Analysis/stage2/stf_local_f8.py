#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
stf_local_f8.py — Stage 2: F8 local source filter (2-8 Hz gap)
============================================================================

Question: is the spectral gap (field 2-8 Hz vs synthetic 9-17 Hz)
explainable by a SINGLE source correction for F8 (3 holes, 180 kg, vs
the STF calibrated on the 153 kg signature shot)?

Method (linearity of the FD at the source — validated in R3 of the
paper):
  1. G_i(f) = |Field_i(f)| / |Visco2.5D_i(f)| per station (water 1e-2,
     V traces aligned by envelope, useful band 1-40 Hz);
  2. consistency of G_i across stations = SOURCE vs PATH test (source
     is common to all; path/site vary);
  3. median G -> minimum phase -> applied to the visco: new fc and corr
     (IN-SAMPLE by construction — ceiling, not validation).

Outputs: RESULTS/stage2/data/stf_local_f8.json
         RESULTS/stage2/figs/stf_local_f8.png

Usage: 0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage2/stf_local_f8.py"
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
from correct25d import corrige_25d, c_ef_envelope            # noqa: E402
from stage0_futterman_loao import (load_field_for,           # noqa: E402
                                   band_filter, centroid)

SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
DT = 1e-4
AGUA = 1e-2


def read_dat(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))


def env(x):
    nf = int(2 ** np.ceil(np.log2(2 * len(x))))
    X = np.fft.fft(x, nf)
    h = np.zeros(nf)
    h[0] = 1
    h[1:nf // 2] = 2
    h[nf // 2] = 1
    return np.abs(np.fft.ifft(X * h)[:len(x)])


def alinha(a, b, fs, busca_s=1.0):
    n = min(len(a), len(b))
    nb = int(busca_s * fs)
    cc = np.correlate(env(a[:n]), env(b[:n]), 'full')
    lag = int(np.argmax(cc[n - 1 - nb:n + nb])) - nb
    out = np.zeros(n)
    if lag >= 0:
        out[lag:] = b[:n - lag]
    else:
        out[:n + lag] = b[-lag:n]
    return out


def min_phase_from_mag(mag_rfft, nfft):
    """minimum-phase spectrum from |G| (cepstrum, same trick as
    futterman_min_phase)."""
    mag_full = np.zeros(nfft)
    mag_full[:nfft // 2 + 1] = np.log(np.maximum(mag_rfft, 1e-12))
    mag_full[nfft // 2 + 1:] = mag_full[1:nfft // 2][::-1]
    cep = np.fft.ifft(mag_full).real
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.exp(np.fft.fft(fold))[:nfft // 2 + 1]


def main():
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        VE, 'RESULTS', 'stage2', 'data', 'section_selection.json')))['escolha']
    dv = read_dat(os.path.join(SEC, 'dat_visco_v1.rsf'))
    campo = load_field_for(par['evento'], json.load(open(EVJSON)))
    fs = 1.0 / DT
    nt = dv.shape[0]
    t = np.arange(nt) * DT

    # processed synthetic (analysis chain) resampled onto the field's
    # clock and aligned by envelope
    Gs, regs, sints = [], {}, {}
    fr_ref = None
    for i, e in enumerate(sel['estacoes']):
        reg = campo.get(e['nome'])
        if reg is None:
            continue
        r = e['dist3d_m']
        v = -np.gradient(dv[:, 0, i], DT)
        cef = c_ef_envelope(v, DT, r)
        sv = band_filter(corrige_25d(v, DT, r, cef), fs)
        fsf = reg['fs']
        tf = reg['t'] - reg['t'][0]
        iv = np.interp(tf, t, sv, left=0.0, right=0.0)
        av = alinha(reg['V'], iv, fsf)
        nfft = int(2 ** np.ceil(np.log2(2 * len(av))))
        F = np.abs(np.fft.rfft(reg['V'], nfft))
        S = np.abs(np.fft.rfft(av, nfft))
        fr = np.fft.rfftfreq(nfft, 1.0 / fsf)
        G = F / (S + AGUA * S.max())
        # resample G onto a common 0-60 Hz grid
        fr_c = np.linspace(0.0, 60.0, 601)
        Gc = np.interp(fr_c, fr, G)
        Gs.append(Gc)
        fr_ref = fr_c
        regs[e['nome']] = reg
        sints[e['nome']] = (tf, fsf, av)

    Gs = np.array(Gs)                       # (nest, nf)
    Gmed = np.median(Gs, axis=0)
    # consistency across stations in the useful band (source is common)
    m = (fr_ref >= 2.0) & (fr_ref <= 30.0)
    cv = np.median(np.std(np.log(Gs[:, m] + 1e-12), axis=0))
    # energy boost ratio 3-8 Hz vs 10-20 Hz
    b1 = (fr_ref >= 3) & (fr_ref <= 8)
    b2 = (fr_ref >= 10) & (fr_ref <= 20)
    boost = float(np.median(Gmed[b1]) / np.median(Gmed[b2]))

    # apply median G (minimum phase) to the synthetics and measure fc/corr
    casos = []
    for nome, (tf, fsf, av) in sints.items():
        nfft = int(2 ** np.ceil(np.log2(2 * len(av))))
        fr = np.fft.rfftfreq(nfft, 1.0 / fsf)
        Gi = np.interp(fr, fr_ref, Gmed, left=Gmed[0], right=Gmed[-1])
        Fm = min_phase_from_mag(Gi, nfft)
        avG = np.fft.irfft(np.fft.rfft(av, nfft) * Fm, nfft)[:len(av)]
        reg = regs[nome]
        avG2 = alinha(reg['V'], avG, fsf)
        casos.append(dict(
            estacao=nome,
            fc_field=round(centroid(reg['V'], fsf), 2),
            fc_visco=round(centroid(av, fsf), 2),
            fc_visco_G=round(centroid(avG2, fsf), 2),
            corr_visco=round(float(np.corrcoef(reg['V'],
                                               alinha(reg['V'], av,
                                                      fsf))[0, 1]), 3),
            corr_visco_G=round(float(np.corrcoef(reg['V'],
                                                 avG2)[0, 1]), 3)))
        c = casos[-1]
        print('%s: fc %5.2f | visco %5.2f -> +G %5.2f Hz ; corr %5.2f '
              '-> %5.2f' % (nome, c['fc_field'], c['fc_visco'],
                            c['fc_visco_G'], c['corr_visco'],
                            c['corr_visco_G']))

    res = dict(_comment=('G(f)=|campo|/|visco 2.5D| por estação; IN-SAMPLE '
                         '(teto). cv = mediana do desvio-padrão de ln G '
                         'entre estações em 2-30 Hz (baixo => assinatura '
                         'COMUM = compatível com fonte).'),
               agua=AGUA, cv_lnG_2_30Hz=round(float(cv), 3),
               boost_3_8_vs_10_20=round(boost, 2),
               G_mediano=dict(f_hz=fr_ref.tolist(),
                              G=Gmed.tolist()),
               casos=casos)
    pj = os.path.join(OUT_DADOS, 'stf_local_f8.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)
    print('consistency across stations: std(lnG) med = %.2f '
          '(≈×%.2f); boost 3-8/10-20 Hz = ×%.1f'
          % (cv, np.exp(cv), boost))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for i, nome in enumerate(sints):
        a1.semilogy(fr_ref, Gs[i], lw=0.7, alpha=0.6, label=nome)
    a1.semilogy(fr_ref, Gmed, 'k', lw=2, label='median')
    a1.set_xlim(0, 40)
    a1.set_xlabel('f (Hz)')
    a1.set_ylabel('|G| = |field| / |visco 2.5D|')
    a1.set_title('implicit source filter per station')
    a1.legend(fontsize=7)
    a2.bar(np.arange(len(casos)) - 0.2,
           [c['fc_visco'] for c in casos], 0.2, label='visco')
    a2.bar(np.arange(len(casos)),
           [c['fc_visco_G'] for c in casos], 0.2, label='visco + G')
    a2.bar(np.arange(len(casos)) + 0.2,
           [c['fc_field'] for c in casos], 0.2, label='field')
    a2.set_xticks(np.arange(len(casos)))
    a2.set_xticklabels([c['estacao'] for c in casos], fontsize=7,
                       rotation=30)
    a2.set_ylabel('fc (Hz)')
    a2.set_title('spectral centroid: visco → visco+G → field')
    a2.legend(fontsize=8)
    fig.tight_layout()
    pf = os.path.join(OUT_FIGS, 'stf_local_f8.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
