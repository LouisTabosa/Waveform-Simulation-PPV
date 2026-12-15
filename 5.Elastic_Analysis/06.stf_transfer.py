#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
06.stf_transfer.py — transferability of the E2 STF across areas
============================================================================

Article question: does the empirical STF from the signature shot (E2)
transfer to the other areas, or does each area need its own STF?

Method (the FD is linear in the source):
  1. in each area, pick ONE estimation pair (event x nearest station,
     best SNR) and deconvolve the CORRECTIVE FILTER G(f) =
     D·conj(S)/(|S|²+wl·max) between the 1 m synthetic (with the E2 STF)
     and the field, in the 1.5-42 Hz band (cosine ramps; wl=1e-2, as
     in 3.Source_STF/03.stf_deconvolution.py); G ≈ delta ⇔ the
     E2 STF is already adequate for the area;
  2. LINEAR PREDICTION: applies G to the synthetics of the OTHER
     stations/events of the area (out-of-sample) without re-simulating,
     and measures the correlation gain vs. the original synthetic (same
     chain: envelope lag [0;0.8 s], ±60 ms refinement, empirical
     polarity, support window).

Out-of-sample gain ≈ 0 -> the E2 STF transfers (a positive parsimony
result); high gain -> a per-area STF pays off (and local G is the recipe).

Output: RESULTS/data/stf_transfer.json + table on the console.
Usage: ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/06.stf_transfer.py"
============================================================================
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
from stf_transfer import (  # noqa: E402
    AREAS, EVJSON, OUT, WL, band_taper, corr_frozen, load_field,
    syn_V_on_field)


def main():
    ev_cfg = json.load(open(EVJSON))
    results = {}
    for area, (events, (ev_est, st_est)) in AREAS.items():
        fields = {ev: load_field(ev, ev_cfg) for ev in events}
        # --- corrective filter on the estimation pair
        xf, xs, fs = syn_V_on_field(ev_est, st_est, fields[ev_est])
        n = int(2 ** np.ceil(np.log2(len(xf) * 2)))
        F = np.fft.rfft(xf, n)
        S = np.fft.rfft(xs, n)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        G = F * np.conj(S) / (np.abs(S) ** 2
                              + WL * np.max(np.abs(S) ** 2))
        G *= band_taper(freqs)

        pares = []
        for ev in events:
            for serial in fields[ev]:
                try:
                    yf, ys, fs2 = syn_V_on_field(ev, serial, fields[ev])
                except StopIteration:
                    continue
                c_raw = corr_frozen(yf, ys, fs2)
                if abs(fs2 - fs) > 1e-6:
                    # G was estimated at a different fs: resample the spectrum
                    n2 = int(2 ** np.ceil(np.log2(len(yf) * 2)))
                    fr2 = np.fft.rfftfreq(n2, 1.0 / fs2)
                    G2 = np.interp(fr2, freqs, G.real) \
                        + 1j * np.interp(fr2, freqs, G.imag)
                    G2 *= band_taper(fr2)
                else:
                    n2 = n
                    G2 = G
                ys_c = np.fft.irfft(np.fft.rfft(ys, n2) * G2)[:len(ys)]
                c_new = corr_frozen(yf, ys_c, fs2)
                pares.append(dict(ev=ev, rec=serial,
                                  in_sample=(ev == ev_est
                                             and serial == st_est),
                                  corr_raw=round(c_raw, 3),
                                  corr_stf_local=round(c_new, 3),
                                  ganho=round(c_new - c_raw, 3)))
        held = [p for p in pares if not p['in_sample']]
        ins = [p for p in pares if p['in_sample']]
        results[area] = dict(
            estimacao='%s@%s' % (ev_est, st_est),
            n_pares=len(pares),
            in_sample=(ins[0] if ins else None),
            ganho_held_out_med=round(float(np.median(
                [p['ganho'] for p in held])), 3) if held else None,
            corr_raw_held_med=round(float(np.median(
                [p['corr_raw'] for p in held])), 3) if held else None,
            corr_new_held_med=round(float(np.median(
                [p['corr_stf_local'] for p in held])), 3) if held else None,
            pares=pares)
        print('%-8s est=%s@%s | in-sample: %.2f -> %.2f | held-out '
              '(n=%d): %.2f -> %.2f (median gain %+.2f)'
              % (area, ev_est, st_est,
                 ins[0]['corr_raw'] if ins else float('nan'),
                 ins[0]['corr_stf_local'] if ins else float('nan'),
                 len(held),
                 results[area]['corr_raw_held_med'] or float('nan'),
                 results[area]['corr_new_held_med'] or float('nan'),
                 results[area]['ganho_held_out_med'] or float('nan')))

    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('✓ %s' % OUT)


if __name__ == '__main__':
    main()
