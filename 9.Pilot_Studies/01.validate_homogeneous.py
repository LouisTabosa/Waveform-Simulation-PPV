#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
01.validate_homogeneous.py — gate of the 2-D viscoelastic pilot
============================================================================

Validates sfviscoe2drec (1-mechanism SLS, Robertsson 1994) in a
homogeneous L03 medium (Vp=2682, Vs=1745, rho=3460) against the exact SLS
theory:

  T1 (P): 2D isotropic source (srcmode=1) => P wave only; receivers at
      300/500/700 m on the horizontal; per-receiver visco/elastic
      spectral ratio => measured t* (slope of ln R at 4-30 Hz) vs
      t*_theory from the SLS complex modulus
      M(w)=M_R(1+iw·taue)/(1+iw·tauo).
  T2 (S): sigma_zz source (srcmode=0), receivers at 45° (S lobe) at
      300/500/700 m, window around the S arrival.
  T3 (inert elastic twin): taup=taus=tauo with tauo=0.01294 vs
      tauo=0.05 => traces should be IDENTICAL (R is never excited).
  T4 (exact operator vs solver): elastic ⊗ H_SLS(f) (mag+phase, exact
      complex modulus) should reproduce the visco PPV within ±10%; the
      band-t* Futterman filter is kept as an informative field.

Acceptance (gate): |t*_measured/t*_theory − 1| < 10% in T1 and T2
(median across receivers); T3 identical; T4 ±10%.

tau<->Q parametrization (convention w0·tauo=1, f0=12.3 Hz):
  tauo = 1/(2*pi*f0);  tau = 2/(Q-1);  taue = tauo*(1+tau)
  => Q(w0) = (2+tau)/tau  (exact)

Runs INSIDE the container (calls the binary
6.Solver_Verification/bin/sfviscoe2drec):
  0.Environment/run_madagascar.sh "python3 9.Pilot_Studies/01.validate_homogeneous.py"
Writes only to 9.Pilot_Studies/RESULTS/.
============================================================================
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')
from sls_homogeneous import (  # noqa: E402
    DT, F0, FM, NB, NT, QP, QS, RHO, TAUO, VP, VS, apply_filter, h_exact,
    run_fd, sls_ratio_theory, tau_of_Q, tstar_fit, tukey_win)


def main():
    fs = 1.0 / DT
    t = np.arange(NT) * DT
    t0 = 1.0 / FM                       # Ricker peak delay
    tau_p, tau_s = tau_of_Q(QP), tau_of_Q(QS)
    taup_v = TAUO * (1.0 + tau_p)
    taus_v = TAUO * (1.0 + tau_s)
    res = dict(params=dict(VP=VP, VS=VS, RHO=RHO, QS=QS, QP=QP, F0=F0,
                           TAUO=TAUO, taup=taup_v, taus=taus_v,
                           DT=DT, NT=NT, FM=FM, NB=NB))

    # ---------------- T1: pure P (isotropic source, horizontal line)
    nx, nz = 1300, 1100
    sx, sz = 150, 550
    offs = [600, 800, 1000]
    rxs = [sx + o for o in offs]
    rzs = [sz] * 3
    print('T1: running visco / elastic (P)...')
    vz_v, vx_v = run_fd('t1_visco', nx, nz, taup_v, taus_v, TAUO,
                        sx, sz, rxs, rzs, srcmode=1)
    vz_e, vx_e = run_fd('t1_elast', nx, nz, TAUO, TAUO, TAUO,
                        sx, sz, rxs, rzs, srcmode=1)
    # T3: elastic twin with different tauo should be identical
    vz_e2, _ = run_fd('t1_elast2', nx, nz, 0.05, 0.05, 0.05,
                      sx, sz, rxs, rzs, srcmode=1)
    t3 = float(np.max(np.abs(vz_e2 - vz_e)) / (np.max(np.abs(vz_e))
                                               + 1e-30))
    res['T3_elastico_inerte_relmax'] = t3
    print('T3 inert elastic twin: max|diff|/max = %.2e' % t3)

    res['T1_P'] = []
    for i, L in enumerate(offs):
        ta = t0 + L / VP
        w = tukey_win(t, ta - 0.05, ta + 0.25)
        xe = w * vx_e[i]                # in-line P: x component dominates
        xv = w * vx_v[i]
        ts_med, frm, _ = tstar_fit(xe, xv, fs)
        rth = sls_ratio_theory(frm, L, VP, QP)
        b_th = np.polyfit(frm, np.log(rth), 1)[0]
        ts_th = -b_th / np.pi
        ppv_ratio = float(np.max(np.abs(xv)) / np.max(np.abs(xe)))
        n = int(2 ** np.ceil(np.log2(len(xe) * 2)))
        fr = np.fft.rfftfreq(n, 1.0 / fs)
        xp = np.fft.irfft(np.fft.rfft(xe, n)
                          * h_exact(fr, L, VP, QP))[:len(xe)]
        ppv_op = float(np.max(np.abs(xp)) / np.max(np.abs(xe)))
        cc_op = float(np.dot(xv, xp) / (np.linalg.norm(xv)
                                        * np.linalg.norm(xp) + 1e-30))
        xf = apply_filter(xe, fs, ts_th)
        ppv_futt = float(np.max(np.abs(xf)) / np.max(np.abs(xe)))
        res['T1_P'].append(dict(
            L=L, tstar_med_ms=1e3 * ts_med, tstar_th_ms=1e3 * ts_th,
            razao=round(ts_med / ts_th, 3),
            ppv_ratio_fd=round(ppv_ratio, 4),
            ppv_ratio_op=round(ppv_op, 4),
            corr_op=round(cc_op, 4),
            ppv_ratio_futt=round(ppv_futt, 4)))
        print('T1 P L=%dm: t* meas %.2f ms vs theory %.2f ms (ratio %.3f)'
              ' | PPV FD %.3f vs operator %.3f (corr %.3f) '
              '| Futterman %.3f'
              % (L, 1e3 * ts_med, 1e3 * ts_th, ts_med / ts_th,
                 ppv_ratio, ppv_op, cc_op, ppv_futt))

    # ---------------- T2: pure S (Txz source, horizontal axis: P is null)
    nx, nz = 1300, 1100
    sx, sz = 250, 550
    offsS = [500, 700, 900]
    rxs = [sx + o for o in offsS]
    rzs = [sz] * 3
    dists = [float(o) for o in offsS]
    print('T2: running visco / elastic (S, Txz source on axis)...')
    vz_v, vx_v = run_fd('t2_visco', nx, nz, taup_v, taus_v, TAUO,
                        sx, sz, rxs, rzs, srcmode=2)
    vz_e, vx_e = run_fd('t2_elast', nx, nz, TAUO, TAUO, TAUO,
                        sx, sz, rxs, rzs, srcmode=2)
    res['T2_S'] = []
    for i, L in enumerate(dists):
        ta = t0 + L / VS
        w = tukey_win(t, ta - 0.06, ta + 0.25)
        xe = w * vz_e[i]
        xv = w * vz_v[i]
        ts_med, frm, _ = tstar_fit(xe, xv, fs)
        rth = sls_ratio_theory(frm, L, VS, QS)
        ts_th = -np.polyfit(frm, np.log(rth), 1)[0] / np.pi
        res['T2_S'].append(dict(
            L=round(L, 1), tstar_med_ms=1e3 * ts_med,
            tstar_th_ms=1e3 * ts_th, razao=round(ts_med / ts_th, 3)))
        print('T2 S L=%.0fm: t* meas %.2f ms vs theory %.2f ms '
              '(ratio %.3f)' % (L, 1e3 * ts_med, 1e3 * ts_th,
                                ts_med / ts_th))

    # ---------------- gate verdict
    r1 = np.median([abs(d['razao'] - 1) for d in res['T1_P']])
    r2 = np.median([abs(d['razao'] - 1) for d in res['T2_S']])
    r4 = np.median([abs(d['ppv_ratio_fd'] / d['ppv_ratio_op'] - 1)
                    for d in res['T1_P']])
    gate = (r1 < 0.10) and (r2 < 0.10) and (t3 < 1e-5) and (r4 < 0.10)
    res['gate'] = dict(T1_desvio_med=round(float(r1), 3),
                       T2_desvio_med=round(float(r2), 3),
                       T3_inerte=t3, T4_futt_desvio=round(float(r4), 3),
                       PASSA=bool(gate))
    print('\nGATE: T1 %.1f%% | T2 %.1f%% | T3 %.1e | T4 %.1f%% -> %s'
          % (100 * r1, 100 * r2, t3, 100 * r4,
             'PASS' if gate else 'FAIL'))

    with open(os.path.join(RP.PILOT_DATA, 'validate_homogeneous.json'),
              'w') as f:
        json.dump(res, f, indent=2)
    print('✓ validate_homogeneous.json')

    # figure: measured t* vs theory
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for grp, mark, lab in ((res['T1_P'], 'o', 'P (iso source)'),
                           (res['T2_S'], 's', 'S (45° lobe)')):
        ax.plot([d['tstar_th_ms'] for d in grp],
                [d['tstar_med_ms'] for d in grp], mark, ms=7, label=lab)
    lim = [0, max(d['tstar_th_ms'] for d in res['T2_S']) * 1.2]
    ax.plot(lim, lim, 'k--', lw=1)
    ax.fill_between(lim, [0.9 * v for v in lim], [1.1 * v for v in lim],
                    alpha=0.15, color='gray', label='±10%')
    ax.set_xlabel('t* theory SLS (ms)')
    ax.set_ylabel('t* measured from FD ratio (ms)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title('Homogeneous validation: sfviscoe2drec vs SLS theory')
    fig.tight_layout()
    fig.savefig(os.path.join(RP.PILOT_FIGS, 'validate_homogeneous.png'),
                dpi=150)
    print('✓ validate_homogeneous.png')


if __name__ == '__main__':
    main()
