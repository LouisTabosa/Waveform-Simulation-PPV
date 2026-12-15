#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
11.q_sr_vs_cfs.py — Q via spectral ratio (SR) vs frequency shift
                 (CFS, Quan & Harris 1997)
============================================================================

Question: does the resulting Q change if, instead of the spectral-ratio
slope, we use the frequency-centroid shift? Two parts:

  A) FD TWINS of the 2023_F8 section (known ground truth: SLS operator
     with reference t*_ray/t*_lei): dense line (s>=25 m) + 6 stations,
     configs vm1 (production), vm0 (3D family) and dx05 (mesh
     robustness). Raw 2D traces (the 2.5D correction and source factor
     are ~flat in f: SR absorbs them into the intercept, CFS ignores
     scale). GROUP WINDOW: cosine-ramp centered on the peak of the
     ELASTIC trace's envelope (same window on both twins), estimators
     WITHOUT Hanning — the whole FD trace mixes P (t*_P ~ t*_S/4) with
     S/Rayleigh, and a whole-trace fit flattens toward the
     least-attenuated phase at high f (measured: 7.5 ms at 544 m where
     t*_ray=24 ms); the whole-trace Hanning, in turn, kills the signal
     at near receivers (arrival at the start of the window; measured:
     23 ms at 46 m where t*_ray=2 ms). The group window selects the
     S/Rayleigh group, which is what t*_ray predicts (the twins'
     convention, like the 2-D pilot's tstar_fit, which also does not use
     Hanning).
  B) field x synthetic-1m PAIRS from the paper (the same 77 pairs from
     qef_filter that produced the GLOBAL law Q_ef=9.1 and calibrated
     alfa): t*(d) laws per method + alfa/Qs sensitivity (reported;
     nothing is recalibrated).

Estimators: common/qshift.py (built-in selftest; window/shape biases documented
there). Spectral conventions identical to tstar_of_pair.

Outputs: RESULTS/data/q_sr_vs_cfs.json
         RESULTS/figs/q_sr_vs_cfs.png

Usage (container): 0.Environment/run_madagascar.sh
  "python3 9.Pilot_Studies/11.q_sr_vs_cfs.py"
============================================================================
"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('section')
from qshift import selftest  # noqa: E402
from tstar_estimators import (  # noqa: E402
    MET, OUT_DADOS, OUT_FIGS, QEFJ, frente_campo, frente_gemeos)


def main():
    print('== estimator selftest ==')
    st = selftest(verbose=True)
    if not st['ok']:
        sys.exit('selftest FAILED — aborting analysis')
    qef = json.load(open(QEFJ))
    leis_qef = qef['leis']['GLOBAL']

    print('\n== Part A: FD twins of the 2023_F8 section ==')
    gem = frente_gemeos(leis_qef)
    for cfg in ('vm1', 'vm0', 'dx05'):
        m = gem['medianas'][cfg]
        print('%-5s dense line (n=%d): SR=%5.1f CFS=%5.1f Gauss=%5.1f '
              'ms | CFS/SR=%5.3f | dex vs ray: SR %+0.3f CFS %+0.3f'
              % (cfg, m['n'], m['sr_ms'], m['cfs_ms'], m['gauss_ms'],
                 m['razao_cfs_sr'], m['dex_sr_vs_ray'],
                 m['dex_cfs_vs_ray']))
    print('dx05 vs vm1 |dex| med (SR): %.3f'
          % gem['medianas']['dx05_vs_vm1_med_abs_dex_sr'])
    print('t*(d) laws, dense line (s>=100 m) — ray ground truth: '
          'dt*/dd=%.2e (Q=%s)' % (gem['leis']['ray']['dtstar_dd'],
                                  gem['leis']['ray']['Q_ef']))
    for cfg in ('vm1', 'vm0', 'dx05'):
        print('  %-5s: ' % cfg + ' | '.join(
            '%s Q=%s (dt*/dd=%.2e)'
            % (met, gem['leis'][cfg][met]['Q_ef'],
               gem['leis'][cfg][met]['dtstar_dd']) for met in MET))

    print('\n== Part B: field x synthetic-1m pairs ==')
    cam = frente_campo(qef)

    r_tw = (gem['leis']['vm1']['cfs']['dtstar_dd'] /
            gem['leis']['vm1']['sr']['dtstar_dd'])
    r_ca = (cam['leis']['cfs']['GLOBAL']['dtstar_dd'] /
            cam['leis']['sr']['GLOBAL']['dtstar_dd'])
    veredicto = dict(
        razao_slope_cfs_sr_gemeos_vm1=round(float(r_tw), 2),
        razao_slope_cfs_sr_campo=round(float(r_ca), 2),
        nota=('Under the true Q operator (twins) the two methods '
              'agree within the interference noise; in the field the '
              'CFS doubles the slope of the law => the spectral '
              'distortion of the field is NOT pure constant Q '
              '(source/site residual concentrated at low f, cf. '
              'stf_local): the centroid shift absorbs ALL of the fc '
              'deviation as attenuation, the spectral ratio only the '
              'slope in 4-30 Hz.'))
    print('\n== verdict ==')
    print('CFS/SR (t*(d) law slope): twins vm1 = %.2f | '
          'field = %.2f' % (r_tw, r_ca))
    print(veredicto['nota'])

    res = dict(
        _comment=('Q from the spectral ratio (SR) vs frequency shift '
                  '(CFS, Quan and Harris: numerical match and Gaussian '
                  'closed form). Part A = FD twins (true t*_ray); '
                  'Part B = field / 1-m synthetic pairs of qef_filter '
                  '(nothing recalibrated). t* in ms; laws in s and s/m.'),
        selftest=st, gemeos=gem, campo=cam, veredicto=veredicto)
    pj = os.path.join(OUT_DADOS, 'q_sr_vs_cfs.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)

    # ---- figure -------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    s = np.array(gem['refs']['s_m'], float)
    dd_ref = np.array(gem['refs']['d_m'], float)
    sm = s >= 100.0
    nn = lambda v: np.array([np.nan if x is None else x for x in v])
    a1.plot(s, gem['refs']['tstar_ray_ms'], 'k-', lw=1.6,
            label='t*_ray (in-section)')
    a1.plot(s, gem['refs']['tstar_lei_ms'], '-', color='0.6', lw=1.2,
            label='t*_lei (global field)')
    a1.plot(s, nn(gem['curvas']['vm1']['sr']), '.', color='r', ms=4,
            alpha=0.4, label='SR vm1 (per receiver)')
    a1.plot(s, nn(gem['curvas']['vm1']['cfs']), '.', color='b', ms=4,
            alpha=0.4, label='CFS-match vm1')
    for met, cor, ls in (('sr', 'r', '-'), ('cfs', 'b', '-'),
                         ('gauss', 'c', '--')):
        L = gem['leis']['vm1'][met]
        a1.plot(s[sm], 1e3 * (L['kappa_s'] + L['dtstar_dd'] *
                              dd_ref[sm]), ls, color=cor, lw=1.6,
                label='law %s vm1: Q=%s' % (met.upper(), L['Q_ef']))
    for cfg, cor in (('vm0', 'darkred'), ('dx05', 'm')):
        L = gem['leis'][cfg]['sr']
        a1.plot(s[sm], 1e3 * (L['kappa_s'] + L['dtstar_dd'] *
                              dd_ref[sm]), ':', color=cor, lw=1.0,
                alpha=0.8, label='law SR %s: Q=%s' % (cfg, L['Q_ef']))
    a1.set_xlabel('s (m)')
    a1.set_ylabel('t* (ms)')
    a1.set_ylim(-8, 45)
    a1.set_title('A: FD twins, dense line (group window)')
    a1.legend(fontsize=6.5)
    a1.grid(alpha=0.3)

    cores = dict(sr='0.4', cfs='tab:blue', gauss='tab:cyan')
    xx = np.linspace(0, 800, 40)
    for met in MET:
        pp = [(p['dist'], p[met + '_ms']) for p in cam['pares']
              if p[met + '_ms'] is not None]
        dd, tt = np.array(pp).T
        a2.plot(dd, tt, 'o', ms=3.5, alpha=0.5, color=cores[met],
                label=None)
        g = cam['leis'][met]['GLOBAL']
        a2.plot(xx, 1e3 * (g['kappa_s'] + g['dtstar_dd'] * xx), '-',
                color=cores[met], lw=1.6,
                label='%s: Q_ef=%s' % (met.upper(), g['Q_ef']))
    a2.set_xlabel('distance (m)')
    a2.set_ylabel('t* (ms)')
    a2.set_title('B: field/synthetic-1m (qef_filter pairs)')
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)

    scopes = [sc for sc in cam['leis']['sr']]
    x = np.arange(len(scopes))
    for k, met in enumerate(MET):
        qq = [cam['leis'][met].get(sc, {}).get('Q_ef') or np.nan
              for sc in scopes]
        a3.bar(x + 0.25 * (k - 1), qq, 0.22, color=cores[met],
               label=met.upper())
    a3.set_xticks(x)
    a3.set_xticklabels(scopes, fontsize=7)
    a3.set_ylabel('Q_ef (v_ref=2500 m/s)')
    a3.set_title('B: Q_ef by method and area')
    a3.legend(fontsize=8)
    a3.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    pf = os.path.join(OUT_FIGS, 'q_sr_vs_cfs.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
