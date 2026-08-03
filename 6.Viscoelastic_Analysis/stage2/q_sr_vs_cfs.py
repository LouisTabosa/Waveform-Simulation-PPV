#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
q_sr_vs_cfs.py — Stage 2: Q via spectral ratio (SR) vs frequency shift
                 (CFS, Quan & Harris 1997)
============================================================================

Question: does the resulting Q change if, instead of the spectral-ratio
slope, we use the frequency-centroid shift? Two fronts:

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
     convention, like stage1's tstar_fit, which also does not use
     Hanning).
  B) field x synthetic-1m PAIRS from the paper (the same 77 pairs from
     qef_filter that produced the GLOBAL law Q_ef=9.1 and calibrated
     alfa): t*(d) laws per method + alfa/Qs sensitivity (REPORTED;
     nothing is recalibrated, qef_filter.json is left untouched).

Estimators: qshift.py (built-in selftest; window/shape biases documented
there). Spectral conventions identical to tstar_of_pair.

Outputs: RESULTS/stage2/data/q_sr_vs_cfs.json
         RESULTS/stage2/figs/q_sr_vs_cfs.png

Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage2/q_sr_vs_cfs.py"
============================================================================
"""
import csv
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
VF = os.path.join(PROJ, '5.Elastic_Analysis')
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, VF)
from qshift import (tstar_sr, tstar_cfs_match,               # noqa: E402
                    tstar_cfs_gauss, selftest)

SEC = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8')
SEC05 = os.path.join(VE, 'RESULTS', 'stage2', 'section_F8_dx05')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_FIGS, exist_ok=True)
QEFJ = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
METR = os.path.join(VF, 'RESULTS', 'data', 'metrics_batch.csv')
CALJ = os.path.join(VE, 'RESULTS', 'stage1', 'data', 'calibrate_alpha.json')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
V_REF = 2500.0
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}
MET = ('sr', 'cfs', 'gauss')


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    n3 = int((re.findall(r'\bn3=(\d+)', txt) or ['1'])[-1])
    d3m = re.findall(r'\bd3=([-\d.eE+]+)', txt)
    d3 = float(d3m[-1]) if d3m else 0.0
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(n3, g('2'),
                                                  g('1')), d3


def ms2(v):
    """s -> ms rounded (None-safe)."""
    return round(1e3 * float(v), 2) if v is not None else None


def env(x):
    """|hilbert| via FFT (pure numpy, as in correct25d)."""
    nf = int(2 ** np.ceil(np.log2(2 * len(x))))
    X = np.fft.fft(x, nf)
    h = np.zeros(nf)
    h[0] = 1.0
    h[1:nf // 2] = 2.0
    h[nf // 2] = 1.0
    return np.abs(np.fft.ifft(X * h)[:len(x)])


def janela_grupo(ve, dt, antes=0.15, depois=0.35, rampa=0.05):
    """Cosine-ramp window centered on the peak of the ELASTIC trace's
    envelope (dominant S/Rayleigh group); the SAME window is applied to
    both twins. `antes` covers the visco's early arrival (~25 ms,
    see validate_stage2.py); `depois` covers the dispersive tail."""
    n = len(ve)
    t = np.arange(n) * dt
    tpk = float(np.argmax(env(ve))) * dt
    ramp = lambda u: 0.5 * (1.0 - np.cos(np.pi * np.clip(u, 0.0, 1.0)))
    return (ramp((t - (tpk - antes - rampa)) / rampa) *
            ramp(((tpk + depois + rampa) - t) / rampa))


# =====================================================================
# Front A — FD twins of the section
# =====================================================================
def frente_gemeos(leis_qef):
    par = json.load(open(os.path.join(SEC, 'par.json')))
    sel = json.load(open(os.path.join(
        OUT_DADOS, 'section_selection.json')))['escolha']
    s0 = par['s_range_m'][0]
    oz = par['oz_m']
    xsrc, zsrc = par['fonte']['x_grid_m'], par['fonte']['z_grid_m']
    alfa = par['alfa']
    qs_of = {i: alfa * v for i, v in LITO_VS.items()}
    vsg = read_rsf(os.path.join(SEC, 'vs.rsf'))[0][0]
    idg = read_rsf(os.path.join(SEC, 'id.rsf'))[0][0]
    ktopo = np.array([np.nonzero(np.round(idg[j]) > 0)[0][0]
                      if (np.round(idg[j]) > 0).any() else 0
                      for j in range(idg.shape[0])])

    # straight ray clamped below the topo (ratio_vs_futterman convention)
    def tstar_ray(xr, zr):
        d = float(np.hypot(xr - xsrc, zr - zsrc))
        nseg = max(2, int(2 * d))
        tt = np.linspace(0.0, 1.0, nseg)
        jj = np.clip(np.round(xsrc + tt * (xr - xsrc)).astype(int),
                     0, vsg.shape[0] - 1)
        kk = np.clip(np.round(zsrc + tt * (zr - zsrc) - oz).astype(int),
                     0, vsg.shape[1] - 1)
        kk = np.maximum(kk, ktopo[jj] + 1)
        kk = np.clip(kk, 0, vsg.shape[1] - 1)
        ids = np.round(idg[jj, kk]).astype(int)
        vs = vsg[jj, kk]
        qs = np.vectorize(lambda i: qs_of.get(i, qs_of[3]))(ids)
        m = vs > 0
        seg = d / nseg
        return float(np.sum(seg / (vs[m] * qs[m]))), d

    recs = par['receptores']
    dens = [(i, m) for i, m in enumerate(recs)
            if m['tipo'] == 'densa' and m['along_m'] >= 25]

    refs = dict(s_m=[], d_m=[], tstar_ray_ms=[], tstar_lei_ms=[])
    for _, m in dens:
        ts, d = tstar_ray(m['along_m'] - s0, m['z_secao_m'])
        lei = max(0.0, leis_qef['kappa_s'] + leis_qef['dtstar_dd'] * d)
        refs['s_m'].append(m['along_m'])
        refs['d_m'].append(round(d, 1))
        refs['tstar_ray_ms'].append(round(1e3 * ts, 2))
        refs['tstar_lei_ms'].append(round(1e3 * lei, 2))

    configs = dict(
        vm1=(SEC, 'dat_elast_v1.rsf', 'dat_visco_v1.rsf'),
        vm0=(SEC, 'dat_elast.rsf', 'dat_visco.rsf'),
        dx05=(SEC05, 'dat_elast_v1.rsf', 'dat_visco_v1.rsf'))
    curvas, dats = {}, {}
    for cfg, (base, fe, fv) in configs.items():
        de, dt = read_rsf(os.path.join(base, fe))
        dv, _ = read_rsf(os.path.join(base, fv))
        fs = 1.0 / dt
        dats[cfg] = (de, dv, dt, fs)
        cur = {k: [] for k in MET}
        for i, _ in dens:
            ve = -np.gradient(de[:, 0, i], dt)
            vv = -np.gradient(dv[:, 0, i], dt)
            w = janela_grupo(ve, dt)
            ve, vv = ve * w, vv * w
            cur['sr'].append(ms2(tstar_sr(ve, vv, fs, window=False)))
            cur['cfs'].append(ms2(tstar_cfs_match(ve, vv, fs,
                                                  window=False)))
            cur['gauss'].append(ms2(tstar_cfs_gauss(ve, vv, fs,
                                                    window=False)))
        curvas[cfg] = cur

    # medians and comparisons (arrays aligned on `dens`)
    def arr(cfg, k):
        return np.array([np.nan if v is None else v
                         for v in curvas[cfg][k]])

    ray = np.array(refs['tstar_ray_ms'])
    med = {}
    for cfg in configs:
        a_sr, a_cfs, a_g = arr(cfg, 'sr'), arr(cfg, 'cfs'), arr(cfg,
                                                                'gauss')
        m = (np.isfinite(a_sr) & np.isfinite(a_cfs) & (a_sr > 0) &
             (a_cfs > 0))
        med[cfg] = dict(
            n=int(m.sum()),
            sr_ms=round(float(np.nanmedian(a_sr)), 2),
            cfs_ms=round(float(np.nanmedian(a_cfs)), 2),
            gauss_ms=round(float(np.nanmedian(a_g)), 2),
            razao_cfs_sr=round(float(np.median(a_cfs[m] / a_sr[m])), 3),
            dex_cfs_vs_sr=round(float(np.median(
                np.log10(a_cfs[m] / a_sr[m]))), 3),
            dex_sr_vs_ray=round(float(np.nanmedian(
                np.log10(a_sr[m] / ray[m]))), 3),
            dex_cfs_vs_ray=round(float(np.nanmedian(
                np.log10(a_cfs[m] / ray[m]))), 3))
    m5 = (np.isfinite(arr('vm1', 'sr')) & (arr('vm1', 'sr') > 0) &
          np.isfinite(arr('dx05', 'sr')) & (arr('dx05', 'sr') > 0))
    med['dx05_vs_vm1_med_abs_dex_sr'] = round(float(np.nanmedian(np.abs(
        np.log10(arr('dx05', 'sr')[m5] / arr('vm1', 'sr')[m5])))), 3)

    # t*(d) laws on the dense line (s>=100 m: outside the source/near-
    # field zone) — comparison AT THE LAW LEVEL, like Front B; the law
    # of t*_ray itself is the ground truth of the medium model
    d_arr = np.array(refs['d_m'])
    s_arr = np.array(refs['s_m'])
    msel = s_arr >= 100.0
    leis_gem = dict(ray=lei_fit(d_arr[msel], 1e-3 * ray[msel]))
    for cfg in configs:
        leis_gem[cfg] = {}
        for k in MET:
            a = arr(cfg, k)
            mm = msel & np.isfinite(a)
            leis_gem[cfg][k] = lei_fit(d_arr[mm], 1e-3 * a[mm])

    # stations (vm1 and vm0)
    est = []
    for i, e in enumerate(sel['estacoes']):
        ts, d = tstar_ray(e['along_m'] - s0, e['z_secao_m'])
        lei = max(0.0, leis_qef['kappa_s'] + leis_qef['dtstar_dd'] * d)
        row = dict(estacao=e['nome'], d_m=round(d, 1),
                   near_field=bool(d < 100),
                   tstar_ray_ms=round(1e3 * ts, 2),
                   tstar_lei_ms=round(1e3 * lei, 2))
        for cfg in ('vm1', 'vm0'):
            de, dv, dt, fs = dats[cfg]
            ve = -np.gradient(de[:, 0, i], dt)
            vv = -np.gradient(dv[:, 0, i], dt)
            w = janela_grupo(ve, dt)
            ve, vv = ve * w, vv * w
            for k, f in (('sr', tstar_sr), ('cfs', tstar_cfs_match),
                         ('gauss', tstar_cfs_gauss)):
                row['%s_%s_ms' % (k, cfg)] = ms2(f(ve, vv, fs,
                                                   window=False))
        est.append(row)
        print('%s d=%3.0f%s | ray=%5.1f law=%5.1f | vm1: SR=%5.1f '
              'CFS=%5.1f Gauss=%5.1f ms'
              % (row['estacao'], d, '*NF' if row['near_field'] else '  ',
                 row['tstar_ray_ms'], row['tstar_lei_ms'],
                 row['sr_vm1_ms'], row['cfs_vm1_ms'],
                 row['gauss_vm1_ms']))
    return dict(refs=refs, curvas=curvas, medianas=med, leis=leis_gem,
                estacoes=est)


# =====================================================================
# Front B — field x synthetic-1m pairs (paper's Q_ef law)
# =====================================================================
def lei_fit(dd, tt):
    c1, c0 = np.polyfit(dd, tt, 1)
    Q = 1.0 / (c1 * V_REF) if c1 > 0 else None
    return dict(kappa_s=round(float(c0), 5), dtstar_dd=float(c1),
                Q_ef=round(float(Q), 1) if Q else None, n=len(dd))


def frente_campo(qef):
    from stf_transfer import AREAS, load_field, syn_V_on_field
    ev_cfg = json.load(open(EVJSON))
    dist_of = {}
    for r in csv.DictReader(open(METR)):
        if r['comp'] == 'V' and r['config'] == '1m':
            dist_of[(r['evkey'], r['serial'])] = float(r['dist_m'])
    sr_prev = {(p['ev'], p['rec']): p['tstar'] for p in qef['pares']}

    pares = []
    for area, (events, _) in AREAS.items():
        for ev in events:
            field = load_field(ev, ev_cfg)
            for serial in field:
                try:
                    xf, xs, fs = syn_V_on_field(ev, serial, field)
                except StopIteration:
                    continue
                ts_sr = tstar_sr(xs, xf, fs)      # ref=synth., obs=field
                if ts_sr is None:
                    continue
                d = dist_of.get((ev, serial))
                if d is None:
                    continue
                pares.append(dict(
                    area=area, ev=ev, rec=serial, dist=d,
                    sr_ms=ms2(ts_sr),
                    cfs_ms=ms2(tstar_cfs_match(xs, xf, fs)),
                    gauss_ms=ms2(tstar_cfs_gauss(xs, xf, fs)),
                    sr_prev_ms=ms2(sr_prev.get((ev, serial)))))
    dch = [abs(p['sr_ms'] - p['sr_prev_ms']) for p in pares
           if p['sr_prev_ms'] is not None]
    sanity = round(float(np.median(dch)), 3) if dch else None
    print('field: %d pairs; sanity |t*_SR - qef_filter| median = %s ms '
          '(n=%d)' % (len(pares), sanity, len(dch)))

    leis = {}
    for met in MET:
        leis[met] = {}
        for scope in list(AREAS) + ['GLOBAL']:
            sub = [(p['dist'], 1e-3 * p[met + '_ms']) for p in pares
                   if p[met + '_ms'] is not None and
                   (scope == 'GLOBAL' or p['area'] == scope)]
            if len(sub) < 4:
                continue
            dd, tt = np.array(sub).T
            leis[met][scope] = lei_fit(dd, tt)
        g = leis[met]['GLOBAL']
        print('  GLOBAL law %-5s: kappa=%5.1f ms, dt*/dd=%.2e s/m '
              '-> Q_ef=%s (n=%d)'
              % (met, 1e3 * g['kappa_s'], g['dtstar_dd'],
                 g['Q_ef'], g['n']))

    # alfa sensitivity (REPORTED, nothing recalibrated):
    # alfa = S_por_m/slope  =>  alfa_met = alfa_SR * slope_SR/slope_met
    cal = json.load(open(CALJ))
    anc = cal['ancora']
    sens = dict(alfa_sr=anc['alfa'], slope_sr=anc['slope_global'],
                Qs_sr=cal['Qs'])
    for met in ('cfs', 'gauss'):
        sl = leis[met]['GLOBAL']['dtstar_dd']
        if sl > 0:
            fator = anc['slope_global'] / sl
            sens['alfa_' + met] = round(anc['alfa'] * fator, 6)
            sens['Qs_' + met] = {k: round(v * fator, 1)
                                 for k, v in cal['Qs'].items()}
            sens['fator_' + met] = round(fator, 3)
    return dict(n=len(pares), sanity_med_abs_dsr_ms=sanity, leis=leis,
                sens_alfa=sens, pares=pares)


def main():
    print('== estimator selftest ==')
    st = selftest(verbose=True)
    if not st['ok']:
        sys.exit('selftest FAILED — aborting analysis')
    qef = json.load(open(QEFJ))
    leis_qef = qef['leis']['GLOBAL']

    print('\n== Front A: FD twins of the 2023_F8 section ==')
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

    print('\n== Front B: field x synthetic-1m pairs ==')
    cam = frente_campo(qef)

    r_tw = (gem['leis']['vm1']['cfs']['dtstar_dd'] /
            gem['leis']['vm1']['sr']['dtstar_dd'])
    r_ca = (cam['leis']['cfs']['GLOBAL']['dtstar_dd'] /
            cam['leis']['sr']['GLOBAL']['dtstar_dd'])
    veredicto = dict(
        razao_slope_cfs_sr_gemeos_vm1=round(float(r_tw), 2),
        razao_slope_cfs_sr_campo=round(float(r_ca), 2),
        nota=('Sob operador Q verdadeiro (gêmeos) os dois métodos '
              'concordam dentro do ruído de interferência; no campo o '
              'CFS dobra a inclinação da lei => a distorção espectral '
              'do campo NÃO é constante-Q pura (resíduo de fonte/sítio '
              'concentrado em baixa f, cf. stf_local_f8): o shift de '
              'centroide absorve TODO o desvio de fc como atenuação, a '
              'razão espectral só a inclinação em 4-30 Hz.'))
    print('\n== verdict ==')
    print('CFS/SR (t*(d) law slope): twins vm1 = %.2f | '
          'field = %.2f' % (r_tw, r_ca))
    print(veredicto['nota'])

    res = dict(
        _comment=('Q por razão espectral (SR) vs shift de frequência '
                  '(CFS Quan&Harris: match numérico e forma fechada '
                  'gaussiana). Frente A = gêmeos FD (verdade t*_ray); '
                  'Frente B = pares campo/sintético-1m do qef_filter '
                  '(nada recalibrado). t* em ms; leis em s e s/m.'),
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
