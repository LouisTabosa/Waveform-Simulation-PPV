#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_parity_and_nulls.py — Stage 5: what the near-field parity claim
rests on, and what a correlation of this size is worth
============================================================================

Six checks that share the corpus metrics and the field segments. None
needs a new simulation.

A) Paired sign test in the near-field stratum (scaled distance below
   10, areas B-D): the viscoelastic chain against the empirical law.
   This is the evidence behind the parity statement in the abstract.

B) Spread of the attenuation scalar alpha under leave-one-area-out
   refitting of the t*(d) slope, over the far pairs of B-D. It
   measures how material the declared calibration leakage is.

C) Robustness of the three-component PVS ranking when the synthetic
   radial component is rescaled by its measured bias, i.e. whether the
   ranking survives the known distortion of the component partition.

D) A NULL for the best-lag correlations: synthetics with the same
   amplitude spectrum and randomised phase, scored through the
   identical chain. Because the chain optimises a lag per trace, its
   correlations have a floor; this measures that floor, and compares
   it pair by pair with the real correlations.

E) In-band retention of the field peak (2-40 Hz against broadband) on
   the near pairs, since the regulatory claim lives in that stratum
   and the comparison is band-limited.

F) Effective receiver depth (the push-down onto the discrete free
   surface) per factorial configuration.

Output: RESULTS/stage5/data/parity_and_nulls.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_parity_and_nulls.py"
============================================================================
"""
import csv
import glob
import json
import os
import sys
from math import comb

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, VE)
sys.path.insert(0, SCRIPT_DIR)
from stage0_futterman_loao import (                       # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, band_filter, envelope3, fisica,
    flat_bd, loao, read_rsf, load_field_for, usbm, SEG_E2, SEG_LOTE)
from analyze_corpus_visco import (                        # noqa: E402
    metricas_par, spearman, teste_sinal, fontes_do_evento, EVENTOS,
    CHARGE_E2)

VF = os.path.join(PROJ, '5.Elastic_Analysis')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
CSV5 = os.path.join(E5, 'data', 'corpus_visco_metrics.csv')
QEF = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
CONFIGS = ('D10', 'L10dx10', 'L25dx10', 'L50dx10', 'L25dx25',
           'L50dx50')
DT = 1e-4
R_OVER_V = 0.51            # median a_R/a_V measured in the paper
NREAL = 3                  # null realisations per pair


def pares_do_csv(rows, tier, charge):
    out = []
    for r in rows:
        if r['tier'] != tier or not r.get('scale'):
            continue
        out.append(dict(ev=r['evkey'], area=AREA_OF_EV[r['evkey']],
                        st=r['station'], d=float(r['dist_m']),
                        m=float(charge[r['evkey']]),
                        ppv=float(r['ppv_field']),
                        syn_raw=float(r['syn_raw']),
                        scale=float(r['scale']),
                        serial=r['serial']))
    return out


def a22_sinal_near(rows, charge):
    """paired sign test in the near stratum: viscoelastic against the
    empirical law and against the elastic chain."""
    pares = {t: pares_do_csv(rows, t, charge) for t in ('elast',
                                                        'visco')}
    flats = {t: flat_bd(loao(pares[t], fisica(pares[t])))
             for t in ('elast', 'visco')}
    flat_u = flat_bd(loao(pares['elast'], usbm))
    comuns = sorted(set(flats['elast']) & set(flats['visco'])
                    & set(flat_u))
    near = [k for k in comuns
            if flats['elast'][k][1] / np.sqrt(flats['elast'][k][2])
            < 10.0]
    ev_, eu_ = ([flats['visco'][k][0] for k in near],
                [flat_u[k][0] for k in near])
    ee_ = [flats['elast'][k][0] for k in near]
    out = dict(
        n_near=len(near),
        fator_visco=round(float(10 ** np.median(ev_)), 2),
        fator_usbm=round(float(10 ** np.median(eu_)), 2),
        fator_elast=round(float(10 ** np.median(ee_)), 2),
        razao_pareada_visco_usbm=round(float(
            10 ** np.median(np.array(ev_) - np.array(eu_))), 2),
        sinal_visco_pior_que_usbm=teste_sinal(ev_, eu_),
        sinal_visco_pior_que_elast=teste_sinal(ev_, ee_))
    print('A) near (SD<10, B-D): n=%d | visco x%.2f, usbm x%.2f, '
          'elast x%.2f | paired ratio visco/usbm x%.2f | usbm better '
          'on %d/%d (p=%s) | visco worse than elast on %d/%d (p=%s)'
          % (out['n_near'], out['fator_visco'], out['fator_usbm'],
             out['fator_elast'], out['razao_pareada_visco_usbm'],
             out['sinal_visco_pior_que_usbm']['a_ganha'],
             out['sinal_visco_pior_que_usbm']['n_sem_empate'],
             out['sinal_visco_pior_que_usbm']['p'],
             out['sinal_visco_pior_que_elast']['a_ganha'],
             out['sinal_visco_pior_que_elast']['n_sem_empate'],
             out['sinal_visco_pior_que_elast']['p']))
    return out, near, flats


def a24_alfa_loao(charge):
    """spread of the dt*/dd slope (hence of alpha) under
    leave-one-area-out refitting."""
    q = json.load(open(QEF))
    far = [p for p in q['pares']
           if p['area'] != 'E2_2106'
           and p['dist'] / np.sqrt(charge[p['ev']]) >= 10.0]
    d = np.array([p['dist'] for p in far])
    t = np.array([p['tstar'] for p in far])

    def slope(mask):
        x, y = d[mask], t[mask]
        return float(np.cov(x, y, bias=True)[0, 1] / np.var(x))

    s_all = slope(np.ones(len(far), bool))
    out = dict(n_far=len(far), slope_all=float('%.4g' % s_all),
               slope_calibra=4.375e-05, loao={})
    print('B) alpha LOAO: n_far=%d, slope_all=%.4g (calibration 4.375e-5)'
          % (len(far), s_all))
    for a in ('W_1911', 'N_2023', 'S_2023'):
        m = np.array([p['area'] != a for p in far])
        s = slope(m)
        out['loao'][AREA_SHORT[a]] = dict(
            slope=float('%.4g' % s),
            razao_alfa=round(s_all / s, 2))   # alfa ~ 1/slope
        print('  without %s: slope %.4g => alpha ratio %.2f'
              % (AREA_SHORT[a], s, s_all / s))
    rz = [v['razao_alfa'] for v in out['loao'].values()]
    out['spread'] = dict(lo=min(rz), hi=max(rz))
    return out


def _lag_e_janela(rec, dt, geo, fd, r):
    """replica of the alignment step used by the corpus analysis."""
    fs_syn = 1.0 / dt
    nt = rec.shape[0]
    t_syn = np.arange(nt) * dt
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    k = r['idx']
    az = np.arctan2(r['y_m'] - sy, r['x_m'] - sx)
    vz = np.gradient(rec[:, 0, k], dt)
    vx = np.gradient(rec[:, 1, k], dt)
    vy = np.gradient(rec[:, 2, k], dt)
    V = band_filter(-vz, fs_syn)
    R = band_filter(np.cos(az) * vx + np.sin(az) * vy, fs_syn)
    T = band_filter(-np.sin(az) * vx + np.cos(az) * vy, fs_syn)
    tf, fs = fd['t'], fd['fs']
    interp = lambda x: np.interp(tf, t_syn, x, left=0.0, right=0.0)
    sV, sR, sT = interp(V), interp(R), interp(T)
    env_f = envelope3(fd['V'], fd['Lg'], fd['Tr'])
    env_s = envelope3(sV, sR, sT)
    xc = np.correlate(env_f - env_f.mean(), env_s - env_s.mean(),
                      'full')
    lags = np.arange(len(xc)) - (len(env_s) - 1)
    ok = (lags >= 0) & (lags <= int(0.8 * fs))
    lag = int(lags[ok][np.argmax(xc[ok])])
    mwin = (tf >= lag / fs) & (tf <= lag / fs + nt * dt)
    return sV, sR, sT, lag, mwin, fs


def a28_pvs_rescale(charge):
    """per-event PVS ranking with the synthetic radial rescaled."""
    acc = {'orig': [], 'resc': []}
    ev_cfg = json.load(open(EVJSON))
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field:
            continue
        _, p_vi, geo = fontes_do_evento(ev)
        rec, _ = read_rsf(p_vi)
        rows = []
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            fd = field[serial]
            sV, sR, sT, lag, mwin, fs = _lag_e_janela(rec, DT, geo,
                                                      fd, r)

            def jan(x):
                y = np.zeros_like(x)
                y[lag:] = x[:len(x) - lag]
                return y[mwin]
            pv_f = float(np.sqrt(fd['V'][mwin] ** 2
                                 + fd['Lg'][mwin] ** 2
                                 + fd['Tr'][mwin] ** 2).max())
            pv_o = float(np.sqrt(jan(sV) ** 2 + jan(sR) ** 2
                                 + jan(sT) ** 2).max())
            pv_r = float(np.sqrt(jan(sV) ** 2
                                 + (R_OVER_V * jan(sR)) ** 2
                                 + jan(sT) ** 2).max())
            rows.append((pv_f, pv_o, pv_r))
        if len(rows) < 3:
            continue
        f, o, rr = zip(*rows)
        acc['orig'].append(spearman(f, o))
        acc['resc'].append(spearman(f, rr))
    out = dict(n_eventos=len(acc['orig']),
               mediana_orig=round(float(np.median(acc['orig'])), 3),
               mediana_resc=round(float(np.median(acc['resc'])), 3),
               r_over_v=R_OVER_V)
    print('C) PVS rescaled: n_ev=%d | orig %+.2f -> radial x%.2f: %+.2f'
          % (out['n_eventos'], out['mediana_orig'], R_OVER_V,
             out['mediana_resc']))
    return out


def _fase_rand(x, rng):
    X = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    Xr = np.abs(X) * np.exp(1j * ph)
    return np.fft.irfft(Xr, n=len(x))


def a23_nulo(rows, charge):
    """best-lag correlation against a phase-randomised synthetic;
    besides the absolute level, it compares PAIRWISE with the real
    correlation of each pair."""
    ev_cfg = json.load(open(EVJSON))
    rng = np.random.default_rng(7)
    real = {(r['evkey'], r['station'], r['tier']): float(r['corr'])
            for r in rows if r.get('corr')}
    nulos = {'elast': [], 'visco': []}
    ganha = {'elast': [0, 0], 'visco': [0, 0]}
    for ev in EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field:
            continue
        p_el, p_vi, geo = fontes_do_evento(ev)
        for tier, p in (('elast', p_el), ('visco', p_vi)):
            rec, dt = read_rsf(p)
            for r in geo['receivers']:
                serial = next(
                    (s for s, fd in field.items()
                     if abs(fd['xm'] - r['x_m']) < 1.0
                     and abs(fd['ym'] - r['y_m']) < 1.0), None)
                if serial is None:
                    continue
                fd = field[serial]
                nn = []
                for _ in range(NREAL):
                    rr = np.stack(
                        [_fase_rand(rec[:, c, r['idx']], rng)
                         for c in range(3)], axis=1)[:, :, None]
                    m = metricas_par(rr, dt, geo, fd, dict(r, idx=0))
                    if m is not None:
                        nn.append(m['corr'])
                if not nn:
                    continue
                nulos[tier] += nn
                rv = real.get((ev, 'R%02d' % r['idx'], tier))
                if rv is not None:
                    ganha[tier][1] += 1
                    if rv > np.median(nn):
                        ganha[tier][0] += 1
    def p_bin(w, n):
        w2 = max(w, n - w)
        return float('%.2g' % min(1.0, 2.0 * sum(
            comb(n, k) for k in range(w2, n + 1)) / 2.0 ** n))

    out = {t: dict(n=len(v),
                   mediana=round(float(np.median(v)), 3),
                   p90=round(float(np.percentile(v, 90)), 3),
                   real_acima_do_nulo='%d/%d' % tuple(ganha[t]),
                   sinal_p=p_bin(*ganha[t]))
           for t, v in nulos.items()}
    for t in out:
        print('D) null %s: med %.3f p90 %.3f | real > null in %s '
              '(p=%s)' % (t, out[t]['mediana'], out[t]['p90'],
                          out[t]['real_acima_do_nulo'],
                          out[t]['sinal_p']))
    return out


def a26_retencao(rows, near_keys):
    """in-band (2-40 Hz) vs broadband peak retention, near pairs."""
    serial_de = {(r['evkey'], r['station']): r['serial']
                 for r in rows if r['tier'] == 'visco'}
    idx_e2 = json.load(open(os.path.join(SEG_E2, 'index.json')))
    idx_lo = json.load(open(os.path.join(
        SEG_LOTE, 'index.json')))['segmentos']
    ret = []
    for ev, st in near_keys:
        serial = serial_de.get((ev, st))
        if ev == '2':
            m = next(x for x in idx_e2 if x['rec'] == serial
                     and x['blast'] == 'Assinatura')
            path = os.path.join(SEG_E2, '%s_Assinatura.csv' % serial)
        else:
            m = next(x for x in idx_lo if x['evkey'] == ev
                     and x['rec'] == serial)
            path = os.path.join(SEG_LOTE, m['csv'])
        d = np.genfromtxt(path, delimiter=',', names=True)
        fs = 1.0 / (d['Time_s'][1] - d['Time_s'][0])
        v = d['Vert_mmps'] - d['Vert_mmps'].mean()
        r = float(np.max(np.abs(band_filter(v, fs)))
                  / (np.max(np.abs(v)) + 1e-30))
        ret.append(dict(ev=ev, st=st, serial=serial,
                        retencao=round(r, 2)))
    med = float(np.median([x['retencao'] for x in ret]))
    out = dict(n=len(ret),
               mediana=round(med, 2),
               minimo=round(min(x['retencao'] for x in ret), 2),
               maximo=round(max(x['retencao'] for x in ret), 2),
               pares=ret)
    print('E) in-band retention (near, n=%d): median %.2f '
          '(%.2f-%.2f)' % (out['n'], out['mediana'], out['minimo'],
                           out['maximo']))
    return out


def a27_profundidades():
    """receiver push-down per factorial configuration."""
    out = {}
    for cfg in CONFIGS:
        push = []
        for g in glob.glob(os.path.join(MRES, '*__%s' % cfg,
                                        'geometry_effective.json')):
            for r in json.load(open(g))['receivers']:
                p = r.get('pushed_m')
                if p is None and 'z_nominal_m' in r:
                    p = r['z_m'] - r['z_nominal_m']
                if p is not None:
                    push.append(float(p))
        if push:
            out[cfg] = dict(n=len(push),
                            mediana=round(float(np.median(push)), 1),
                            p90=round(float(np.percentile(push, 90)),
                                      1),
                            maximo=round(float(max(push)), 1))
            print('F) %-8s n=%3d push-down med %.1f p90 %.1f max %.1f'
                  % (cfg, out[cfg]['n'], out[cfg]['mediana'],
                     out[cfg]['p90'], out[cfg]['maximo']))
    return out


def main():
    ev_cfg = json.load(open(EVJSON))
    charge = {k: v.get('charge_kg')
              for k, v in ev_cfg['events'].items()}
    charge['2'] = CHARGE_E2
    rows = list(csv.DictReader(open(CSV5)))

    out = dict(_comment='Supporting statistics for the near-field '
                        'parity claim, the attenuation-scalar leakage '
                        'and the alignment floor of the chain.')
    out['a22_sinal_near'], near, _ = a22_sinal_near(rows, charge)
    out['a24_alfa_loao'] = a24_alfa_loao(charge)
    out['a28_pvs_rescale'] = a28_pvs_rescale(charge)
    out['a26_retencao_near'] = a26_retencao(rows, near)
    out['a27_profundidades'] = a27_profundidades()
    out['a23_nulo'] = a23_nulo(rows, charge)

    pj = os.path.join(E5, 'data', 'parity_and_nulls.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
