#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 8.Viscoelastic_Analysis/07.heldout_per_fold.py (held-out
evaluation with the physics calibrated per fold).

The method is documented in that script.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import repo_paths as RP

from loao_chain import (                           # noqa: E402
    AREAS, AREA_OF_EV, AREA_SHORT, read_rsf, load_field_for, strat_sd,
    flat_bd, usbm)
import dataset_metrics as E5                              # noqa: E402
import residual_learner as E6                                   # noqa: E402

D7 = RP.ANALYSIS_DATA
CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
JS_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.json')
JS_E6 = os.path.join(RP.ANALYSIS_DATA, 'residual_learner.json')
JS_ALFA = os.path.join(RP.VISCO_DATA, 'calibrate_alpha_per_fold.json')

A = 'E2_2106'
FOLD = {'W_1911': 'sem_B', 'N_2023': 'sem_C', 'S_2023': 'sem_D', A: 'BD'}
FOLDS = ('pub', 'sem_B', 'sem_C', 'sem_D', 'BD')
VARIANTES = ('publicado', 'publicado_sem_A', 'estrito', 'estrito_com_A')
CADEIAS = {
    'usbm': lambda: usbm,
    'lei_dm': lambda: E6.lei_dm,
    'elast_escala': lambda: E6.fisica('escala'),
    'visco_escala': lambda: E6.fisica('escala'),
    'visco_pico': lambda: E6.fisica('pico'),
    'hibrido': lambda: E6.aprendiz('escala', E6.CONJUNTOS['fis_d']),
}


def dat_de(ev, fold):
    base = ev
    run = base if fold == 'pub' else '%s__fold_%s' % (base, fold)
    return os.path.join(RP.VISCO_RUNS, run, 'dat_visco_vm1.rsf')


def le_dat(hdr):
    """(rec, dt), or None if the run is missing or incomplete."""
    if not os.path.exists(hdr):
        return None
    try:
        rec, dt = read_rsf(hdr)
    except (OSError, ValueError):
        return None
    return (rec, dt) if np.isfinite(rec).all() else None


def coleta(carga):
    """pf[fold] = list of viscoelastic pairs of that run."""
    ev_cfg = json.load(open(E5.EVJSON))
    pf = {f: [] for f in FOLDS}
    cobertura = {f: [] for f in FOLDS}
    for ev in E5.EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field or carga.get(ev) is None:
            continue
        _, _, geo = E5.fontes_do_evento(ev)
        for fold in FOLDS:
            lido = le_dat(dat_de(ev, fold))
            if lido is None:
                continue
            rec, dt = lido
            cobertura[fold].append(ev)
            for r in geo['receivers']:
                serial = next((s for s, fd in field.items()
                               if abs(fd['xm'] - r['x_m']) < 1.0
                               and abs(fd['ym'] - r['y_m']) < 1.0), None)
                if serial is None:
                    continue
                m = E5.metricas_par(rec, dt, geo, field[serial], r)
                if m is None:
                    continue
                pf[fold].append(dict(
                    ev=ev, area=AREA_OF_EV[ev], st='R%02d' % r['idx'],
                    serial=serial, fold=fold, d=round(r['dist3d_m'], 1),
                    m=float(carga[ev]), ppv=m['ppv_field'],
                    syn_raw=m['syn_raw'], scale=m['scale'],
                    corr=m['corr'], lag_s=m['lag_s'], fc_syn=m['fc_syn'],
                    fc_field=m['fc_field'], pvs_syn=m['pvs_syn_raw'],
                    pvs_field=m['pvs_field']))
        print('%-9s folds: %s' % (ev, ' '.join(
            f for f in FOLDS if ev in cobertura[f])))
    return pf, cobertura


def le_csv(tier, carga):
    out, seen = [], set()
    for r in csv.DictReader(open(CSV_E5)):
        k = (r['evkey'], r['station'])
        if r['tier'] != tier or k in seen or carga.get(r['evkey']) is None:
            continue
        seen.add(k)
        out.append(dict(ev=r['evkey'], area=AREA_OF_EV[r['evkey']],
                        st=r['station'], d=float(r['dist_m']),
                        m=float(carga[r['evkey']]),
                        ppv=float(r['ppv_field']),
                        syn_raw=float(r['syn_raw']),
                        scale=float(r['scale']), corr=float(r['corr']),
                        fc_syn=float(r['fc_syn']),
                        fc_field=float(r['fc_field']),
                        pvs_syn=float(r['pvs_syn_raw']),
                        pvs_field=float(r['pvs_field'])))
    return out


# ---------------------------------------------------------------------
# LOAO per variant
# ---------------------------------------------------------------------
def loao_var(pf, var, prever, mascara, cob, fonte_A=None):
    """errors in the format of loao(), with training/test per variant.
    fonte_A: run of the pairs of A in the training of estrito_com_A
    (default: the sem_K run of the fold; 'BD'/'pub' for sensitivity only)."""
    errs, treinos = {}, {}
    estrito = var.startswith('estrito')
    for area in AREAS:
        k = FOLD[area]
        ft = k if estrito else 'pub'
        fr = 'pub' if (area == A or not estrito) else k
        teste = [p for p in pf[ft] if p['area'] == area]
        train = [p for p in pf[fr] if p['area'] not in (area, A)]
        fa = {'publicado': 'pub',
              'estrito_com_A': fonte_A or k}.get(var)
        if fa and area != A:
            train += [p for p in pf[fa] if p['area'] == A]
        if mascara:
            ok = set(cob[k])
            teste = [p for p in teste if p['ev'] in ok]
            if area != A:
                train = [p for p in train if p['area'] == A or p['ev'] in ok]
        if not teste or not train:
            continue
        pred = prever(train, teste)
        sgn = np.log10(pred / np.array([p['ppv'] for p in teste]))
        errs[area] = (np.abs(sgn), np.array([p['d'] for p in teste]),
                      np.array([p['m'] for p in teste]),
                      [(p['ev'], p['st']) for p in teste], sgn)
        treinos[AREA_SHORT[area]] = dict(
            n_treino=len(train), n_teste=len(teste),
            eventos_teste=sorted({p['ev'] for p in teste}))
    return errs, treinos


def resume(errs):
    r = E6.resume(errs)
    r['por_evento_dex'] = {}
    for a, t in errs.items():
        for e, k in zip(t[0], t[3]):
            r['por_evento_dex'].setdefault(k[0], []).append(float(e))
    r['por_evento_dex'] = {e: round(float(np.median(v)), 3)
                           for e, v in r['por_evento_dex'].items()}
    return r


def sinal_eventos(fa, fb):
    """A errs less than B: per pair and per event (median difference)."""
    ks = sorted(set(fa) & set(fb))
    dif = np.array([fa[k][0] - fb[k][0] for k in ks])
    ev = {}
    for k, d in zip(ks, dif):
        ev.setdefault(k[0], []).append(d)
    dev = np.array([np.median(v) for v in ev.values()])
    out = dict(n_pares=len(ks), med_dif_dex=round(float(np.median(dif)), 3)
               if len(ks) else None,
               pares=E5.teste_sinal(-dif, np.zeros_like(dif)),
               eventos=E5.teste_sinal(-dev, np.zeros_like(dev)),
               n_eventos=len(dev))
    try:
        from scipy.stats import wilcoxon
        if len(dev) >= 5 and np.any(dev != 0):
            out['wilcoxon_eventos_p'] = float('%.2g' % wilcoxon(dev).pvalue)
    except ImportError:
        pass
    return out


def heldout(pf, cob, pares_pub):
    """Waveform, spectrum and ranking with the held-out synthetic."""
    sel = []
    for area, k in FOLD.items():
        sel += [p for p in pf[k] if p['area'] == area]
    chaves = {(p['ev'], p['st']) for p in sel}
    pub = {(p['ev'], p['st']): p for p in pares_pub if (p['ev'], p['st'])
           in chaves}
    ho = {(p['ev'], p['st']): p for p in sel}
    ks = sorted(set(ho) & set(pub))
    cv = np.array([ho[k]['corr'] for k in ks])
    cp = np.array([pub[k]['corr'] for k in ks])
    out = dict(n_pares=len(ks), n_eventos=len({k[0] for k in ks}),
               corr_mediana_heldout=round(float(np.median(cv)), 3),
               corr_mediana_publicado=round(float(np.median(cp)), 3),
               corr_sinal=E5.teste_sinal(cv, cp))
    ff = np.array([ho[k]['fc_field'] for k in ks])
    fh = np.array([ho[k]['fc_syn'] for k in ks])
    fp = np.array([pub[k]['fc_syn'] for k in ks])
    out['fc'] = dict(campo=round(float(np.median(ff)), 2),
                     heldout=round(float(np.median(fh)), 2),
                     publicado=round(float(np.median(fp)), 2),
                     vies_heldout=round(float(np.median(fh - ff)), 2),
                     vies_publicado=round(float(np.median(fp - ff)), 2))
    rk = {}
    for ev in sorted({k[0] for k in ks}):
        kk = [k for k in ks if k[0] == ev]
        if len(kk) < 3:
            continue
        f = [ho[k]['ppv'] for k in kk]
        rk[ev] = dict(heldout=round(E5.spearman(f, [ho[k]['syn_raw']
                                                    for k in kk]), 3),
                      publicado=round(E5.spearman(f, [pub[k]['syn_raw']
                                                      for k in kk]), 3))
    out['ranking'] = dict(
        por_evento=rk, n_eventos=len(rk),
        mediana_heldout=round(float(np.median([v['heldout']
                                               for v in rk.values()])), 3)
        if rk else None,
        mediana_publicado=round(float(np.median(
            [v['publicado'] for v in rk.values()])), 3) if rk else None)
    return out, ho


# ---------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------
def portao_g1(pf, pub_csv):
    ref = {(p['ev'], p['st']): p for p in pub_csv}
    pior = dict(corr=0.0, scale=0.0, syn_raw=0.0, fc_syn=0.0, pvs_syn=0.0)
    n = 0
    for p in pf['pub']:
        q = ref.get((p['ev'], p['st']))
        if q is None:
            continue
        n += 1
        pior['corr'] = max(pior['corr'], abs(p['corr'] - q['corr']))
        pior['fc_syn'] = max(pior['fc_syn'], abs(p['fc_syn'] - q['fc_syn']))
        for c in ('scale', 'syn_raw', 'pvs_syn'):
            pior[c] = max(pior[c], abs(p[c] / q[c] - 1.0))
    ok = (n == len(ref) and pior['corr'] <= 5e-4 and pior['fc_syn'] <= 5e-3
          and max(pior['scale'], pior['syn_raw'], pior['pvs_syn']) <= 1e-5)
    print('G1 metrics of the base run vs dataset_metrics.csv: n=%d/%d %s %s'
          % (n, len(ref), {k: float('%.1e' % v) for k, v in pior.items()},
             'OK' if ok else '!! DIVERGE'))
    if not ok:
        raise SystemExit('G1 failed')
    return dict(n=n, pior=pior, ok=True)


def portao_g2(res, pub_novo):
    e5 = json.load(open(JS_E5))['q4_ppv_loao']
    e6 = json.load(open(JS_E6))['cadeias']
    alvo = {'usbm': (e5['usbm']['por_area'], e5['usbm']['pooled_bd_factor']),
            'elast_escala': (e5['elast']['por_area'],
                             e5['elast']['pooled_bd_factor']),
            'visco_escala': (e5['visco']['por_area'],
                             e5['visco']['pooled_bd_factor']),
            'visco_pico': (e6['fisica_pico']['por_area'],
                           e6['fisica_pico']['factor_bd']),
            'lei_dm': (e6['lei_dm']['por_area'], e6['lei_dm']['factor_bd']),
            'hibrido': (e6['hibrido']['por_area'],
                        e6['hibrido']['factor_bd'])}
    ruim = []
    for c, (por, bd) in alvo.items():
        r = res[c]
        if r['factor_bd'] != bd:
            ruim.append('%s pooled %.2f != %.2f' % (c, r['factor_bd'], bd))
        for a, v in por.items():
            if r['por_area'].get(a) != v:
                ruim.append('%s %s %s != %s' % (c, a, r['por_area'].get(a), v))
    cmed = round(float(np.median([p['corr'] for p in pub_novo])), 3)
    if cmed != 0.359:
        ruim.append('median corr %.3f != 0.359' % cmed)
    print('G2 variant "publicado" vs reference outputs: %s'
          % ('OK (%s)' % ', '.join('%s x%.2f' % (c, res[c]['factor_bd'])
                                   for c in alvo) if not ruim
             else '!! ' + '; '.join(ruim)))
    if ruim:
        raise SystemExit('G2 failed')
    return dict(ok=True, alvo={c: v[1] for c, v in alvo.items()})
