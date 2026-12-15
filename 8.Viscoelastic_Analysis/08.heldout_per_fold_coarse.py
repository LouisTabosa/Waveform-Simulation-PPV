#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
held-out evaluation per fold on the coarse grids (D10, L25dx25)

The same as 07.heldout_per_fold.py (1 m) for the coarse models: each area
K is evaluated with the coarse run computed with the alpha and F0 of the
fold that excludes it:

  run    RESULTS/runs/<event>__<config>__fold_<K>/dat_visco_vm1.rsf
  base   RESULTS/runs/<event>__<config>/dat_visco_vm1.rsf   ('pub')

The station x field pairing and the metrics per pair are those of
03.resolution_factorial.py; the training/test logic and the summaries are
those of 07.heldout_per_fold.py.

GATES (abort on failure), per configuration:
  G1  the metrics of the base run match resolution_factorial_metrics.csv;
  G2  the variant "publicado" reproduces resolution_factorial.json (pooled
      factors and median ranking).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('multires', 'visco')

import heldout_per_fold as L                               # noqa: E402
import resolution_factorial as FC                           # noqa: E402
from loao_chain import (                            # noqa: E402
    AREA_OF_EV, AREA_SHORT, read_rsf, load_field_for, flat_bd, usbm)
import dataset_metrics as E5                              # noqa: E402
import residual_learner as E6                                   # noqa: E402

D7 = L.D7
CONFIGS = ('D10', 'L25dx25')
FOLDS = L.FOLDS
CADEIAS = {
    'usbm': lambda: usbm,
    'visco_escala': lambda: E6.fisica('escala'),
    'visco_pico': lambda: E6.fisica('pico'),
}
VARIANTES = ('publicado', 'publicado_sem_A', 'estrito', 'estrito_com_A')
CSV_FC = os.path.join(RP.ANALYSIS_DATA, 'resolution_factorial_metrics.csv')
JS_FC = os.path.join(RP.ANALYSIS_DATA, 'resolution_factorial.json')


def dat_de(ev, cfg, fold):
    base = '%s__%s' % (ev, cfg)
    run = base if fold == 'pub' else '%s__fold_%s' % (base, fold)
    return os.path.join(RP.VISCO_RUNS, run, 'dat_visco_vm1.rsf')


def coleta(cfg, carga):
    """pf[fold] = viscoelastic pairs, with the pairing of the factorial."""
    ev_cfg = json.load(open(FC.EVJSON))
    pf = {f: [] for f in FOLDS}
    cob = {f: [] for f in FOLDS}
    for ev in E5.EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field or carga.get(ev) is None:
            continue
        loc_fino = os.path.join(RP.VISCO_RUNS, ev)
        par3_fino = json.load(open(os.path.join(loc_fino, 'par3d.json')))
        art = os.path.join(FC.LOTE, par3_fino.get('run_artigo', ev))
        geo_fino = json.load(open(os.path.join(
            art, 'geometry_effective.json')))['receivers']
        serial_de = {}
        for rb in geo_fino:
            for s, fd in field.items():
                if (abs(rb['x_m'] - fd['xm']) < 1.0
                        and abs(rb['y_m'] - fd['ym']) < 1.0):
                    serial_de[rb['idx']] = s
        name = '%s__%s' % (ev, cfg)
        ref_g = os.path.join(FC.MRES, name)
        geo_g = json.load(open(os.path.join(ref_g,
                                            'geometry_effective.json')))
        par3_g = json.load(open(os.path.join(RP.VISCO_RUNS, name, 'par3d.json')))
        for fold in FOLDS:
            lido = L.le_dat(dat_de(ev, cfg, fold))
            if lido is None:
                continue
            rec, dt = lido
            cob[fold].append(ev)
            for rb, rc in FC.par_estacoes(geo_fino, geo_g['receivers']):
                serial = serial_de.get(rb['idx'])
                jg = next((j for j, r in enumerate(par3_g['receptores'])
                           if abs(r['x_m'] - rc['x_m']) < 0.011
                           and abs(r['y_m'] - rc['y_m']) < 0.011), None)
                if serial is None or jg is None:
                    continue
                m = E5.metricas_par(rec, dt, geo_g, field[serial],
                                    dict(rc, idx=jg))
                if m is None:
                    continue
                pf[fold].append(dict(
                    ev=ev, area=AREA_OF_EV[ev], st='R%02d' % rc['idx'],
                    serial=serial, fold=fold, d=round(rc['dist3d_m'], 1),
                    m=float(carga[ev]), ppv=m['ppv_field'],
                    syn_raw=m['syn_raw'], scale=m['scale'],
                    corr=m['corr'], lag_s=m['lag_s'], fc_syn=m['fc_syn'],
                    fc_field=m['fc_field'], pvs_syn=m['pvs_syn_raw'],
                    pvs_field=m['pvs_field']))
        print('  %-9s %-8s folds: %s' % (ev, cfg, ' '.join(
            f for f in FOLDS if ev in cob[f])))
    return pf, cob


def portao_g1(cfg, pub):
    ref = {}
    for r in csv.DictReader(open(CSV_FC)):
        if (r['config'] == cfg and r['tier'] == 'visco'
                and r['corr'] not in ('', None)):
            ref[(r['evkey'], r['station'])] = r
    pior = dict(corr=0.0, scale=0.0, syn_raw=0.0, fc_syn=0.0)
    n = 0
    for p in pub:
        q = ref.get((p['ev'], p['st']))
        if q is None:
            continue
        n += 1
        pior['corr'] = max(pior['corr'], abs(p['corr'] - float(q['corr'])))
        pior['fc_syn'] = max(pior['fc_syn'],
                             abs(p['fc_syn'] - float(q['fc_syn'])))
        for c in ('scale', 'syn_raw'):
            pior[c] = max(pior[c], abs(p[c] / float(q[c]) - 1.0))
    ok = (n == len(ref) == len(pub) and pior['corr'] <= 5e-4
          and pior['fc_syn'] <= 5e-3
          and max(pior['scale'], pior['syn_raw']) <= 1e-5)
    print('G1 %s: base pairs %d, factorial CSV %d, matched %d %s %s'
          % (cfg, len(pub), len(ref), n,
             {k: float('%.1e' % v) for k, v in pior.items()},
             'OK' if ok else '!! DIVERGE'))
    if not ok:
        raise SystemExit('G1 %s failed' % cfg)
    return dict(n=n, pior=pior, ok=True)


def ranking_med(pares):
    rk = []
    for ev in E5.EVENTOS:
        ks = [p for p in pares if p['ev'] == ev]
        if len(ks) < 3:
            continue
        rk.append(E5.spearman([k['ppv'] for k in ks],
                              [k['syn_raw'] for k in ks]))
    return round(float(np.median(rk)), 3), len(rk)


def portao_g2(cfg, res_pub, pub):
    alvo = json.load(open(JS_FC))['por_config'][cfg]['visco']
    rk, nrk = ranking_med(pub)
    ruim = []
    if res_pub['visco_escala']['factor_bd'] != alvo['loao_pooled_bd']:
        ruim.append('visco %.2f != %.2f' % (
            res_pub['visco_escala']['factor_bd'], alvo['loao_pooled_bd']))
    if res_pub['usbm']['factor_bd'] != alvo['loao_usbm_bd']:
        ruim.append('usbm %.2f != %.2f' % (res_pub['usbm']['factor_bd'],
                                           alvo['loao_usbm_bd']))
    if (rk, nrk) != (alvo['ranking_med'], alvo['ranking_n_ev']):
        ruim.append('ranking %.3f/%d != %.3f/%d' % (
            rk, nrk, alvo['ranking_med'], alvo['ranking_n_ev']))
    print('G2 %s: "publicado" vs resolution_factorial.json: %s' % (
        cfg, 'OK (visco x%.2f, usbm x%.2f, ranking %+.3f in %d events)'
        % (res_pub['visco_escala']['factor_bd'], res_pub['usbm']['factor_bd'],
           rk, nrk) if not ruim else '!! ' + '; '.join(ruim)))
    if ruim:
        raise SystemExit('G2 %s failed' % cfg)
    return dict(ok=True, visco=alvo['loao_pooled_bd'],
                usbm=alvo['loao_usbm_bd'], ranking=alvo['ranking_med'])


def analisa_cfg(cfg, carga, mascara):
    pf, cob = coleta(cfg, carga)
    out = dict(cobertura={f: sorted(v) for f, v in cob.items()})
    bd_evs = set(cob['pub']) - {'2'}
    faltam = {f: sorted(({'2'} if f == 'BD' else bd_evs) - set(cob[f]))
              for f in FOLDS if f != 'pub'}
    out['faltam'] = faltam
    out['completo'] = not any(faltam.values())
    print('  missing:', faltam)
    out['G1'] = portao_g1(cfg, pf['pub'])

    def roda(var, masc):
        res, fl = {}, {}
        for c, fab in CADEIAS.items():
            errs, tr = L.loao_var(pf, var, fab(), masc, cob)
            res[c], fl[c] = L.resume(errs), flat_bd(errs)
        return res, fl, tr

    res_pub, _, _ = roda('publicado', False)
    out['G2'] = portao_g2(cfg, res_pub, pf['pub'])
    tem_fold = any(cob[f] for f in FOLDS if f != 'pub')
    out['variantes'], flats = {}, {}
    if not tem_fold:
        print('  (no fold run available: gates only)')
        return out, pf
    for var in VARIANTES:
        res, fl, tr = roda(var, mascara)
        out['variantes'][var] = dict(cadeias=res, treino_teste=tr)
        flats[var] = fl
        print('  %-16s %s' % (var, ' | '.join(
            '%s x%.2f' % (c, res[c]['factor_bd']) for c in CADEIAS)))
    est = flats['estrito']
    out['comparacoes'] = dict(
        estrito_vs_publicado_sem_A=L.sinal_eventos(
            est['visco_escala'], flats['publicado_sem_A']['visco_escala']),
        usbm_vs_visco_estrito=L.sinal_eventos(est['usbm'],
                                              est['visco_escala']))
    out['heldout'], _ = L.heldout(pf, cob, pf['pub'])
    h = out['heldout']
    print('  held-out: corr V %.3f (pub %.3f; n=%d) | ranking %.3f '
          '(global %.3f; %d events)'
          % (h['corr_mediana_heldout'], h['corr_mediana_publicado'],
             h['n_pares'], h['ranking']['mediana_heldout'] or np.nan,
             h['ranking']['mediana_publicado'] or np.nan,
             h['ranking']['n_eventos']))
    return out, pf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=','.join(CONFIGS))
    ap.add_argument('--sem-mascara', action='store_true')
    a = ap.parse_args()
    ev_cfg = json.load(open(E5.EVJSON))
    carga = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    carga['2'] = E5.CHARGE_E2
    out = dict(_comment='Held-out evaluation per fold on the coarse grids '
                        '(D10 and L25dx25). See docstring.',
               mascara=not a.sem_mascara, por_config={})
    todos = {}
    for cfg in a.config.split(','):
        assert cfg in CONFIGS, cfg
        print('== %s' % cfg)
        out['por_config'][cfg], todos[cfg] = analisa_cfg(
            cfg, carga, not a.sem_mascara)
    os.makedirs(D7, exist_ok=True)
    js = os.path.join(D7, 'heldout_per_fold_coarse.json')
    with open(js, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    campos = ['config', 'ev', 'area', 'st', 'serial', 'fold', 'd', 'm',
              'ppv', 'syn_raw', 'scale', 'corr', 'lag_s', 'fc_syn',
              'fc_field', 'pvs_syn', 'pvs_field']
    with open(os.path.join(D7, 'heldout_per_fold_coarse_pairs.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for cfg, pf in todos.items():
            for fold in FOLDS:
                for p in pf[fold]:
                    w.writerow(dict({k: ('%.6e' % v if isinstance(v, float)
                                         else v) for k, v in p.items()
                                     if k in campos}, config=cfg))
    print('\n✓ %s' % js)


if __name__ == '__main__':
    main()
