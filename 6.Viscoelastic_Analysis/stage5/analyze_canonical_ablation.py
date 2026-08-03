#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_canonical_ablation.py — Stage 5: the surface x attenuation
ablation, recomputed under the canonical chain
============================================================================

Four analyses, all reading the corpus metrics and the run directories,
no new simulation.

A) The ablation branches at the area-A and area-D anchors, recomputed
   with the SAME frozen chain the corpus analysis uses, so that every
   number in the paper comes from one chain instead of from separate
   per-stage replicas. Includes the most distant station of the D
   anchor and the site-law distance slope of each branch, which lets
   the corpus relaxation of that slope be split into a surface share
   and an attenuation share.

B) The corpus-wide signature of attenuation: the per-pair gain from
   modelling it (delta corr = viscoelastic minus elastic) against
   distance and against the pair's own measured t*, over all pairs.
   If the gain is mechanistic it should grow with path length.

C) The D-5 / D-6 experimental twins: two events of the same charge and
   near-identical geometry that respond differently, which is the
   clearest fingerprint of structural model error.

D) The coarsest configuration restricted to the pairs whose receivers
   were pushed down by less than a quarter of the dominant wavelength,
   to check that its degradation is the grid's and not the placement's.

Output: RESULTS/stage5/data/canonical_ablation.json
Usage: 0.Environment/run_madagascar.sh \
       "python3 6.Viscoelastic_Analysis/stage5/analyze_canonical_ablation.py"
============================================================================
"""
import csv
import glob
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, VE)
sys.path.insert(0, SCRIPT_DIR)
from stage0_futterman_loao import read_rsf, load_field_for  # noqa: E402
from analyze_corpus_visco import (                          # noqa: E402
    metricas_par, spearman, fontes_do_evento, EVENTOS)

VF = os.path.join(PROJ, '5.Elastic_Analysis')
E3 = os.path.join(VE, 'RESULTS', 'stage3')
E5 = os.path.join(VE, 'RESULTS', 'stage5')
MRES = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'multires')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
QEF = os.path.join(VF, 'RESULTS', 'data', 'qef_filter.json')
CSV5 = os.path.join(E5, 'data', 'corpus_visco_metrics.csv')
CSVF = os.path.join(E5, 'data', 'corpus_factorial_metrics.csv')
DT = 1e-4
LAMBDA4 = 44.0            # dominant lambda_S (~175 m) / 4


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    return float(b), float(y.mean() - b * x.mean())


def b1_ablacao():
    """ablation branches at anchors A and D under the canonical chain,
    plus the site-law slope of each branch."""
    ev_cfg = json.load(open(EVJSON))
    out = {}
    pares_slope = {}
    for ev, tag_loc in (('2', '2'), ('2023_F5', '2023_F5')):
        field = load_field_for(ev, ev_cfg)
        p_el, p_vi, geo = fontes_do_evento(ev)
        loc = os.path.join(E3, 'runs', tag_loc)
        branches = {'elast_vm0': p_el,
                    'elast_vm1': os.path.join(loc,
                                              'dat_elast_vm1.rsf'),
                    'visco_vm1': p_vi}
        out[ev] = {}
        for br, p in branches.items():
            rec, dt = read_rsf(p)
            rows = []
            for r in geo['receivers']:
                serial = next((s for s, fd in field.items()
                               if abs(fd['xm'] - r['x_m']) < 1.0
                               and abs(fd['ym'] - r['y_m']) < 1.0),
                              None)
                if serial is None:
                    continue
                m = metricas_par(rec, dt, geo, field[serial], r)
                if m:
                    rows.append(dict(d=r['dist3d_m'], corr=m['corr'],
                                     scale=m['scale']))
            far = max(rows, key=lambda x: x['d'])
            out[ev][br] = dict(
                n=len(rows),
                corr_med=round(float(np.median([x['corr']
                                                for x in rows])), 3),
                corr_far=round(far['corr'], 3),
                d_far=round(far['d'], 0))
            pares_slope.setdefault(br, []).extend(rows)
        print('A) %s: ' % ev + ' | '.join(
            '%s med %.2f far %.2f' % (b, out[ev][b]['corr_med'],
                                      out[ev][b]['corr_far'])
            for b in branches))
    slopes = {}
    for br, rows in pares_slope.items():
        b, _ = ols(np.log([x['d'] for x in rows]),
                   np.log([x['scale'] for x in rows]))
        slopes[br] = round(b, 2)
    print('A) site-law slopes (13 pairs, A+D): %s' % slopes)
    print('   decomposition: surface %+0.2f | attenuation %+0.2f '
          '(corpus observou +0.52)'
          % (slopes['elast_vm1'] - slopes['elast_vm0'],
             slopes['visco_vm1'] - slopes['elast_vm1']))
    return dict(ramos=out, slopes_sitio=slopes,
                delta_superficie=round(slopes['elast_vm1']
                                       - slopes['elast_vm0'], 2),
                delta_atenuacao=round(slopes['visco_vm1']
                                      - slopes['elast_vm1'], 2))


def b2_assinatura():
    """per-pair delta corr against distance and against measured t*."""
    rows = list(csv.DictReader(open(CSV5)))
    by = {}
    for r in rows:
        by.setdefault((r['evkey'], r['station']), {})[r['tier']] = r
    q = json.load(open(QEF))['pares']
    ts = {(p['ev'], p['rec']): p['tstar'] for p in q}
    d_, dc_, t_ = [], [], []
    for k, v in by.items():
        if 'elast' not in v or 'visco' not in v:
            continue
        dc = float(v['visco']['corr']) - float(v['elast']['corr'])
        d_.append(float(v['elast']['dist_m']))
        dc_.append(dc)
        t_.append(ts.get((k[0], v['elast']['serial']), np.nan))
    d_, dc_, t_ = map(np.array, (d_, dc_, t_))
    out = dict(n=len(d_),
               pearson_d=round(float(np.corrcoef(np.log10(d_),
                                                 dc_)[0, 1]), 3),
               spearman_d=round(spearman(d_, dc_), 3),
               slope_por_100m=round(100 * ols(d_, dc_)[0], 4))
    m = np.isfinite(t_)
    out.update(pearson_tstar=round(float(
        np.corrcoef(t_[m], dc_[m])[0, 1]), 3),
        spearman_tstar=round(spearman(t_[m], dc_[m]), 3),
        n_tstar=int(m.sum()))
    print('B) per-pair gain: vs log d pearson %+0.3f spearman %+0.3f '
          '(%+.4f/100 m) | vs t* pearson %+0.3f spearman %+0.3f '
          '(n=%d)' % (out['pearson_d'], out['spearman_d'],
                      out['slope_por_100m'], out['pearson_tstar'],
                      out['spearman_tstar'], out['n_tstar']))
    return out


def b5_l50_lambda4():
    """coarsest-configuration robustness restricted to pairs with
    push-down below a quarter wavelength."""
    push = {}
    for g in glob.glob(os.path.join(MRES, '*__L50dx50',
                                    'geometry_effective.json')):
        ev = os.path.basename(os.path.dirname(g)).split('__')[0]
        for r in json.load(open(g))['receivers']:
            p = r.get('pushed_m')
            if p is None and 'z_nominal_m' in r:
                p = r['z_m'] - r['z_nominal_m']
            if p is not None:
                push[(ev, 'R%02d' % r['idx'])] = float(p)
    rows = [r for r in csv.DictReader(open(CSVF))
            if r['config'] == 'L50dx50' and r.get('corr_vs1m')]
    out = {}
    for tier in ('elast', 'visco'):
        rr = [r for r in rows if r['tier'] == tier]
        todos = [float(r['corr_vs1m']) for r in rr]
        filt = [float(r['corr_vs1m']) for r in rr
                if push.get((r['evkey'], r['station']), 99) < LAMBDA4]
        out[tier] = dict(n_todos=len(todos), n_filt=len(filt),
                         med_todos=round(float(np.median(todos)), 3),
                         med_filt=round(float(np.median(filt)), 3))
        print('D) L50/dx50 %s: all %.3f (n=%d) | push<%g m %.3f '
              '(n=%d)' % (tier, out[tier]['med_todos'],
                          out[tier]['n_todos'], LAMBDA4,
                          out[tier]['med_filt'], out[tier]['n_filt']))
    return out


def main():
    q1 = json.load(open(os.path.join(
        E5, 'data', 'corpus_visco.json')))['q1_waveform']['por_evento']
    out = dict(_comment='Ablation branches under the canonical chain, '
                        'corpus-wide attenuation signature, twin '
                        'events and push-down control.',
               b1_ablacao=b1_ablacao(),
               b2_assinatura=b2_assinatura(),
               b3_d5_d6={ev: q1[ev] for ev in ('2023_F5', '2023_F6')},
               b5_l50_lambda4=b5_l50_lambda4())
    print('C) D-5 %s | D-6 %s' % (out['b3_d5_d6']['2023_F5'],
                                  out['b3_d5_d6']['2023_F6']))
    pj = os.path.join(E5, 'data', 'canonical_ablation.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
