#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
physics factorial: attenuation x surface treatment, over the dataset

Four arms at 1 m per event, with the same grid, source and processing:

  elast_vm0  elastic, clamped air          = baseline_1m
  elast_vm1  elastic, traction-free        = dat_elast_vm1
  visco_vm0  SLS, clamped air              = dat_visco_vm0
  visco_vm1  SLS, traction-free            = dat_visco_vm1 (full model)

Per station-event pair and arm: vertical correlation with the per-record
alignment, envelope correlation with the same alignment (env_A) and
WITHOUT per-record adjustment (independent peaks, env_B and corr_B, as in
05.alignment_sensitivity.py), spectral-centroid misfit and raw synthetic
peak. Per event: Spearman ranking of PPV and decay exponent of the peak
with distance (log peak ~ log d), against that of the field.

Effects per event (median over stations, then difference between arms),
with E/V for elastic/viscoelastic and 0/1 for the surface:
  attenuation   = 1/2 [(V1 - E1) + (V0 - E0)]
  surface       = 1/2 [(E1 - E0) + (V1 - V0)]
  interaction   = (V1 - V0) - (E1 - E0)
Inference with the EVENT as the unit: sign test, Wilcoxon and 95 % CI by
bootstrap over events (10 000 resamples).

Held-out PPV per arm: LOAO by area with the site law on the waveform
scale (global calibration).

Events without the four arms are left out and listed; the output states
whether it is complete.

GATE (aborts): the recomputed arms elast_vm0 and visco_vm1 reproduce
dataset_metrics.csv pair by pair.
"""
import csv
import json
import os
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')

from loao_chain import (                           # noqa: E402
    AREA_OF_EV, AREA_SHORT, read_rsf, load_field_for, loao, flat_bd)
import dataset_metrics as E5                              # noqa: E402
import residual_learner as E6                                   # noqa: E402
import alignment as R7                                  # noqa: E402

D7 = RP.ANALYSIS_DATA
F7 = RP.ANALYSIS_FIGS
CSV_E5 = os.path.join(RP.ANALYSIS_DATA, 'dataset_metrics.csv')
BRACOS = ('elast_vm0', 'elast_vm1', 'visco_vm0', 'visco_vm1')
METRICAS = ('corr', 'env_A', 'env_B', 'corr_B', 'fc_err', 'fc_bias')
NBOOT = 10000


def arquivo(ev, braco):
    if braco == 'elast_vm0':
        return E5.fontes_do_evento(ev)[0]
    base = ev
    return os.path.join(RP.VISCO_RUNS, base, 'dat_%s.rsf' % braco)


def le(hdr):
    if not os.path.exists(hdr):
        return None
    try:
        rec, dt = read_rsf(hdr)
    except (OSError, ValueError):
        return None
    return (rec, dt) if np.isfinite(rec).all() else None


def coleta(carga):
    ev_cfg = json.load(open(E5.EVJSON))
    linhas, cobertura = [], {}
    for ev in E5.EVENTOS:
        field = load_field_for(ev, ev_cfg)
        if not field:
            continue
        _, _, geo = E5.fontes_do_evento(ev)
        dados = {b: le(arquivo(ev, b)) for b in BRACOS}
        cobertura[ev] = [b for b in BRACOS if dados[b] is not None]
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            fd = field[serial]
            for b in BRACOS:
                if dados[b] is None:
                    continue
                rec, dt = dados[b]
                m = E5.metricas_par(rec, dt, geo, fd, r)
                if m is None:
                    continue
                v = R7.variantes_par(rec, dt, geo, fd, r)
                linhas.append(dict(
                    ev=ev, area=AREA_OF_EV[ev], st='R%02d' % r['idx'],
                    braco=b, d=round(r['dist3d_m'], 1), m=carga[ev],
                    ppv=m['ppv_field'], syn_raw=m['syn_raw'],
                    scale=m['scale'], corr=m['corr'], env_A=v['env_A'],
                    env_B=v['env_B'], corr_B=v['corr_B'],
                    fc_syn=m['fc_syn'], fc_field=m['fc_field'],
                    fc_err=abs(np.log(m['fc_syn'] / m['fc_field'])),
                    fc_bias=m['fc_syn'] - m['fc_field']))
        print('%-9s %s' % (ev, ' '.join(cobertura[ev])))
    return linhas, cobertura


def portao(linhas):
    ref = {}
    for r in csv.DictReader(open(CSV_E5)):
        ref[(r['evkey'], r['station'], r['tier'])] = r
    pior, n = 0.0, 0
    for L in linhas:
        tier = {'elast_vm0': 'elast', 'visco_vm1': 'visco'}.get(L['braco'])
        if tier is None:
            continue
        q = ref.get((L['ev'], L['st'], tier))
        if q is None:
            continue
        n += 1
        pior = max(pior, abs(L['corr'] - float(q['corr'])),
                   abs(L['syn_raw'] / float(q['syn_raw']) - 1),
                   abs(L['scale'] / float(q['scale']) - 1))
    ok = n == 154 and pior <= 5e-4
    print('GATE elast_vm0/visco_vm1 vs dataset_metrics: n=%d/154, worst %.1e %s'
          % (n, pior, 'OK' if ok else '!! DIVERGE'))
    if not ok:
        raise SystemExit('gate failed')
    return dict(n=n, pior=pior, ok=True)


def spearman(a, b):
    return E5.spearman(a, b)


def decaimento(d, y):
    X = np.column_stack([np.ones(len(d)), np.log10(d)])
    return float(np.linalg.lstsq(X, np.log10(y), rcond=None)[0][1])


def por_evento(linhas, completos):
    """cells per event: medians over stations and event quantities."""
    cel = {}
    for ev in completos:
        L = [x for x in linhas if x['ev'] == ev]
        cel[ev] = {}
        for b in BRACOS:
            Lb = sorted([x for x in L if x['braco'] == b],
                        key=lambda x: x['st'])
            c = {k: float(np.nanmedian([x[k] for x in Lb]))
                 for k in METRICAS}
            if len(Lb) >= 3:
                f = [x['ppv'] for x in Lb]
                c['rank'] = spearman(f, [x['syn_raw'] for x in Lb])
                c['decai'] = decaimento([x['d'] for x in Lb],
                                        [x['syn_raw'] for x in Lb])
                c['decai_campo'] = decaimento([x['d'] for x in Lb], f)
                c['decai_err'] = abs(c['decai'] - c['decai_campo'])
            c['n'] = len(Lb)
            cel[ev][b] = c
    return cel


def efeitos(cel, chave):
    evs = [e for e in cel if all(chave in cel[e][b] for b in BRACOS)]
    E0 = np.array([cel[e]['elast_vm0'][chave] for e in evs])
    E1 = np.array([cel[e]['elast_vm1'][chave] for e in evs])
    V0 = np.array([cel[e]['visco_vm0'][chave] for e in evs])
    V1 = np.array([cel[e]['visco_vm1'][chave] for e in evs])
    ef = dict(atenuacao=0.5 * ((V1 - E1) + (V0 - E0)),
              superficie=0.5 * ((E1 - E0) + (V1 - V0)),
              interacao=(V1 - V0) - (E1 - E0),
              atenuacao_com_sup=V1 - E1, atenuacao_sem_sup=V0 - E0,
              superficie_elast=E1 - E0, superficie_visco=V1 - V0)
    rng = np.random.default_rng(0)
    out = dict(n_eventos=len(evs),
               celulas={b: round(float(np.median(x)), 3) for b, x in
                        (('elast_vm0', E0), ('elast_vm1', E1),
                         ('visco_vm0', V0), ('visco_vm1', V1))})
    for k, v in ef.items():
        boot = np.median(v[rng.integers(0, len(v), (NBOOT, len(v)))],
                         axis=1)
        s = E5.teste_sinal(v, np.zeros_like(v))
        r = dict(mediana=round(float(np.median(v)), 3),
                 ic95=[round(float(np.percentile(boot, 2.5)), 3),
                       round(float(np.percentile(boot, 97.5)), 3)],
                 positivos=int((v > 0).sum()), n=len(v), sinal_p=s['p'],
                 por_evento={e: round(float(x), 3) for e, x in zip(evs, v)})
        try:
            from scipy.stats import wilcoxon
            if np.any(v != 0):
                r['wilcoxon_p'] = float('%.2g' % wilcoxon(v).pvalue)
        except ImportError:
            pass
        out[k] = r
    return out


def ppv_loao(linhas, completos):
    """held-out PPV per arm, complete events only."""
    out = {}
    for b in BRACOS:
        p = [x for x in linhas if x['braco'] == b and x['ev'] in completos]
        errs = loao(p, E6.fisica('escala'))
        r = E6.resume(errs)
        out[b] = dict(factor_bd=r['factor_bd'], por_area=r['por_area'],
                      near=r['near']['factor'], far=r['far']['factor'],
                      vies_far_dex=r['far']['med_signed'],
                      vies_near_dex=r['near']['med_signed'])
        out[b]['_flat'] = flat_bd(errs)
    fl = {b: out[b].pop('_flat') for b in BRACOS}
    ks = sorted(set.intersection(*[set(fl[b]) for b in BRACOS]))
    ev = {}
    for k in ks:
        e = {b: fl[b][k][0] for b in BRACOS}
        ev.setdefault(k[0], []).append(e)
    cel = {e: {b: {'ppv_err': float(np.median([x[b] for x in v]))}
               for b in BRACOS} for e, v in ev.items()}
    out['efeitos_erro_dex'] = efeitos(cel, 'ppv_err')
    return out


def figura(cel, ef, png, parcial):
    os.makedirs(os.path.dirname(png), exist_ok=True)
    pain = (('corr', 'waveform correlation\n(published alignment)'),
            ('env_B', 'envelope correlation\n(no per-record alignment)'),
            ('fc_bias', 'centroid error $f_c^{syn}-f_c^{field}$ (Hz)'),
            ('decai', 'PPV decay exponent\n(field: dotted)'))
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.3))
    for ax, (k, lab) in zip(axs, pain):
        evs = [e for e in cel if all(k in cel[e][b] for b in BRACOS)]
        for sup, ls, mk in (('vm0', '--', 's'), ('vm1', '-', 'o')):
            for e in evs:
                ax.plot([0, 1], [cel[e]['elast_' + sup][k],
                                 cel[e]['visco_' + sup][k]],
                        color='0.82', lw=0.5, ls=ls, zorder=1)
            ax.plot([0, 1], [np.median([cel[e]['elast_' + sup][k]
                                        for e in evs]),
                             np.median([cel[e]['visco_' + sup][k]
                                        for e in evs])],
                    color='k', ls=ls, marker=mk, ms=5, lw=1.4, zorder=3,
                    label='clamped air' if sup == 'vm0'
                    else 'traction-free surface')
        if k == 'decai':
            ax.axhline(np.median([cel[e]['visco_vm1']['decai_campo']
                                  for e in evs]), color='k', ls=':', lw=1)
        if k == 'fc_bias':
            ax.axhline(0, color='0.5', lw=0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['elastic', 'viscoelastic'], fontsize=9)
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylabel(lab, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_title('n = %d events' % len(evs), fontsize=9)
    axs[0].legend(fontsize=7, frameon=False)
    if parcial:
        fig.text(0.5, -0.02, 'PARTIAL PREVIEW: %d of 14 events with the '
                 'four arms' % len(cel), ha='center', fontsize=8,
                 color='0.35')
    fig.tight_layout()
    fig.savefig(png, dpi=200, bbox_inches='tight')
    print('✓', png)


def main():
    ev_cfg = json.load(open(E5.EVJSON))
    carga = {k: v.get('charge_kg') for k, v in ev_cfg['events'].items()}
    carga['2'] = E5.CHARGE_E2
    linhas, cob = coleta(carga)
    out = dict(_comment='Factorial 2x2 attenuation x surface at 1 m. '
                        'See docstring.',
               cobertura=cob, portao=portao(linhas))
    completos = [e for e, b in cob.items() if len(b) == 4]
    out['eventos_completos'] = completos
    out['faltam'] = {e: sorted(set(BRACOS) - set(b))
                     for e, b in cob.items() if len(b) < 4}
    out['completo'] = not out['faltam']
    print('complete: %d; missing %s' % (len(completos), out['faltam']))

    cel = por_evento(linhas, completos)
    out['efeitos'] = {}
    for k in METRICAS + ('rank', 'decai', 'decai_err'):
        out['efeitos'][k] = efeitos(cel, k)
        e = out['efeitos'][k]
        print('%-9s cells %s' % (k, e['celulas']))
        for t in ('atenuacao', 'superficie', 'interacao'):
            print('%9s %-10s %+.3f IC [%+.3f, %+.3f] %d/%d>0 p=%s'
                  % ('', t, e[t]['mediana'], e[t]['ic95'][0],
                     e[t]['ic95'][1], e[t]['positivos'], e[t]['n'],
                     e[t].get('wilcoxon_p', e[t]['sinal_p'])))
    out['decaimento_campo_mediano'] = round(float(np.median(
        [cel[e]['visco_vm1']['decai_campo'] for e in cel
         if 'decai_campo' in cel[e]['visco_vm1']])), 3)
    out['ppv_loao'] = ppv_loao(linhas, completos)
    print('LOAO PPV (pooled B-D, complete events):',
          {b: out['ppv_loao'][b]['factor_bd'] for b in BRACOS})
    pe = out['ppv_loao']['efeitos_erro_dex']
    for t in ('atenuacao', 'superficie', 'interacao'):
        print('  PPV error %-10s %+.3f dex CI [%+.3f, %+.3f]'
              % (t, pe[t]['mediana'], pe[t]['ic95'][0], pe[t]['ic95'][1]))

    os.makedirs(D7, exist_ok=True)
    with open(os.path.join(D7, 'physics_factorial.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    campos = ['ev', 'area', 'st', 'braco', 'd', 'm', 'ppv', 'syn_raw',
              'scale', 'corr', 'env_A', 'env_B', 'corr_B', 'fc_syn',
              'fc_field']
    with open(os.path.join(D7, 'physics_factorial_pairs.csv'), 'w',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction='ignore')
        w.writeheader()
        for L in linhas:
            w.writerow({k: ('%.6e' % v if isinstance(v, float) else v)
                        for k, v in L.items() if k in campos})
    figura(cel, out['efeitos'], os.path.join(F7, 'physics_factorial.png'),
           not out['completo'])
    print('✓ %s (%s)' % (os.path.join(D7, 'physics_factorial.json'),
                         'COMPLETO' if out['completo'] else 'PARCIAL'))


if __name__ == '__main__':
    main()
