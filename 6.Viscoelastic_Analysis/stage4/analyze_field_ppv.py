#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_field_ppv.py — Stage 4 (P5): measured × modeled PPV_V and 3C PVS
============================================================================

Correlation of the MEASURED PPV/PVS with the
estimate from viscoelastic modeling (visco_vm1, 1 m), elastic as contrast.
- n=26 station-event pairs: E2 (7) + 1911_F06 (7) + 2023_F5 (6) +
  2023_F8 (6);
- PPV_V = max|V| in the 2-40 Hz band (continuity with the frozen chain);
- PVS = max ||(vV,vL,vT)|| 3C in the same band — invariant to horizontal
  rotation ⇒ sidesteps the L≈R geophone-orientation assumption;
- synthetic amplitude is ARBITRARY (normalized, single STF) ⇒
  within-event Spearman per event + pooled with re-anchoring of 1
  scalar per event×tier×metric (field/model median — mirrors the
  paper's in-situ re-anchoring);
- elastic = local dat_elast_vm0 (E2, F8) or the paper's rec_model
  (F06, F5 — geometry identical to the local one, corr gates 1.00000);
- peaks = max of the entire segment (no alignment; as in feasibility_screening);
- SANITY: reproduces feasibility_screening V-only (ρ elast 0.086 / visco 0.829).

Output: RESULTS/stage4/data/field_ppv.json
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage4/analyze_field_ppv.py"
============================================================================
"""
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, os.path.join(VE, 'stage3'))
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from analyze_f8_3d import read_rsf                           # noqa: E402
from compare_batch import load_field_for, band_filter         # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
E4 = os.path.join(VE, 'RESULTS', 'stage4')
LOTE = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
DT = 1e-4
EVENTOS = ('2', '1911_F06', '2023_F5', '2023_F8')
RUN_ART = {'2': '2', '1911_F06': '1911_F06',
           '2023_F5': '2023_F5', '2023_F8': '2023_F8'}
RUN_LOCAL = {'2': '2', '1911_F06': '1911_F06',
             '2023_F5': '2023_F5', '2023_F8': '2023_F8'}


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    return float(np.corrcoef(ra, rb)[0, 1])


def picos_modelo(dat, i, fs):
    """(PPV_V, PVS) of receiver i: v = d/dt(u), 2-40 Hz band."""
    v = np.stack([band_filter(np.gradient(dat[:, c, i], DT), fs)
                  for c in range(3)])
    return (float(np.abs(v[0]).max()),
            float(np.sqrt((v ** 2).sum(axis=0)).max()))


def picos_campo(fd):
    """(PPV_V, PVS) of the field (traces already demeaned + 2-40 band)."""
    v3 = np.stack([fd['V'], fd['Lg'], fd['Tr']])
    return (float(np.abs(fd['V']).max()),
            float(np.sqrt((v3 ** 2).sum(axis=0)).max()))


def mapa_serial_idx(ev, campo, receptores):
    """serial -> receiver index in the local/paper run."""
    if ev == '2023_F8':                    # 132 rec: 6 stations ahead
        sel = json.load(open(os.path.join(
            VE, 'RESULTS', 'stage2', 'data',
            'section_selection.json')))['escolha']
        nomes = [e['nome'] for e in sel['estacoes']]
        assert set(campo) == set(nomes), 'F8 stations x section_selection'
        return {n: j for j, n in enumerate(nomes)}
    out = {}
    for serial, fd in campo.items():
        dd = [np.hypot(r['x_m'] - fd['xm'], r['y_m'] - fd['ym'])
              for r in receptores]
        j = int(np.argmin(dd))
        if dd[j] >= 1.0:
            print('  warning: %s has no receiver within <1 m (min %.2f m) '
                  '— excluded' % (serial, dd[j]))
            continue
        assert sorted(dd)[1] >= 1.0 if len(dd) > 1 else True, \
            'ambiguous match for %s' % serial
        out[serial] = j
    return out


def main():
    evj = json.load(open(EVJSON))
    fs = 1.0 / DT
    os.makedirs(os.path.join(E4, 'data'), exist_ok=True)
    out = dict(_comment='PPV_V e PVS 3C (banda 2-40 Hz) campo x modelo '
                        '1 m; picos = max do segmento; pooled com '
                        're-ancoragem 1 escalar/evento x tier x '
                        'metrica (mediana campo/modelo).',
               eventos={}, pooled={})
    pool = []
    for ev in EVENTOS:
        run = os.path.join(E3, 'runs', RUN_LOCAL[ev])
        par3 = json.load(open(os.path.join(run, 'par3d.json')))
        d_vi = read_rsf(os.path.join(run, 'dat_visco_vm1.rsf'))
        p_el = os.path.join(run, 'dat_elast_vm0.rsf')
        el_local = os.path.exists(p_el)
        d_el = (read_rsf(p_el) if el_local else
                read_rsf(os.path.join(LOTE, RUN_ART[ev],
                                      'rec_model.rsf')))
        campo = load_field_for(ev, evj)
        imap = mapa_serial_idx(ev, campo, par3['receptores'])
        rows = []
        for serial in sorted(imap):
            j = imap[serial]
            fV, fS = picos_campo(campo[serial])
            eV, eS = picos_modelo(d_el, j, fs)
            vV, vS = picos_modelo(d_vi, j, fs)
            rows.append(dict(
                estacao=serial, idx=j,
                dist3d_m=par3['receptores'][j].get('dist3d_m'),
                ppv_v_campo=round(fV, 4), pvs_campo=round(fS, 4),
                ppv_v_elast=eV, pvs_elast=eS,
                ppv_v_visco=vV, pvs_visco=vS))
        ev_out = dict(n=len(rows), elast_local=bool(el_local),
                      estacoes=rows)
        for met, fk, ek, vk in (('v', 'ppv_v_campo', 'ppv_v_elast',
                                 'ppv_v_visco'),
                                ('pvs', 'pvs_campo', 'pvs_elast',
                                 'pvs_visco')):
            f = np.array([r[fk] for r in rows])
            for tier, mk in (('elast', ek), ('visco', vk)):
                m = np.array([r[mk] for r in rows])
                A = float(np.median(f / m))
                ev_out['spearman_%s_%s' % (met, tier)] = round(
                    spearman(f, m), 3)
                ev_out['anchor_%s_%s' % (met, tier)] = A
                for fi, mi in zip(f, m):
                    pool.append(dict(ev=ev, met=met, tier=tier,
                                     campo=float(fi),
                                     modelo_anc=float(A * mi)))
        out['eventos'][ev] = ev_out
        print('%s (n=%d, elast %s): Spearman V %.3f->%.3f | PVS '
              '%.3f->%.3f'
              % (ev, len(rows),
                 'local' if el_local else 'rec_model',
                 ev_out['spearman_v_elast'], ev_out['spearman_v_visco'],
                 ev_out['spearman_pvs_elast'],
                 ev_out['spearman_pvs_visco']))

    out['pooled_bd'] = {}
    for met in ('v', 'pvs'):
        for tier in ('elast', 'visco'):
            for chave, sel in (('pooled', pool),
                               ('pooled_bd', [p for p in pool
                                              if p['ev'] != '2'])):
                pts = [p for p in sel if p['met'] == met
                       and p['tier'] == tier]
                lf = np.log10([p['campo'] for p in pts])
                lm = np.log10([p['modelo_anc'] for p in pts])
                out[chave]['%s_%s' % (met, tier)] = dict(
                    n=len(pts),
                    rms_dex=round(float(np.sqrt(
                        ((lf - lm) ** 2).mean())), 3),
                    pearson_log=round(float(np.corrcoef(lf, lm)[0, 1]),
                                      3),
                    spearman=round(spearman(lf, lm), 3))
    print('POOLED (n=%d, re-anchored by event):'
          % out['pooled']['v_elast']['n'])
    for k, v in out['pooled'].items():
        print('  %-10s rms %.3f dex | pearson_log %.3f | spearman %.3f'
              % (k, v['rms_dex'], v['pearson_log'], v['spearman']))

    pj = os.path.join(E4, 'data', 'field_ppv.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)


if __name__ == '__main__':
    main()
