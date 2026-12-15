#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
waveform similarity under three alignments

The seismographs have NO common clock: within one blast the files start
tens of seconds apart, and each field segment is cut in
[t_peak - 0.4 s; t_peak + 1.6 s] around the peak of the 3C envelope of its
own record. There is therefore no absolute origin time. The available
version "without adjustment" is an alignment by INDEPENDENT PEAKS: the
peak of the smoothed 3C envelope (0.10 s, the definition of the field
extractor) is picked on each trace separately, with no optimisation of one
against the other, and the polarity is the physical one (+1).

Variants (vertical component, same window = support of the synthetic):
  A   per-record alignment: lag by correlation of 3C envelopes in
      [0; 0.8 s], refinement of +-60 ms and empirical polarity (|corr|);
  A1  envelope lag only (no refinement, physical polarity);
  B   independent peaks (no optimised lag, physical polarity);
  C   B + ONE common shift per event (within +-0.25 s, step 1 ms,
      maximising the mean correlation of the event), physical polarity.

Gate: A reproduces dataset_metrics.csv and the published medians (0.24
elastic, 0.36 viscoelastic).
"""
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('visco')
from loao_chain import read_rsf, load_field_for  # noqa: E402
import dataset_metrics as ACV  # noqa: E402
from alignment import (  # noqa: E402
    DELTA_MAX_S, E5, OUT, SUF, TIERS, controle_troca, delta_comum,
    env_jan, resumo, variantes_par)


def main():
    os.makedirs(OUT, exist_ok=True)
    ev_cfg = json.load(open(ACV.EVJSON))
    pub = {(r['evkey'], r['station'], r['tier']): float(r['corr'])
           for r in csv.DictReader(open(os.path.join(E5, 'dataset_metrics.csv')))}
    linhas, deltas = [], {}
    for ev in ACV.EVENTOS:
        field = load_field_for(ev, ev_cfg)
        p_el, p_vi, geo = ACV.fontes_do_evento(ev)
        dados = {t: read_rsf(p) for t, p in (('elast', p_el),
                                             ('visco', p_vi))}
        por_tier = {t: [] for t in TIERS}
        for r in geo['receivers']:
            serial = next((s for s, fd in field.items()
                           if abs(fd['xm'] - r['x_m']) < 1.0
                           and abs(fd['ym'] - r['y_m']) < 1.0), None)
            if serial is None:
                continue
            fd = field[serial]
            for t in TIERS:
                rec, dt = dados[t]
                mA = ACV.metricas_par(rec, dt, geo, fd, r)
                if mA is None:
                    continue
                v = variantes_par(rec, dt, geo, fd, r)
                v.update(evkey=ev, area=ACV.AREA_SHORT[ACV.AREA_OF_EV[ev]],
                         station='R%02d' % r['idx'], serial=serial,
                         dist_m=round(r['dist3d_m'], 1), tier=t,
                         corr_A=mA['corr'])
                por_tier[t].append(v)
        for t in TIERS:
            d, cs = delta_comum(por_tier[t], field)
            de, es = delta_comum(por_tier[t], field, env_jan)
            deltas[(ev, t)] = round(d, 3)
            deltas[(ev, t + '_env')] = round(de, 3)
            for it, (et, ct) in zip(por_tier[t],
                                    controle_troca(por_tier[t], field)):
                it['env_B_troca'] = et
                it['corr_B_troca'] = ct
            for it, c, e in zip(por_tier[t], cs, es):
                it['corr_C'] = c
                it['env_C'] = e
                it['delta_ev_s'] = round(d, 3)
                it['delta_ev_env_s'] = round(de, 3)
                linhas.append(it)
        print('%s: %d stations; common shift elast=%+.3f visco=%+.3f s'
              % (ev, len(por_tier['elast']), deltas[(ev, 'elast')],
                 deltas[(ev, 'visco')]))

    # gate: A == published, pair by pair and in the medians
    dif = [abs(x['corr_A'] - pub[(x['evkey'], x['station'], x['tier'])])
           for x in linhas]
    med = {t: float(np.median([x['corr_A'] for x in linhas
                               if x['tier'] == t])) for t in TIERS}
    gate = dict(n=len(dif), max_dcorr=float(max(dif)),
                mediana_elast=round(med['elast'], 2),
                mediana_visco=round(med['visco'], 2))
    gate['ok'] = bool(gate['max_dcorr'] < 1e-9 and gate['mediana_elast'] == 0.24
                      and gate['mediana_visco'] == 0.36)
    art = {(r['evkey'], r['station']): float(r['env_corr'])
           for r in csv.DictReader(open(ACV.METRICS_ART))
           if r['config'] == '1m' and r['comp'] == 'V'}
    de = [abs(x['env_A'] - art[(x['evkey'], x['station'])]) for x in linhas
          if x['tier'] == 'elast' and (x['evkey'], x['station']) in art]
    gate['env_n'] = len(de)
    gate['env_max_d'] = round(float(max(de)), 4)
    gate['ok'] = gate['ok'] and gate['env_max_d'] <= 6e-4
    print('GATE:', gate)
    if not gate['ok']:
        sys.exit('gate failed: variant A does not reproduce the published metrics')

    res = dict(portao=gate, definicoes=__doc__.split('Variants')[1]
               .split('Gate')[0].strip(), variantes={}, pareado={},
               por_evento={}, delta_evento_s={})
    for var in ('A', 'A2', 'A1', 'B', 'C', 'envA', 'envA2', 'envA1',
                'envB', 'envC'):
        k = ('env_' + var[3:]) if var.startswith('env') else 'corr_' + var
        res['variantes'][var] = {t: resumo([x[k] for x in linhas
                                            if x['tier'] == t])
                                 for t in TIERS}
        # paired viscoelastic x elastic on the same pairs
        el = {(x['evkey'], x['station']): x[k] for x in linhas
              if x['tier'] == 'elast'}
        vi = {(x['evkey'], x['station']): x[k] for x in linhas
              if x['tier'] == 'visco'}
        ks = sorted(q for q in set(el) & set(vi)
                    if np.isfinite(el[q]) and np.isfinite(vi[q]))
        a = np.array([vi[q] for q in ks])
        b = np.array([el[q] for q in ks])
        ts = ACV.teste_sinal(a, b)
        # per event: median per event and sign over the 14 events
        evs = sorted(set(q[0] for q in ks))
        mv = [np.median([vi[q] for q in ks if q[0] == e]) for e in evs]
        me = [np.median([el[q] for q in ks if q[0] == e]) for e in evs]
        res['pareado'][var] = dict(
            n_pares=len(ks), n_nan=len(set(el) & set(vi)) - len(ks), mediana_dif=round(float(np.median(a - b)), 3),
            sinal_pares=ts, sinal_eventos=ACV.teste_sinal(mv, me))
        res['por_evento'][var] = {e: dict(elast=round(float(y), 3),
                                          visco=round(float(x), 3))
                                  for e, x, y in zip(evs, mv, me)}
    ctl = {}
    for t in TIERS:
        L = [x for x in linhas if x['tier'] == t
             and np.isfinite(x['env_B_troca'])]
        evs = sorted(set(x['evkey'] for x in L))
        ctl[t] = dict(
            n_pares=len(L), n_eventos=len(evs),
            env_certo=resumo([x['env_B'] for x in L]),
            env_trocado=resumo([x['env_B_troca'] for x in L]),
            corr_certo=resumo([x['corr_B'] for x in L]),
            corr_trocado=resumo([x['corr_B_troca'] for x in L]),
            sinal_env_pares=ACV.teste_sinal([x['env_B'] for x in L],
                                            [x['env_B_troca'] for x in L]),
            sinal_env_eventos=ACV.teste_sinal(
                [np.median([x['env_B'] for x in L if x['evkey'] == e])
                 for e in evs],
                [np.median([x['env_B_troca'] for x in L if x['evkey'] == e])
                 for e in evs]))
        print('CONTROL %s: env right %.3f x swapped %.3f (pairs %d/%d '
              'p=%g; events %d/%d p=%g); corr right %.3f x swapped %.3f'
              % (t, ctl[t]['env_certo']['mediana'],
                 ctl[t]['env_trocado']['mediana'],
                 ctl[t]['sinal_env_pares']['a_ganha'],
                 ctl[t]['sinal_env_pares']['n_sem_empate'],
                 ctl[t]['sinal_env_pares']['p'],
                 ctl[t]['sinal_env_eventos']['a_ganha'],
                 ctl[t]['sinal_env_eventos']['n_sem_empate'],
                 ctl[t]['sinal_env_eventos']['p'],
                 ctl[t]['corr_certo']['mediana'],
                 ctl[t]['corr_trocado']['mediana']))
    res['controle_troca_B'] = ctl
    res['delta_evento_s'] = {'%s|%s' % k: v for k, v in deltas.items()}
    res['delta_max_s'] = DELTA_MAX_S
    res['delta_no_limite'] = sorted('%s|%s' % k for k, v in deltas.items()
                                    if abs(abs(v) - DELTA_MAX_S) < 2e-3)
    res['lag_B_menos_A_s'] = resumo(
        [x['lagB_s'] - x['lagA_s'] for x in linhas])
    json.dump(res, open(os.path.join(OUT, 'alignment_sensitivity%s.json' % SUF), 'w'),
              indent=1, ensure_ascii=False)
    campos = ['evkey', 'area', 'station', 'serial', 'dist_m', 'tier',
              'corr_A', 'corr_A2', 'corr_A1', 'corr_B', 'corr_C',
              'env_A', 'env_A2', 'env_A1', 'env_B', 'env_C', 'lagA_s',
              'lagB_s', 'delta_ev_s', 'delta_ev_env_s', 'env_B_troca', 'corr_B_troca', 'pico_campo_s', 'pico_sint_s']
    with open(os.path.join(OUT, 'alignment_sensitivity%s_pairs.csv' % SUF), 'w') as f:
        w = csv.DictWriter(f, campos, extrasaction='ignore')
        w.writeheader()
        for x in linhas:
            w.writerow({c: (round(x[c], 4) if isinstance(x[c], float)
                            else x[c]) for c in campos})
    for var in ('A', 'A2', 'A1', 'B', 'C', 'envA', 'envA2', 'envA1',
                'envB', 'envC'):
        v, p = res['variantes'][var], res['pareado'][var]
        print('%-5s elast %.3f  visco %.3f  dif %+.3f  sign, pairs p=%g'
              '  events %d/%d p=%g'
              % (var, v['elast']['mediana'], v['visco']['mediana'],
                 p['mediana_dif'], p['sinal_pares']['p'],
                 p['sinal_eventos']['a_ganha'],
                 p['sinal_eventos']['n_sem_empate'],
                 p['sinal_eventos']['p']))


if __name__ == '__main__':
    main()
