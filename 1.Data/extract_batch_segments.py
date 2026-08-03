#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==========================================================================
extract_batch_segments.py — field segments of the single-hole batch
==========================================================================

Cuts the field windows per event x station for the validation batch
(2021-11-19 Holes 5-10 + 2023 F1-F8), DRIVEN by the fingerprint audit
(mirror_audit.json), which has already mapped each xlsx row ->
(file in waveforms/, window, t_on, cost).

Output: segments_batch/{EVKEY}_{REC}.csv + segments_batch/index.json

Usage (from the repo root):
  RUN_DIR=$PWD/1.Data 0.Environment/run_madagascar.sh --pip-openpyxl \
      "python3 1.Data/extract_batch_segments.py"
==========================================================================
"""
import os, sys, json, datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wf_lib
from wf_lib import COMPS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WFDIR = os.path.join(SCRIPT_DIR, 'inputs', 'waveforms')
AUDIT = os.path.join(SCRIPT_DIR, 'RESULTS', 'mirror_audit.json')
EVJSON = os.path.join(SCRIPT_DIR, 'RESULTS', 'events.json')
XLSX = os.path.join(SCRIPT_DIR, 'inputs', 'blast_data.xlsx')
OUT = os.path.join(SCRIPT_DIR, 'RESULTS', 'segments_batch')

COST_MAX = 0.10
PRE_S, POS_S = wf_lib.PRE_S, wf_lib.POS_S
GATE = (0.70, 1.40)

# audit campaign -> (date, prefix for the event key)
CAMPANHAS = {
    '2021-11-19': lambda local: '1911_F%02d' % int(local.split('Hole ')[-1]),
    '2023-03-26': lambda local: '2023_' + local.split('_')[-1],
    '2023-03-29': lambda local: '2023_' + local.split('_')[-1],
}


def load_xlsx_ppv():
    """(date, local, rec) -> (vt, vv, vl)"""
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h) if h is not None else '' for h in rows[0]]
    idx = {h: i for i, h in enumerate(hdr)}
    out = {}
    for r in rows[1:]:
        d = r[idx['Data']]
        if d is None:
            continue
        dd = d.date() if isinstance(d, datetime.datetime) else d
        key = (str(dd), str(r[idx['Local']]), str(r[idx['REC']]))
        vals = [r[idx[c]] for c in ('vt', 'vv', 'vl')]
        if any(v is None for v in vals):
            continue                      # row without measurement -> no gate
        out[key] = tuple(float(v) for v in vals)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    audit = json.load(open(AUDIT))
    ev_cfg = json.load(open(EVJSON))
    ppv_xlsx = load_xlsx_ppv()

    cache = {}
    index = []
    n_ok = n_skip_cost = n_skip_excl = n_gate_bad = 0

    for camp, keyfun in CAMPANHAS.items():
        for row in audit[camp]['rows']:
            m = row.get('match')
            local, rec = row['local'], row['rec']
            if not m or m.get('cost') is None or m['cost'] > COST_MAX:
                n_skip_cost += 1
                continue
            evkey = keyfun(local)
            ev = ev_cfg['events'].get(evkey)
            assert ev is not None, 'event %s is not in events.json' % evkey
            if rec not in ev.get('receivers_names', []):
                n_skip_excl += 1        # excluded station (y>=550)
                continue

            fpath = os.path.join(WFDIR, m['file'])
            if m['file'] not in cache:
                cache[m['file']] = wf_lib.load_waveform(fpath)
            d = cache[m['file']]
            t = d['Time_s']
            fs = 1.0 / (t[1] - t[0])
            i0 = max(0, int((m['t_on'] - PRE_S) * fs))
            i1 = min(len(t), int((m['t_on'] + POS_S) * fs))

            seg = {c: d[c][i0:i1] - np.mean(d[c][i0:i1]) for c in COMPS}
            tt = t[i0:i1] - t[i0]
            fname = '%s_%s.csv' % (evkey, rec)
            arr = np.column_stack([tt] + [seg[c] for c in COMPS])
            np.savetxt(os.path.join(OUT, fname), arr, delimiter=',',
                       header='Time_s,' + ','.join(COMPS), comments='',
                       fmt='%.6f')

            ppv_seg = [float(np.max(np.abs(seg[c]))) for c in COMPS]
            xk = (camp, local, rec)
            vx = ppv_xlsx.get(xk)
            ratios = ([ppv_seg[i] / vx[i] if vx[i] > 0 else np.nan
                       for i in range(3)] if vx else None)
            gate_ok = (ratios is not None and
                       all(GATE[0] <= r <= GATE[1]
                           for r in ratios if np.isfinite(r)))
            if not gate_ok:
                n_gate_bad += 1

            ri = ev['receivers_names'].index(rec)
            index.append(dict(
                evkey=evkey, rec=rec, rec_idx=ri, file=m['file'],
                win=m['win'], nwin=m['nwin'], t_on=m['t_on'],
                cost=m['cost'], fs=fs, csv=fname,
                ppv_seg=ppv_seg, ppv_xlsx=vx,
                ratios=[round(r, 3) for r in ratios] if ratios else None,
                gate_ok=bool(gate_ok),
                dist_xlsx=row.get('dist')))
            n_ok += 1

    with open(os.path.join(OUT, 'index.json'), 'w') as f:
        json.dump(dict(criado=datetime.datetime.now().isoformat(
            timespec='seconds'),
            cost_max=COST_MAX, gate=GATE, pre_s=PRE_S, pos_s=POS_S,
            n_segmentos=n_ok, n_skip_custo=n_skip_cost,
            n_skip_excluida=n_skip_excl, n_gate_reprovado=n_gate_bad,
            segmentos=index), f, indent=2, ensure_ascii=False)

    por_ev = {}
    for e in index:
        por_ev.setdefault(e['evkey'], []).append(e)
    print('segments written: %d | skipped by cost: %d | excluded '
          'station: %d | GATE failed: %d'
          % (n_ok, n_skip_cost, n_skip_excl, n_gate_bad))
    for k in sorted(por_ev):
        es = por_ev[k]
        bad = [e['rec'] for e in es if not e['gate_ok']]
        print('  %-9s %d segments%s'
              % (k, len(es), ('  BAD GATE: ' + ','.join(bad)) if bad else ''))
    if n_gate_bad:
        print('\n** THERE ARE FAILED GATES — review before running the simulation batch **')
    sys.exit(1 if n_gate_bad else 0)


if __name__ == '__main__':
    main()
