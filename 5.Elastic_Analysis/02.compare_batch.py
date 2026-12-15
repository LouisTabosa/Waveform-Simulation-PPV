#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
02.compare_batch.py — field x synthetic for the ENTIRE single-hole batch,
                  at all available resolutions
============================================================================

Generalizes 01.compare_signature.py (same metrics chain):
  synthetic: u -> v=du/dt -> LP40(o4)+HP2(o2) filtfilt -> field's time
             base; V=-vz; R/T by source->station azimuth;
  alignment: 3C envelope, lag in [0; 0.8 s]; ±60 ms refinement per
             component; empirical polarity; metrics within the
             synthetic's support window; optimal per-trace scale
             (reported — feeds the absolute-amplitude chain).

Automatic run discovery per event:
  '1m'      4.Elastic_Simulations/RESULTS/baseline_1m/<run>/  (E2 = 2)
  '1m_local10'  (E2 only) 4.Elastic_Simulations/RESULTS/signature_variants/2_stf,
             the 1.0-s run with the empirical STF (check)
  multi-res configs: 4.Elastic_Simulations/RESULTS/multires/<ev>__<cfg>/

Field: E2 <- segments_signature/ (Signature); others <- segments_batch/
(matched by 1.Data/01.audit_mirroring.py; on 2021-11-19 the holes are
labelled by the match of the peaks, in ascending firing order).

Outputs: RESULTS/data/metrics_batch.csv, summary_batch.json,
        RESULTS/figs/batch/compare_<ev>_V.png

Usage (container): ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/02.compare_batch.py [--events 2,1911_F05]"
============================================================================
"""
import os
import sys
import argparse, csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('multires', 'variants')
from elastic_metrics import EVJSON, OUT_DADOS, process_event  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', default='')
    args = ap.parse_args()
    with open(EVJSON) as f:
        ev_cfg = json.load(f)
    todos = ['2'] + ['1911_F%02d' % k for k in range(5, 11)] + \
        ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)]
    events = args.events.split(',') if args.events else todos

    rows, summary = [], {}
    for ev in events:
        process_event(ev, ev_cfg, rows, summary)

    if rows:
        csv_path = os.path.join(OUT_DADOS, 'metrics_batch.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(OUT_DADOS, 'summary_batch.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print('\n✓ %s (%d rows)' % (csv_path, len(rows)))
        for ev in summary:
            for cfg, s in summary[ev].items():
                print('  %-9s %-16s corr V/R/T = %.2f/%.2f/%.2f (n=%d)'
                      % (ev, cfg, s['median_corr']['V'],
                         s['median_corr']['R'], s['median_corr']['T'],
                         s['n_pares']))
    else:
        print('no metric rows produced')


if __name__ == '__main__':
    main()
