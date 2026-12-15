#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounding box and charges per campaign against the model domain."""
import os

import openpyxl
from collections import defaultdict
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

XLSX = os.path.join(RP.DATA_INPUTS, 'blast_data.xlsx')
CROP = dict(x=(450.0, 1010.0), y=(150.0, 350.0))        # current crop
FULL = dict(x=(0.0, 1560.0), y=(0.0, 600.0))            # section domain
SECTIONS_Y = [100.0, 300.0, 500.0]                      # interpreted sections

wb = openpyxl.load_workbook(XLSX, data_only=True)
ws = wb['data']
hdr = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
rows = []
for r in range(2, ws.max_row + 1):
    v = {hdr[c - 1] or f'col{c}': ws.cell(row=r, column=c).value
         for c in range(1, ws.max_column + 1)}
    if v.get('ID') is not None:
        rows.append(v)

by_day = defaultdict(list)
for v in rows:
    by_day[str(v['Data'].date())].append(v)


def inside(bb, dom):
    return (dom['x'][0] <= bb[0] and bb[1] <= dom['x'][1]
            and dom['y'][0] <= bb[2] and bb[3] <= dom['y'][1])


for day in sorted(by_day):
    vs = by_day[day]
    print('=' * 78)
    print(f'CAMPAIGN {day} — {len(vs)} rows')
    # per blast (Local): source, holes, charge
    seen = {}
    for v in vs:
        L = str(v['Local'])
        if L not in seen:
            seen[L] = v
    print('  blasts:')
    for L, v in seen.items():
        print(f"    {L[-26:]:<26} source=({v['Xd']:7.1f},{v['Yd']:6.1f}) "
              f"H={v['H']:>5} holes={v['Nº de furos']:>3} "
              f"Qtot={v['Qtotal']:>6} kg  Q/delay={v['Q/retardo']:>5} kg")
    xs = [v['Xd'] for v in vs] + [v['Xm'] for v in vs]
    ys = [v['Yd'] for v in vs] + [v['Ym'] for v in vs]
    bb = (min(xs), max(xs), min(ys), max(ys))
    print(f'  bbox sources+stations: x=[{bb[0]:.0f},{bb[1]:.0f}] '
          f'y=[{bb[2]:.0f},{bb[3]:.0f}]')
    ok_crop = inside(bb, CROP)
    ok_full = inside(bb, FULL)
    dy = [min(abs(y - s) for s in SECTIONS_Y) for y in ys]
    print(f'  inside the current crop (450-1010 x 150-350)? {"YES" if ok_crop else "NO"}')
    print(f'  inside the section domain (0-1560 x 0-600)? {"YES" if ok_full else "NO"}')
    print(f'  y-distance to the nearest interpreted section: '
          f'max {max(dy):.0f} m (median {sorted(dy)[len(dy)//2]:.0f} m)')
