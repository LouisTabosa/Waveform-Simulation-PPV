# -*- coding: utf-8 -*-
"""
============================================================================
make_events_json.py — adds the single-hole batch events to events.json
============================================================================

Reads blast_data.xlsx and MERGES into events.json the 13 events of the
validation batch:

  - 2021-11-19 Holes 5-10  -> keys 1911_F05 .. 1911_F10 (single crop)
  - 2023-03-26 F1,F2,F3,F5,F6 and 2023-03-29 F4,F8 -> keys 2023_F1 .. 2023_F8

Conventions (identical to the baseline):
  - src_depth_m = H (hole depth; confirmed: H of 22 Jun = the src_depth_m
    14.25/17.0/15.67 of events 1-3)
  - rec_depth_m = 2.0 (global, already in the file)
  - receivers_xy_m in the ORDER of the xlsx rows (matched by coordinate)
  - stations with y >= 550 m EXCLUDED from the simulation (outside the
    geological domain) — recorded in receivers_excluded
  - existing keys (1, 2, 3) remain BYTE-IDENTICAL -> no old SCons target
    is rebuilt

Extra fields per event (ignored by the SConstruct, used in the analysis):
  receivers_names, charge_kg, n_holes, H_m, date, local, collar_z_m.

Note F4/F8: n_holes=2/3 with Qtotal==Q/retardo -> adjacent holes (pattern
~2.6x3.0 m) fired SIMULTANEOUSLY; << lambda (~100 m) -> a point source
with the total charge is a valid approximation (documented in the paper).

Usage (container, needs openpyxl; from the repo root):
  0.Environment/run_madagascar.sh --pip-openpyxl \
      "python3 1.Data/make_events_json.py"
"""
import openpyxl, json, os, shutil, datetime, unicodedata

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(SCRIPT_DIR, 'inputs', 'blast_data.xlsx')
EVJSON = os.path.join(SCRIPT_DIR, 'RESULTS', 'events.json')
Y_EXCL = 550.0          # stations with Ym >= Y_EXCL leave simulation/analysis

# (date, suffix of Local) -> event key
TARGETS = {}
for k in range(5, 11):
    TARGETS[(datetime.date(2021, 11, 19), 'Hole %d' % k)] = '1911_F%02d' % k
for k in (1, 2, 3, 5, 6):
    TARGETS[(datetime.date(2023, 3, 26), 'F%d' % k)] = '2023_F%d' % k
for k in (4, 8):
    TARGETS[(datetime.date(2023, 3, 29), 'F%d' % k)] = '2023_F%d' % k


def main():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h) if h is not None else '' for h in rows[0]]
    idx = {h: i for i, h in enumerate(hdr)}
    g = lambda r, c: r[idx[c]]

    novos = {}
    for r in rows[1:]:
        d = g(r, 'Data')
        if d is None:
            continue
        dd = d.date() if isinstance(d, datetime.datetime) else d
        local = str(g(r, 'Local'))
        key = None
        for (td, suf), k in TARGETS.items():
            if dd == td and local.endswith('_' + suf):
                key = k
                break
        if key is None:
            continue
        ev = novos.setdefault(key, dict(
            source_xy_m=[round(float(g(r, 'Xd')), 2),
                         round(float(g(r, 'Yd')), 2)],
            src_depth_m=float(g(r, 'H')),
            receivers_xy_m=[], receivers_names=[], receivers_z_m=[],
            receivers_excluded=[],
            charge_kg=float(g(r, 'Q/retardo')),
            n_holes=int(g(r, 'Nº de furos')),
            H_m=float(g(r, 'H')),
            date=str(dd), local=local,
            collar_z_m=(float(g(r, 'Zd')) if g(r, 'Zd') is not None else None)))
        name = str(g(r, 'REC'))
        xm, ym = round(float(g(r, 'Xm')), 2), round(float(g(r, 'Ym')), 2)
        if ym >= Y_EXCL:
            ev['receivers_excluded'].append(
                dict(name=name, x_m=xm, y_m=ym, reason='y>=%.0f' % Y_EXCL))
        else:
            ev['receivers_xy_m'].append([xm, ym])
            ev['receivers_names'].append(name)
            zm = g(r, 'Zm')
            ev['receivers_z_m'].append(
                float(zm) if zm is not None else None)

    assert len(novos) == 13, 'expected 13 events, found %d: %s' % (
        len(novos), sorted(novos))

    with open(EVJSON) as f:
        cfg = json.load(f)
    ja = [k for k in novos if k in cfg['events']]
    if ja:
        print('WARNING: overwriting existing keys: %s' % ja)
    shutil.copy2(EVJSON, EVJSON + '.bak')
    for k in sorted(novos):
        cfg['events'][k] = novos[k]
    with open(EVJSON, 'w') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print('events.json updated (%d events in total; backup .bak).'
          % len(cfg['events']))
    for k in sorted(novos):
        ev = novos[k]
        print('  %-9s source=(%7.2f,%7.2f) H=%5.2f Q=%5.0f kg n_holes=%d '
              'rec=%d excl=%d' % (k, ev['source_xy_m'][0], ev['source_xy_m'][1],
                                  ev['src_depth_m'], ev['charge_kg'],
                                  ev['n_holes'], len(ev['receivers_xy_m']),
                                  len(ev['receivers_excluded'])))


if __name__ == '__main__':
    main()
