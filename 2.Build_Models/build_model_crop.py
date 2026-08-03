#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==========================================================================
CROPPED MODELS FOR THE SINGLE-BOREHOLE BATCH — build_model_crop.py
==========================================================================

Generalization of build_model123.py (same splines, pinch-outs, Gaussian
smoothing and z rule; identical constants). The top surfaces are built
ONLY ONCE over the full domain [0,1560]x[0,600] and each crop is just a
slice at write time — inside it, each model is identical to the baseline
and to the other crops (comparability across events guaranteed).

CROP RULE (recipe from the paper): for each event,
bbox = envelope of source + SIMULATED stations with a 50 m margin in x
and y, rounded outward to the meter; z = [floor(minimum L04 elevation
within the crop)-1, 400] (baseline rule). Stations with y>=550 m have
already been excluded from events.json (outside the geological domain).

Batch crops (events from 1.Data/RESULTS/events.json):
  Model3D_1911  <- 1911_F05..F10 (identical bboxes -> single crop)
  Model3D_F1..F8 <- 2023_F1..F8 (one per event; F7 does not exist)
(E2/22-06 uses the existing Model3D [450,1010]x[150,350] — do not rebuild.)

QC per crop:
  - source/stations within the bbox with margins >= 50 m (by
    construction; verified anyway);
  - plausible lithology fractions;
  - datum: z_model(top) + elevation_xlsx should be ~constant (the model
    uses a z axis inverted relative to the real elevation); reports
    median and spread — high spread = local model imprecision
    (informative, not fatal);
  - 3-panel figure (lithology, top+geometry, Vp).

Usage (container):
  0.Environment/run_madagascar.sh --pip-openpyxl \
      "python3 .../2.Build_Models/build_model_crop.py [--only NAME]"
==========================================================================
"""

import os, sys, time, json, argparse

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, UnivariateSpline, interp1d
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

# =========================================================================
#  CONFIGURATION (identical to build_model123.py)
# =========================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX_FILE = os.path.join(SCRIPT_DIR, 'inputs', 'Layers.xlsx')
EVENTOS_JSON = os.path.join(SCRIPT_DIR, '..', '1.Data', 'RESULTS', 'events.json')

X_MIN_FULL, X_MAX_FULL = 0.0, 1560.0
Y_MIN_FULL, Y_MAX_FULL = 0.0, 600.0
Z_BASE = 400.0

Y_POSITIONS = [0.0, 100.0, 300.0, 500.0, 600.0]
YPOS_TO_SEC = [2, 2, 1, 0, 0]

RESOLUTION = 1.0
MARGIN = 50.0            # m — margin from the crop rule

NX_FULL = int((X_MAX_FULL - X_MIN_FULL) / RESOLUTION) + 1
NY_FULL = int((Y_MAX_FULL - Y_MIN_FULL) / RESOLUTION) + 1

CAMADAS = ['L01', 'L02', 'L03', 'L04']
SUFIXOS = {0: '2-2l', 1: '3-3l', 2: '4-4l'}
LAYER_ID = {'AR': 0, 'L01': 1, 'L02': 2, 'L03': 3, 'L04': 4}

VELOCIDADES = {'AR': 340.0, 'L01': 3348.0, 'L02': 3188.0,
               'L03': 2682.0, 'L04': 3053.0}
VELOCIDADES_S = {'AR': 0.0, 'L01': 2038.0, 'L02': 1987.0,
                 'L03': 1745.0, 'L04': 1866.0}
DENSIDADES = {'AR': 0.0, 'L01': 2920.0, 'L02': 3320.0,
              'L03': 3460.0, 'L04': 3220.0}
LAYER_COLORS = {'AR': '#CCEEFF', 'L01': '#00CC44', 'L02': '#0000FF',
                'L03': '#FFDD00', 'L04': '#66FFAA'}

SPLINE_SMOOTH_FACTOR = 1.5
GAUSS_SIGMA_SURFACE = 5.0
PINCH_OUT_WIDTH = 60.0

# crop -> events served (keys from events.json)
CROPS = {
    'Model3D_1911': ['1911_F%02d' % k for k in range(5, 11)],
    'Model3D_F1': ['2023_F1'],
    'Model3D_F2': ['2023_F2'],
    'Model3D_F3': ['2023_F3'],
    'Model3D_F4': ['2023_F4'],
    'Model3D_F5': ['2023_F5'],
    'Model3D_F6': ['2023_F6'],
    'Model3D_F8': ['2023_F8'],
}

# =========================================================================
#  HELPERS (identical to build_model123.py)
# =========================================================================

def smooth_interp_x(x_data, z_data, x_eval, smooth_factor=2):
    n = len(x_data)
    s = smooth_factor * n
    idx_sort = np.argsort(x_data)
    x_s = x_data[idx_sort]
    z_s = z_data[idx_sort]
    _, unique_idx = np.unique(x_s, return_index=True)
    x_s = x_s[unique_idx]
    z_s = z_s[unique_idx]
    if len(x_s) < 4:
        f = interp1d(x_s, z_s, kind='linear', fill_value='extrapolate')
        return f(x_eval)
    try:
        spl = UnivariateSpline(x_s, z_s, s=s, k=4)
    except Exception:
        spl = UnivariateSpline(x_s, z_s, s=s, k=3)
    return spl(x_eval)


def build_topo_with_pinchout(x_data, z_data, x_eval, smooth_factor=1.5,
                             pinch_width=60.0, is_always_present=True):
    z_interp = smooth_interp_x(x_data, z_data, x_eval, smooth_factor)
    x_start = x_data.min(); x_end = x_data.max()
    z_start = z_data[np.argmin(x_data)]; z_end = z_data[np.argmax(x_data)]
    if is_always_present:
        z_interp[x_eval < x_start] = z_start
        z_interp[x_eval > x_end] = z_end
    else:
        if x_start > X_MIN_FULL + 5:
            trans_start = x_start - pinch_width
            mask_trans = (x_eval >= trans_start) & (x_eval < x_start)
            if np.any(mask_trans):
                t = (x_eval[mask_trans] - trans_start) / pinch_width
                z_interp[mask_trans] = Z_BASE + 0.5 * (1 - np.cos(np.pi * t)) \
                    * (z_start - Z_BASE)
            z_interp[x_eval < trans_start] = Z_BASE
        if x_end < X_MAX_FULL - 5:
            trans_end = x_end + pinch_width
            mask_trans = (x_eval > x_end) & (x_eval <= trans_end)
            if np.any(mask_trans):
                t = (x_eval[mask_trans] - x_end) / pinch_width
                z_interp[mask_trans] = z_end + 0.5 * (1 - np.cos(np.pi * t)) \
                    * (Z_BASE - z_end)
            z_interp[x_eval > trans_end] = Z_BASE
    return z_interp


def write_rsf_header(path, data_file, n1, d1, o1, l1, u1,
                     n2, d2, o2, l2, u2, n3=None, d3=None, o3=None,
                     l3="", u3=""):
    with open(path, 'w') as f:
        f.write('sfin="stdin"\n')
        f.write('in="%s"\n' % data_file)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=%d\nd1=%g\no1=%g\nlabel1="%s"\nunit1="%s"\n'
                % (n1, d1, o1, l1, u1))
        f.write('n2=%d\nd2=%g\no2=%g\nlabel2="%s"\nunit2="%s"\n'
                % (n2, d2, o2, l2, u2))
        if n3 is not None:
            f.write('n3=%d\nd3=%g\no3=%g\nlabel3="%s"\nunit3="%s"\n'
                    % (n3, d3, o3, l3, u3))


# =========================================================================
#  1. SURFACES OVER THE FULL DOMAIN (built once)
# =========================================================================

def build_full_surfaces():
    print("[surfaces] reading Layers.xlsx and interpolating (full domain)")
    dados = {}
    for camada in CAMADAS:
        dados[camada] = {}
        for sec_idx, sufixo in SUFIXOS.items():
            sheet = '%s%s' % (camada, sufixo)
            df = pd.read_excel(XLSX_FILE, sheet_name=sheet) \
                   .sort_values('x').reset_index(drop=True)
            dados[camada][sec_idx] = df

    x_fino = np.linspace(X_MIN_FULL, X_MAX_FULL, max(2000, NX_FULL))
    topo_secao = {}
    for camada in CAMADAS:
        topo_secao[camada] = {}
        for sec_idx in range(3):
            df = dados[camada][sec_idx]
            z_interp = build_topo_with_pinchout(
                df.x.values, df.z.values, x_fino,
                smooth_factor=SPLINE_SMOOTH_FACTOR,
                pinch_width=PINCH_OUT_WIDTH,
                is_always_present=(camada == 'L04'))
            topo_secao[camada][sec_idx] = np.clip(z_interp, 0, Z_BASE)

    x_malha_full = np.linspace(X_MIN_FULL, X_MAX_FULL, NX_FULL)
    y_malha_full = np.linspace(Y_MIN_FULL, Y_MAX_FULL, NY_FULL)

    topo_3d = {}
    for camada in CAMADAS:
        superficie = np.zeros((NX_FULL, NY_FULL))
        for ix in range(NX_FULL):
            idx_fino = np.argmin(np.abs(x_fino - x_malha_full[ix]))
            z5 = np.array([topo_secao[camada][YPOS_TO_SEC[k]][idx_fino]
                           for k in range(len(Y_POSITIONS))])
            cs = CubicSpline(Y_POSITIONS, z5, bc_type='natural')
            superficie[ix, :] = cs(y_malha_full)
        topo_3d[camada] = np.clip(superficie, 0, Z_BASE)

    sigma_px = GAUSS_SIGMA_SURFACE / RESOLUTION
    for camada in CAMADAS:
        original = topo_3d[camada].copy()
        smoothed = gaussian_filter(topo_3d[camada], sigma=sigma_px)
        smoothed[original > Z_BASE - 5] = Z_BASE
        topo_3d[camada] = np.clip(smoothed, 0, Z_BASE)

    for camada in ['L01', 'L02', 'L03']:
        mask_exists = topo_3d[camada] < Z_BASE - 5
        topo_3d[camada] = np.where(
            mask_exists,
            np.maximum(topo_3d[camada], topo_3d['L04'] + RESOLUTION),
            topo_3d[camada])

    print("[surfaces] ready (%d x %d)" % (NX_FULL, NY_FULL))
    return topo_3d, dados


# =========================================================================
#  2. A SINGLE CROP
# =========================================================================

def crop_bbox(events, ev_cfg):
    """Rule from the paper: envelope of source+simulated stations with a 50 m margin."""
    xs, ys = [], []
    for k in events:
        ev = ev_cfg['events'][k]
        xs.append(ev['source_xy_m'][0]); ys.append(ev['source_xy_m'][1])
        for rx, ry in ev['receivers_xy_m']:
            xs.append(rx); ys.append(ry)
    x0 = max(X_MIN_FULL, np.floor(min(xs) - MARGIN))
    x1 = min(X_MAX_FULL, np.ceil(max(xs) + MARGIN))
    y0 = max(Y_MIN_FULL, np.floor(min(ys) - MARGIN))
    y1 = min(Y_MAX_FULL, np.ceil(max(ys) + MARGIN))
    return float(x0), float(x1), float(y0), float(y1)


def build_crop(name, events, topo_3d, ev_cfg):
    t0 = time.time()
    X_MIN, X_MAX, Y_MIN, Y_MAX = crop_bbox(events, ev_cfg)
    out_dir = os.path.join(SCRIPT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    IX0 = int(round((X_MIN - X_MIN_FULL) / RESOLUTION))
    IX1 = int(round((X_MAX - X_MIN_FULL) / RESOLUTION)) + 1
    IY0 = int(round((Y_MIN - Y_MIN_FULL) / RESOLUTION))
    IY1 = int(round((Y_MAX - Y_MIN_FULL) / RESOLUTION)) + 1
    NX = IX1 - IX0; NY = IY1 - IY0

    topo_crop = {c: topo_3d[c][IX0:IX1, IY0:IY1].copy() for c in CAMADAS}
    x_malha = np.linspace(X_MIN, X_MAX, NX)
    y_malha = np.linspace(Y_MIN, Y_MAX, NY)

    z_topo_modelo = max(0, np.floor(topo_crop['L04'].min()) - 1)
    NZ = int((Z_BASE - z_topo_modelo) / RESOLUTION) + 1
    z_malha = np.linspace(z_topo_modelo, Z_BASE, NZ)
    dx = dy = RESOLUTION
    dz = z_malha[1] - z_malha[0] if NZ > 1 else RESOLUTION

    print("\n%s: events %s" % (name, ','.join(events)))
    print("  bbox x=[%.0f,%.0f] y=[%.0f,%.0f] z=[%.0f,%.0f] -> %d x %d x %d"
          % (X_MIN, X_MAX, Y_MIN, Y_MAX, z_topo_modelo, Z_BASE, NX, NY, NZ))

    # --- voxels (painter's algorithm, plane-by-plane; identical to the baseline)
    l04_bottom = np.full((NX, NY), Z_BASE)
    for cam in ['L03', 'L02', 'L01']:
        exists = topo_crop[cam] < Z_BASE - 5
        l04_bottom = np.where(exists,
                              np.minimum(l04_bottom, topo_crop[cam]),
                              l04_bottom)
    l01_exists = topo_crop['L01'] < Z_BASE - 5
    l02_exists = topo_crop['L02'] < Z_BASE - 5

    vel_map = np.array([VELOCIDADES[c] for c in
                        ['AR', 'L01', 'L02', 'L03', 'L04']], dtype=np.float32)
    vs_map = np.array([VELOCIDADES_S[c] for c in
                       ['AR', 'L01', 'L02', 'L03', 'L04']], dtype=np.float32)
    rho_map = np.array([DENSIDADES[c] for c in
                        ['AR', 'L01', 'L02', 'L03', 'L04']], dtype=np.float32)

    paths = {n: os.path.join(out_dir, 'model3d_%s.rsf@' % n)
             for n in ['vel', 'vs', 'rho', 'id']}
    fh = {n: open(p, 'wb') for n, p in paths.items()}
    counts = np.zeros(5, dtype=np.int64)

    for iz in range(NZ):
        z_val = z_malha[iz]
        plane_id = np.full((NX, NY), LAYER_ID['L03'], dtype=np.int32)
        plane_id[l02_exists & (z_val >= topo_crop['L02'])] = LAYER_ID['L02']
        plane_id[l01_exists & (z_val >= topo_crop['L01'])] = LAYER_ID['L01']
        plane_id[(z_val >= topo_crop['L04']) & (z_val < l04_bottom)] = \
            LAYER_ID['L04']
        plane_id[z_val < topo_crop['L04']] = LAYER_ID['AR']

        fh['vel'].write(vel_map[plane_id].astype(np.float32).tobytes(order='F'))
        fh['vs'].write(vs_map[plane_id].astype(np.float32).tobytes(order='F'))
        fh['rho'].write(rho_map[plane_id].astype(np.float32).tobytes(order='F'))
        fh['id'].write(plane_id.astype(np.float32).tobytes(order='F'))
        counts += np.bincount(plane_id.ravel(), minlength=5)

    for f in fh.values():
        f.close()

    total = counts.sum()
    fracs = {c: float(counts[LAYER_ID[c]]) / total
             for c in ['AR', 'L01', 'L02', 'L03', 'L04']}
    print("  fractions:", ' '.join('%s=%.1f%%' % (c, 100 * fracs[c])
                                 for c in ['AR', 'L01', 'L02', 'L03', 'L04']))

    for hname, bname in [('model3d_vel', 'model3d_vel.rsf@'),
                         ('model3d_vs', 'model3d_vs.rsf@'),
                         ('model3d_rho', 'model3d_rho.rsf@'),
                         ('model3d_id', 'model3d_id.rsf@')]:
        write_rsf_header(os.path.join(out_dir, hname + '.rsf'), bname,
                         NX, dx, X_MIN, "X", "m", NY, dy, Y_MIN, "Y", "m",
                         NZ, dz, z_topo_modelo, "Z", "m")
    for camada in CAMADAS:
        bname = 'topo_%s.rsf@' % camada
        with open(os.path.join(out_dir, bname), 'wb') as f:
            f.write(topo_crop[camada].astype(np.float32).tobytes(order='F'))
        write_rsf_header(os.path.join(out_dir, 'topo_%s.rsf' % camada), bname,
                         NX, dx, X_MIN, "X", "m", NY, dy, Y_MIN, "Y", "m")

    # ---------------- QC ----------------
    def topo_at(x, y):
        ix = min(max(int(round((x - X_MIN) / dx)), 0), NX - 1)
        iy = min(max(int(round((y - Y_MIN) / dy)), 0), NY - 1)
        return float(topo_crop['L04'][ix, iy])

    qc = dict(crop=dict(x=[X_MIN, X_MAX], y=[Y_MIN, Y_MAX],
                        z=[float(z_topo_modelo), Z_BASE],
                        nx=NX, ny=NY, nz=NZ),
              events=events, fracoes=fracs, datum=[], gates=[])
    ok = True
    datum_vals = []
    for k in events:
        ev = ev_cfg['events'][k]
        sx, sy = ev['source_xy_m']
        mx = min(sx - X_MIN, X_MAX - sx); my = min(sy - Y_MIN, Y_MAX - sy)
        if not (mx >= MARGIN - 1 and my >= MARGIN - 1):
            print("  GATE FAILED: source %s with margin %.1f/%.1f" % (k, mx, my))
            ok = False
        z_src = topo_at(sx, sy) + ev['src_depth_m']
        if not (z_topo_modelo < z_src < Z_BASE):
            print("  GATE FAILED: z_source %s = %.1f" % (k, z_src))
            ok = False
        for i, (rx, ry) in enumerate(ev['receivers_xy_m']):
            rmx = min(rx - X_MIN, X_MAX - rx)
            rmy = min(ry - Y_MIN, Y_MAX - ry)
            if not (rmx >= MARGIN - 1 and rmy >= MARGIN - 1):
                print("  GATE FAILED: rec %d of %s margin %.1f/%.1f"
                      % (i, k, rmx, rmy))
                ok = False
            zm = (ev.get('receivers_z_m') or [None] * 99)[i] \
                if i < len(ev.get('receivers_z_m', [])) else None
            if zm is not None:
                datum_vals.append(topo_at(rx, ry) + zm)
        if ev.get('collar_z_m') is not None:
            datum_vals.append(topo_at(sx, sy) + ev['collar_z_m'])

    if datum_vals:
        dv = np.array(datum_vals)
        qc['datum'] = dict(mediana=float(np.median(dv)),
                           minimo=float(dv.min()), maximo=float(dv.max()),
                           espalhamento=float(dv.max() - dv.min()), n=len(dv))
        print("  datum (z_model+elevation): median=%.1f, spread=%.1f m "
              "(n=%d)%s" % (np.median(dv), dv.max() - dv.min(), len(dv),
                            "  << WARNING >10 m"
                            if dv.max() - dv.min() > 10 else ""))
    qc['gates_ok'] = ok

    with open(os.path.join(out_dir, 'crop_info.json'), 'w') as f:
        json.dump(qc, f, indent=2, ensure_ascii=False)

    # ---------------- QC figure ----------------
    cmap_layers = ListedColormap([LAYER_COLORS[c] for c in
                                  ['AR', 'L01', 'L02', 'L03', 'L04']])
    ev0 = ev_cfg['events'][events[0]]
    sy0 = ev0['source_xy_m'][1]
    iy = np.argmin(np.abs(y_malha - sy0))
    lid_slice = np.zeros((NX, NZ), dtype=np.float32)
    with open(paths['id'], 'rb') as f:
        for iz in range(NZ):
            f.seek((iz * NX * NY + iy * NX) * 4)
            lid_slice[:, iz] = np.frombuffer(f.read(NX * 4), dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    ax = axes[0]
    ax.pcolormesh(x_malha, z_malha, lid_slice.T, cmap=cmap_layers,
                  vmin=-0.5, vmax=4.5, shading='nearest')
    ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_BASE, z_topo_modelo)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
    ax.set_title('%s — litologia em y=%.0f m (fonte %s)'
                 % (name, y_malha[iy], events[0]))

    ax = axes[1]
    Zm = np.ma.masked_where(topo_crop['L04'].T > Z_BASE - 5,
                            topo_crop['L04'].T)
    im = ax.pcolormesh(x_malha, y_malha, Zm, cmap='terrain_r',
                       shading='nearest')
    plt.colorbar(im, ax=ax, label='Z topo L04 (m)')
    for k in events:
        ev = ev_cfg['events'][k]
        ax.plot(*ev['source_xy_m'], 'r*', markersize=12)
        rxs = [r[0] for r in ev['receivers_xy_m']]
        rys = [r[1] for r in ev['receivers_xy_m']]
        ax.plot(rxs, rys, 'kv', markersize=6)
    ax.add_patch(Rectangle((X_MIN + MARGIN, Y_MIN + MARGIN),
                           (X_MAX - X_MIN) - 2 * MARGIN,
                           (Y_MAX - Y_MIN) - 2 * MARGIN,
                           fill=False, ls='--', ec='r', lw=0.8))
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_title('topo + geometria (tracejado = margem %d m)' % MARGIN)
    ax.set_aspect('equal')

    ax = axes[2]
    vel_slice = np.zeros((NX, NZ), dtype=np.float32)
    with open(paths['vel'], 'rb') as f:
        for iz in range(NZ):
            f.seek((iz * NX * NY + iy * NX) * 4)
            vel_slice[:, iz] = np.frombuffer(f.read(NX * 4), dtype=np.float32)
    im = ax.pcolormesh(x_malha, z_malha, vel_slice.T, cmap='viridis',
                       vmin=2500, vmax=3400, shading='nearest')
    plt.colorbar(im, ax=ax, label='Vp (m/s)')
    ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_BASE, z_topo_modelo)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
    ax.set_title('Vp em y=%.0f m' % y_malha[iy])

    plt.tight_layout()
    fig_path = os.path.join(out_dir, 'qc_%s.png' % name)
    plt.savefig(fig_path, dpi=130, bbox_inches='tight')
    plt.close()

    print("  written to %s (%.1f s)%s"
          % (out_dir, time.time() - t0, "" if ok else "  ** GATES FAILED **"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', help='build only a single crop (name)')
    args = ap.parse_args()

    with open(EVENTOS_JSON) as f:
        ev_cfg = json.load(f)

    crops = {args.only: CROPS[args.only]} if args.only else CROPS
    topo_3d, _ = build_full_surfaces()

    all_ok = True
    for name, events in crops.items():
        all_ok &= build_crop(name, events, topo_3d, ev_cfg)

    print("\n%s" % ("ALL GATES OK" if all_ok
                    else "** THERE ARE FAILING GATES — review before the kit **"))
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
