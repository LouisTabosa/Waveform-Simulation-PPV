#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==========================================================================
3D GEOLOGICAL MODEL — Events 1-3 (cropped domain) — build_model123.py
==========================================================================

Derived from an earlier internal model builder. Differences:

  * SAVED domain reduced to cover only the first 3 events
    from the field-events spreadsheet:
        x ∈ [450, 1010] m   (before 0-1560)
        y ∈ [150, 350] m    (before 0-600)
        z: rule unchanged — model top given by the minimum elevation of
            the CE within the crop; source remains at 'elevation +
            borehole depth'.
  * Resolution: 1 m.
  * The top surfaces are built over the FULL ORIGINAL DOMAIN, with the
    same splines, pinch-outs and Gaussian smoothing as the original
    script, and the crop is applied only when writing the voxels.
    Guarantee: inside the crop the model is identical to the baseline
    (no new spline/Gaussian/pinch-out edge effects).
  * GLOBAL coordinates preserved in the RSF headers (o1=150, o2=150),
    so that the event geometry (e.g., source E1 at x=590) remains valid
    without translation.
  * Extra validation at the end: terrain elevation (CE) and source z
    ('elevation + borehole depth') for the 3 events, and margins to the
    crop boundaries for source and receivers.

==========================================================================
"""

import os, sys, time, json

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, UnivariateSpline, interp1d
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# =========================================================================
#  CONFIGURATION
# =========================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Local copy with sheets already in neutral alias (L012-2l, ..., L044-4l);
# values checked cell by cell against the original.
XLSX_FILE = os.path.join(SCRIPT_DIR, 'inputs', 'Layers.xlsx')
EVENTOS_JSON = os.path.join(SCRIPT_DIR, 'inputs', 'events123.json')

# --- ORIGINAL domain (surfaces built here, as in the baseline) ---
X_MIN_FULL, X_MAX_FULL = 0.0, 1560.0
Y_MIN_FULL, Y_MAX_FULL = 0.0, 600.0
Z_BASE = 400.0

# --- SAVED crop (events 1-3) ---
X_MIN, X_MAX = 450.0, 1010.0
Y_MIN, Y_MAX = 150.0, 350.0

# Y positions of the control sections for interpolation (unchanged):
#   y=0   → copy of 4-4l | y=100 → 4-4l | y=300 → 3-3l | y=500 → 2-2l
#   y=600 → copy of 2-2l
Y_POSITIONS = [0.0, 100.0, 300.0, 500.0, 600.0]
YPOS_TO_SEC = [2, 2, 1, 0, 0]

# --- Resolution ---
RESOLUTION = 1.0   # meters

NX_FULL = int((X_MAX_FULL - X_MIN_FULL) / RESOLUTION) + 1
NY_FULL = int((Y_MAX_FULL - Y_MIN_FULL) / RESOLUTION) + 1

# Crop indices in the full grid
IX0 = int(round((X_MIN - X_MIN_FULL) / RESOLUTION))
IX1 = int(round((X_MAX - X_MIN_FULL) / RESOLUTION)) + 1
IY0 = int(round((Y_MIN - Y_MIN_FULL) / RESOLUTION))
IY1 = int(round((Y_MAX - Y_MIN_FULL) / RESOLUTION)) + 1
NX = IX1 - IX0
NY = IY1 - IY0
# NZ will be computed after determining z_topo within the crop

# --- Layers (neutral alias; IDs match the numbering) ---
CAMADAS = ['L01', 'L02', 'L03', 'L04']
SUFIXOS = {0: '2-2l', 1: '3-3l', 2: '4-4l'}

PRIORIDADE = {'L03': 1, 'L02': 2, 'L01': 3, 'L04': 4, 'AR': 5}
LAYER_ID   = {'AR': 0, 'L01': 1, 'L02': 2, 'L03': 3, 'L04': 4}

VELOCIDADES = {      # Vp (m/s)
    'AR': 340.0,
    'L01': 3348.0,
    'L02': 3188.0,
    'L03': 2682.0,
    'L04': 3053.0,
}

VELOCIDADES_S = {    # Vs (m/s)
    'AR': 0.0,
    'L01': 2038.0,
    'L02': 1987.0,
    'L03': 1745.0,
    'L04': 1866.0,
}

DENSIDADES = {       # ρ (kg/m³)
    'AR': 0.0,
    'L01': 2920.0,
    'L02': 3320.0,
    'L03': 3460.0,
    'L04': 3220.0,
}

LAYER_COLORS = {
    'AR': '#CCEEFF',
    'L01': '#00CC44',
    'L02': '#0000FF',
    'L03': '#FFDD00',
    'L04': '#66FFAA',
}

# --- Smoothing (unchanged relative to the baseline) ---
SPLINE_SMOOTH_FACTOR = 1.5
GAUSS_SIGMA_SURFACE = 5.0    # meters
PINCH_OUT_WIDTH = 60.0       # meters

OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'RESULTS', 'Model3D')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================================
#  HELPER FUNCTIONS (identical to the baseline)
# =========================================================================

def smooth_interp_x(x_data, z_data, x_eval, smooth_factor=2):
    """Smoothed interpolation in x using UnivariateSpline."""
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


def build_topo_with_pinchout(x_data, z_data, x_eval,
                             smooth_factor=1.5, pinch_width=60.0,
                             is_always_present=True):
    """
    Top of a layer in x, with a smooth transition at the pinch-outs.
    The reference bounds are those of the FULL DOMAIN (baseline).
    """
    z_interp = smooth_interp_x(x_data, z_data, x_eval, smooth_factor)

    x_start = x_data.min()
    x_end   = x_data.max()
    z_start = z_data[np.argmin(x_data)]
    z_end   = z_data[np.argmax(x_data)]

    if is_always_present:
        mask_left  = x_eval < x_start
        mask_right = x_eval > x_end
        z_interp[mask_left]  = z_start
        z_interp[mask_right] = z_end
    else:
        if x_start > X_MIN_FULL + 5:
            trans_start = x_start - pinch_width
            mask_trans = (x_eval >= trans_start) & (x_eval < x_start)
            mask_outside = x_eval < trans_start
            if np.any(mask_trans):
                t = (x_eval[mask_trans] - trans_start) / pinch_width
                t_smooth = 0.5 * (1 - np.cos(np.pi * t))
                z_interp[mask_trans] = Z_BASE + t_smooth * (z_start - Z_BASE)
            z_interp[mask_outside] = Z_BASE

        if x_end < X_MAX_FULL - 5:
            trans_end = x_end + pinch_width
            mask_trans = (x_eval > x_end) & (x_eval <= trans_end)
            mask_outside = x_eval > trans_end
            if np.any(mask_trans):
                t = (x_eval[mask_trans] - x_end) / pinch_width
                t_smooth = 0.5 * (1 - np.cos(np.pi * t))
                z_interp[mask_trans] = z_end + t_smooth * (Z_BASE - z_end)
            z_interp[mask_outside] = Z_BASE

    return z_interp


# =========================================================================
#  1. READING THE DATA
# =========================================================================
t0 = time.time()
print("=" * 70)
print("  3D GEOLOGICAL MODEL — EVENTS 1-3 (crop)")
print(f"  Surfaces over the full domain {NX_FULL} x {NY_FULL};"
      f" writing at x=[{X_MIN:.0f},{X_MAX:.0f}], y=[{Y_MIN:.0f},{Y_MAX:.0f}]")
print(f"  Resolution: {RESOLUTION} m → crop {NX} x {NY} (x,y)")
print("=" * 70)

print("\n[1/8] Reading data...")
dados = {}
for camada in CAMADAS:
    dados[camada] = {}
    for sec_idx, sufixo in SUFIXOS.items():
        sheet = f"{camada}{sufixo}"
        df = pd.read_excel(XLSX_FILE, sheet_name=sheet).sort_values('x').reset_index(drop=True)
        dados[camada][sec_idx] = df
        print(f"  {sheet}: {len(df)} pts, x=[{df.x.min():.0f},{df.x.max():.0f}]")


# =========================================================================
#  2. INTERPOLATION OF THE TOPS IN X (per section) — full domain
# =========================================================================
print("\n[2/8] Interpolating tops in x (smoothed, full domain)...")

x_fino = np.linspace(X_MIN_FULL, X_MAX_FULL, max(2000, NX_FULL))

topo_secao = {}
for camada in CAMADAS:
    topo_secao[camada] = {}
    for sec_idx in range(3):
        df = dados[camada][sec_idx]
        is_top = (camada == 'L04')      # L04 (top layer) always present

        z_interp = build_topo_with_pinchout(
            df.x.values, df.z.values, x_fino,
            smooth_factor=SPLINE_SMOOTH_FACTOR,
            pinch_width=PINCH_OUT_WIDTH,
            is_always_present=is_top
        )

        z_interp = np.clip(z_interp, 0, Z_BASE)
        topo_secao[camada][sec_idx] = z_interp

        print(f"  {camada} sec{sec_idx}: z=[{z_interp.min():.1f}, {z_interp.max():.1f}]")


# =========================================================================
#  3. INTERPOLATION BETWEEN SECTIONS (y direction) — full domain
# =========================================================================
print("\n[3/8] Interpolating in y (CubicSpline, full domain)...")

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

    superficie = np.clip(superficie, 0, Z_BASE)
    topo_3d[camada] = superficie
    print(f"  {camada}: z=[{superficie.min():.1f}, {superficie.max():.1f}]")


# =========================================================================
#  4. SMOOTHING + CONSISTENCY (full domain) AND CROP
# =========================================================================
print("\n[4/8] Smoothing surfaces, consistency rules, and crop...")

sigma_px = GAUSS_SIGMA_SURFACE / RESOLUTION

for camada in CAMADAS:
    original = topo_3d[camada].copy()
    smoothed = gaussian_filter(topo_3d[camada], sigma=sigma_px)
    no_layer = original > Z_BASE - 5
    smoothed[no_layer] = Z_BASE
    smoothed = np.clip(smoothed, 0, Z_BASE)
    topo_3d[camada] = smoothed

print(f"  Gaussian applied (sigma={GAUSS_SIGMA_SURFACE}m = {sigma_px:.1f} px)")

# ONLY RULE: no sub-layer may start above L04 (top).
for camada in ['L01', 'L02', 'L03']:
    mask_exists = topo_3d[camada] < Z_BASE - 5
    topo_3d[camada] = np.where(
        mask_exists,
        np.maximum(topo_3d[camada], topo_3d['L04'] + RESOLUTION),
        topo_3d[camada]
    )

print("  Consistency rules applied")

# --- Crop of the surfaces ---
topo_crop = {c: topo_3d[c][IX0:IX1, IY0:IY1].copy() for c in CAMADAS}
x_malha = x_malha_full[IX0:IX1]
y_malha = y_malha_full[IY0:IY1]

# --- model z_topo: same rule as the baseline, applied to the crop ---
z_topo_modelo = max(0, np.floor(topo_crop['L04'].min()) - 1)
NZ = int((Z_BASE - z_topo_modelo) / RESOLUTION) + 1
z_malha = np.linspace(z_topo_modelo, Z_BASE, NZ)

dx = RESOLUTION
dy = RESOLUTION
dz = z_malha[1] - z_malha[0] if NZ > 1 else RESOLUTION

print(f"\n  Final grid (crop): {NX} x {NY} x {NZ} = {NX*NY*NZ:,} voxels")
print(f"  dx={dx:.2f}m, dy={dy:.2f}m, dz={dz:.2f}m")
print(f"  x: [{X_MIN:.0f}, {X_MAX:.0f}] m | y: [{Y_MIN:.0f}, {Y_MAX:.0f}] m"
      f" | z: [{z_topo_modelo:.1f}, {Z_BASE:.0f}] m")
print(f"  (~{NX*NY*NZ*4/1e6:.0f} MB per binary file)")


# =========================================================================
#  5. BUILDING THE 3D MODEL (plane-by-plane, crop only)
# =========================================================================
print("\n[5/8] Building 3D model (plane-by-plane, crop)...")

# Bottom of L04 = shallowest top among the existing sub-layers
l04_bottom = np.full((NX, NY), Z_BASE)
for cam in ['L03', 'L02', 'L01']:
    exists = topo_crop[cam] < Z_BASE - 5
    l04_bottom = np.where(exists, np.minimum(l04_bottom, topo_crop[cam]),
                          l04_bottom)

l01_exists = topo_crop['L01'] < Z_BASE - 5
l02_exists = topo_crop['L02'] < Z_BASE - 5
l03_exists = topo_crop['L03'] < Z_BASE - 5

vel_map = np.array([VELOCIDADES['AR'], VELOCIDADES['L01'], VELOCIDADES['L02'],
                    VELOCIDADES['L03'], VELOCIDADES['L04']], dtype=np.float32)
vs_map = np.array([VELOCIDADES_S['AR'], VELOCIDADES_S['L01'], VELOCIDADES_S['L02'],
                   VELOCIDADES_S['L03'], VELOCIDADES_S['L04']], dtype=np.float32)
rho_map = np.array([DENSIDADES['AR'], DENSIDADES['L01'], DENSIDADES['L02'],
                    DENSIDADES['L03'], DENSIDADES['L04']], dtype=np.float32)

vel_path = os.path.join(OUTPUT_DIR, 'model3d_vel.rsf@')
vs_path  = os.path.join(OUTPUT_DIR, 'model3d_vs.rsf@')
rho_path = os.path.join(OUTPUT_DIR, 'model3d_rho.rsf@')
lid_path = os.path.join(OUTPUT_DIR, 'model3d_id.rsf@')

f_vel = open(vel_path, 'wb')
f_vs  = open(vs_path, 'wb')
f_rho = open(rho_path, 'wb')
f_lid = open(lid_path, 'wb')

TODAS_CAMADAS = ['AR'] + CAMADAS
counts = {cam: 0 for cam in TODAS_CAMADAS}

t1 = time.time()
for iz in range(NZ):
    z_val = z_malha[iz]

    # --- Priority assignment (painter's algorithm) ---
    # Base: everything is L03; L02 and L01 overwrite; L04 on top; AR above.
    plane_id = np.full((NX, NY), LAYER_ID['L03'], dtype=np.int32)

    l02_mask = l02_exists & (z_val >= topo_crop['L02'])
    plane_id[l02_mask] = LAYER_ID['L02']

    l01_mask = l01_exists & (z_val >= topo_crop['L01'])
    plane_id[l01_mask] = LAYER_ID['L01']

    l04_mask = (z_val >= topo_crop['L04']) & (z_val < l04_bottom)
    plane_id[l04_mask] = LAYER_ID['L04']

    above = z_val < topo_crop['L04']
    plane_id[above] = LAYER_ID['AR']

    plane_vel = vel_map[plane_id]
    plane_vs  = vs_map[plane_id]
    plane_rho = rho_map[plane_id]

    f_vel.write(plane_vel.astype(np.float32).tobytes(order='F'))
    f_vs.write(plane_vs.astype(np.float32).tobytes(order='F'))
    f_rho.write(plane_rho.astype(np.float32).tobytes(order='F'))
    f_lid.write(plane_id.astype(np.float32).tobytes(order='F'))

    for cam in TODAS_CAMADAS:
        counts[cam] += np.sum(plane_id == LAYER_ID[cam])

    if (iz + 1) % max(1, NZ // 10) == 0:
        pct = 100 * (iz + 1) / NZ
        elapsed = time.time() - t1
        eta = elapsed / (iz + 1) * (NZ - iz - 1)
        print(f"  {pct:5.1f}% ({iz+1}/{NZ}) — {elapsed:.1f}s, ~{eta:.0f}s remaining")

f_vel.close()
f_vs.close()
f_rho.close()
f_lid.close()

total = sum(counts.values())
print(f"\n  Statistics:")
for cam in TODAS_CAMADAS:
    pct = 100 * counts[cam] / total
    print(f"    {cam}: {counts[cam]:>12,} voxels ({pct:5.1f}%)")


# =========================================================================
#  6. WRITING THE RSF HEADERS (global coordinates preserved)
# =========================================================================
print("\n[6/8] Writing RSF headers...")

def write_rsf_header(filename, data_file, n1, d1, o1, l1, u1,
                     n2, d2, o2, l2, u2, n3=None, d3=None, o3=None,
                     l3="", u3=""):
    with open(os.path.join(OUTPUT_DIR, filename), 'w') as f:
        f.write(f'sfin="stdin"\n')
        f.write(f'in="{data_file}"\n')
        f.write(f'data_format="native_float"\nesize=4\ntype="float"\n')
        f.write(f'n1={n1}\nd1={d1}\no1={o1}\nlabel1="{l1}"\nunit1="{u1}"\n')
        f.write(f'n2={n2}\nd2={d2}\no2={o2}\nlabel2="{l2}"\nunit2="{u2}"\n')
        if n3 is not None:
            f.write(f'n3={n3}\nd3={d3}\no3={o3}\nlabel3="{l3}"\nunit3="{u3}"\n')

for name in ['model3d_vel', 'model3d_vs', 'model3d_rho', 'model3d_id']:
    write_rsf_header(f'{name}.rsf', f'{name}.rsf@',
                     NX, dx, X_MIN, "X", "m",
                     NY, dy, Y_MIN, "Y", "m",
                     NZ, dz, z_topo_modelo, "Z", "m")

for camada in CAMADAS:
    data_file = f'topo_{camada}.rsf@'
    with open(os.path.join(OUTPUT_DIR, data_file), 'wb') as f:
        f.write(topo_crop[camada].astype(np.float32).tobytes(order='F'))
    write_rsf_header(f'topo_{camada}.rsf', data_file,
                     NX, dx, X_MIN, "X", "m",
                     NY, dy, Y_MIN, "Y", "m")

print("  Headers written (o1=%.0f, o2=%.0f — global coordinates)" % (X_MIN, Y_MIN))


# =========================================================================
#  7. VALIDATION OF THE EVENT 1-3 GEOMETRY
# =========================================================================
print("\n[7/8] Validating event 1-3 geometry within the crop...")

with open(EVENTOS_JSON) as f:
    ev_cfg = json.load(f)
rec_depth = float(ev_cfg.get('rec_depth_m', 2.0))

def topo_at(x, y):
    """Top elevation (L04) in the model's z coordinate, nearest node."""
    ix = int(round((x - X_MIN) / dx))
    iy = int(round((y - Y_MIN) / dy))
    ix = min(max(ix, 0), NX - 1)
    iy = min(max(iy, 0), NY - 1)
    return topo_crop['L04'][ix, iy]

def margens(x, y):
    return min(x - X_MIN, X_MAX - x), min(y - Y_MIN, Y_MAX - y)

geom_report = {'crop': {'x': [X_MIN, X_MAX], 'y': [Y_MIN, Y_MAX],
                        'z': [float(z_topo_modelo), Z_BASE]},
               'events': {}}
ALERTA_MARGEM = 30.0   # m — proximity to the border worth noting

for ev_id in ['1', '2', '3']:
    ev = ev_cfg['events'][ev_id]
    sx, sy = ev['source_xy_m']
    sdep = ev['src_depth_m']
    cota = topo_at(sx, sy)
    z_src = cota + sdep                       # 'cota + profundidade do furo'
    mx, my = margens(sx, sy)
    print(f"\n  Event {ev_id}: source ({sx:.2f}, {sy:.2f})")
    print(f"    top elevation (L04) = {cota:.2f} m | z_source = elevation + {sdep:.2f}"
          f" = {z_src:.2f} m")
    print(f"    source margins: x={mx:.1f} m, y={my:.1f} m"
          + ("  << WARNING (<%.0f m)" % ALERTA_MARGEM
             if min(mx, my) < ALERTA_MARGEM else ""))
    assert X_MIN < sx < X_MAX and Y_MIN < sy < Y_MAX, "source outside the crop"
    assert z_topo_modelo < z_src < Z_BASE, "source outside the z range"

    recs = []
    for k, (rx, ry) in enumerate(ev['receivers_xy_m']):
        rcota = topo_at(rx, ry)
        rmx, rmy = margens(rx, ry)
        flag = min(rmx, rmy) < ALERTA_MARGEM
        recs.append({'xy': [rx, ry], 'cota_topo': float(rcota),
                     'z_rec': float(rcota + rec_depth),
                     'margem_x': round(rmx, 2), 'margem_y': round(rmy, 2),
                     'perto_da_borda': bool(flag)})
        assert X_MIN < rx < X_MAX and Y_MIN < ry < Y_MAX, \
            f"receiver {k} of event {ev_id} outside the crop"
        if flag:
            print(f"    receiver R{k:02d} ({rx:.2f}, {ry:.2f}):"
                  f" margin x={rmx:.1f} m, y={rmy:.1f} m  << WARNING")

    geom_report['events'][ev_id] = {
        'source_xy_m': [sx, sy], 'src_depth_m': sdep,
        'cota_topo_m': float(cota), 'z_fonte_m': float(z_src),
        'margem_fonte_x_m': round(mx, 2), 'margem_fonte_y_m': round(my, 2),
        'receivers': recs,
    }

with open(os.path.join(OUTPUT_DIR, 'events123_geometry.json'), 'w') as f:
    json.dump(geom_report, f, indent=2)
print("\n  events123_geometry.json written")


# =========================================================================
#  8. DIAGNOSTIC FIGURES
# =========================================================================
print("\n[8/8] Generating figures...")

cmap_layers = ListedColormap([
    LAYER_COLORS['AR'],
    LAYER_COLORS['L01'],
    LAYER_COLORS['L02'],
    LAYER_COLORS['L03'],
    LAYER_COLORS['L04'],
])

legend_elements = [
    Patch(facecolor=LAYER_COLORS['AR'], edgecolor='k', label='AR - Ar (topografia)'),
    Patch(facecolor=LAYER_COLORS['L04'], edgecolor='k', label='L04 - Litologia 04'),
    Patch(facecolor=LAYER_COLORS['L03'], edgecolor='k', label='L03 - Litologia 03'),
    Patch(facecolor=LAYER_COLORS['L02'], edgecolor='k', label='L02 - Litologia 02'),
    Patch(facecolor=LAYER_COLORS['L01'], edgecolor='k', label='L01 - Litologia 01'),
]

def load_zplane(filepath, nx, ny, iz):
    offset = iz * nx * ny * 4
    with open(filepath, 'rb') as f:
        f.seek(offset)
        data = np.frombuffer(f.read(nx * ny * 4), dtype=np.float32)
    return data.reshape((nx, ny), order='F')

def load_yslice(filepath, nx, ny, nz, iy):
    result = np.zeros((nx, nz), dtype=np.float32)
    with open(filepath, 'rb') as f:
        for iz in range(nz):
            base_offset = (iz * nx * ny + iy * nx) * 4
            f.seek(base_offset)
            row = np.frombuffer(f.read(nx * 4), dtype=np.float32)
            result[:, iz] = row
    return result


# ------ Figure 1: y=300 (original section 3-3l) + interpolated slices ------
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
cortes_fig1 = [(300.0, 'y=300m (ORIG. 3-3l)', 1),
               (225.0, 'y=225m (interpolada)', None),
               (150.0, 'y=150m (interpolada)', None)]

for ax, (y_val, titulo, sec_idx) in zip(axes, cortes_fig1):
    iy = np.argmin(np.abs(y_malha - y_val))
    fatia = load_yslice(lid_path, NX, NY, NZ, iy)

    ax.pcolormesh(x_malha, z_malha, fatia.T,
                  cmap=cmap_layers, vmin=-0.5, vmax=4.5, shading='nearest')

    if sec_idx is not None:
        for camada in CAMADAS:
            df = dados[camada][sec_idx]
            m = (df.x >= X_MIN) & (df.x <= X_MAX)
            ax.plot(df.x[m], df.z[m], 'k.', markersize=2, alpha=0.6)

    for camada in CAMADAS:
        z_top = topo_crop[camada][:, iy]
        mask = z_top < Z_BASE - 5
        ax.plot(x_malha[mask], z_top[mask], 'k-', linewidth=0.5, alpha=0.4)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Z_BASE, z_topo_modelo)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title(titulo, fontsize=12,
                 color='red' if sec_idx is not None else 'black')

fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=10,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle('Crop validation: model vs data (3-3l) and interpolated slices',
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig1_validacao.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print("  fig1_validacao.png")


# ------ Figure 2: Slices in y within the crop ------
y_cortes = [150, 200, 235, 270, 300, 350]
fig, axes = plt.subplots(2, 3, figsize=(20, 8))

for idx, y_val in enumerate(y_cortes):
    ax = axes.flat[idx]
    iy = np.argmin(np.abs(y_malha - y_val))
    fatia = load_yslice(lid_path, NX, NY, NZ, iy)

    ax.pcolormesh(x_malha, z_malha, fatia.T,
                  cmap=cmap_layers, vmin=-0.5, vmax=4.5, shading='nearest')

    is_orig = abs(y_val - 300) < 5
    cor = 'red' if is_orig else 'black'
    suf = ' (ORIG.)' if is_orig else ''
    ax.set_title(f'y={y_val}m{suf}', color=cor, fontsize=10)
    ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_BASE, z_topo_modelo)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')

fig.suptitle('Y sections in the crop (y=235-285 covers sources and receivers)',
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig2_slices_y.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print("  fig2_slices_y.png")


# ------ Figure 3: Horizontal slices ------
z_slices = [int(z) for z in np.linspace(z_topo_modelo + 10, 380, 6)]
fig, axes = plt.subplots(2, 3, figsize=(18, 7))

for idx, z_val in enumerate(z_slices):
    ax = axes.flat[idx]
    iz = np.argmin(np.abs(z_malha - z_val))
    fatia = load_zplane(lid_path, NX, NY, iz)

    ax.pcolormesh(x_malha, y_malha, fatia.T,
                  cmap=cmap_layers, vmin=-0.5, vmax=4.5, shading='nearest')
    ax.set_title(f'z = {z_val}m', fontsize=11)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_aspect('equal')

fig.suptitle('Fatias Horizontais (recorte)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig3_slices_z.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print("  fig3_slices_z.png")


# ------ Figure 4: Velocities ------
VP_VMIN, VP_VMAX = 2500.0, 3400.0   # scale shared by the 3 panels
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

iy_mid = NY // 2
fatia = load_yslice(vel_path, NX, NY, NZ, iy_mid)
ax = axes[0]
im = ax.pcolormesh(x_malha, z_malha, fatia.T, cmap='viridis', vmin=VP_VMIN, vmax=VP_VMAX,
                   shading='nearest')
ax.set_title(f'Velocidade — y={y_malha[iy_mid]:.0f}m')
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_BASE, z_topo_modelo)
ax.set_xlabel('X (m)'); ax.set_ylabel('Z (m)')
plt.colorbar(im, ax=ax, label='Vp (m/s)')

ix_mid = NX // 2
fatia_x = np.zeros((NY, NZ), dtype=np.float32)
with open(vel_path, 'rb') as f:
    for iz in range(NZ):
        base_offset = (iz * NX * NY) * 4
        f.seek(base_offset)
        plane = np.frombuffer(f.read(NX * NY * 4), dtype=np.float32)
        fatia_x[:, iz] = plane.reshape((NX, NY), order='F')[ix_mid, :]

ax = axes[1]
im = ax.pcolormesh(y_malha, z_malha, fatia_x.T, cmap='viridis', vmin=VP_VMIN, vmax=VP_VMAX,
                   shading='nearest')
ax.set_title(f'Velocidade — x={x_malha[ix_mid]:.0f}m')
ax.set_ylim(Z_BASE, z_topo_modelo)
ax.set_xlabel('Y (m)'); ax.set_ylabel('Z (m)')
plt.colorbar(im, ax=ax, label='Vp (m/s)')

iz_mid = NZ // 3
fatia_z = load_zplane(vel_path, NX, NY, iz_mid)
ax = axes[2]
im = ax.pcolormesh(x_malha, y_malha, fatia_z.T, cmap='viridis', vmin=VP_VMIN, vmax=VP_VMAX,
                   shading='nearest')
ax.set_title(f'Velocidade — z={z_malha[iz_mid]:.0f}m')
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
ax.set_aspect('equal')
plt.colorbar(im, ax=ax, label='Vp (m/s)')

fig.suptitle('Modelo de Velocidades 3D (recorte)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_velocidades.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print("  fig4_velocidades.png")


# ------ Figure 5: Top surfaces + event geometry ------
fig, axes = plt.subplots(2, 2, figsize=(16, 8))
X_mesh, Y_mesh = np.meshgrid(x_malha, y_malha)

for idx, camada in enumerate(CAMADAS):
    ax = axes.flat[idx]
    Z_plot = topo_crop[camada].T
    Z_masked = np.ma.masked_where(Z_plot > Z_BASE - 5, Z_plot)
    im = ax.pcolormesh(X_mesh, Y_mesh, Z_masked, cmap='terrain_r',
                       shading='nearest')
    ax.set_title(f'Topo de {camada}', fontsize=12)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    plt.colorbar(im, ax=ax, label='Z (m)')

    if camada == 'L04':
        for ev_id, mk in zip(['1', '2', '3'], ['*', '^', 's']):
            ev = ev_cfg['events'][ev_id]
            sx, sy = ev['source_xy_m']
            ax.plot(sx, sy, mk, color='red', markersize=10,
                    label=f'Fonte E{ev_id}')
        rxs = [r[0] for r in ev_cfg['events']['1']['receivers_xy_m']]
        rys = [r[1] for r in ev_cfg['events']['1']['receivers_xy_m']]
        ax.plot(rxs, rys, 'kv', markersize=6, label='Receptores')
        ax.legend(fontsize=7, loc='lower right')

fig.suptitle('Top surfaces (crop) + geometry of events 1-3',
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'fig5_topos.png'), dpi=150,
            bbox_inches='tight')
plt.close()
print("  fig5_topos.png")


# =========================================================================
#  SUMMARY
# =========================================================================
elapsed = time.time() - t0
print(f"\n{'='*70}")
print(f"  DONE in {elapsed:.1f}s")
print(f"{'='*70}")
print(f"  Resolution: {RESOLUTION} m")
print(f"  Grid (crop): {NX} x {NY} x {NZ} = {NX*NY*NZ:,} voxels")
print(f"  X: [{X_MIN:.0f}, {X_MAX:.0f}] m")
print(f"  Y: [{Y_MIN:.0f}, {Y_MAX:.0f}] m")
print(f"  Z: [{z_topo_modelo:.1f}, {Z_BASE:.0f}] m  (source at elevation + borehole depth)")
print(f"  Surfaces: built over the full domain and cropped")
print(f"  Smoothing: spline s={SPLINE_SMOOTH_FACTOR}×n, Gauss σ={GAUSS_SIGMA_SURFACE}m")
print(f"  Output: {OUTPUT_DIR}")
print(f"{'='*70}")
