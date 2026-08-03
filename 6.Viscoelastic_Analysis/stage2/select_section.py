#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
select_section.py — Stage 2 (2.5D): formal selection of the representative
section
============================================================================

For each event in the batch, sweeps the azimuth of the vertical plane
through the source (step 0.1°) and measures, per station, the
perpendicular and angular deviation relative to the plane. Criterion:
minimize the MEDIAN perpendicular deviation; quality = highest number of
stations with field data within a few degrees.

SELECTED SECTION: 2023_F8 (6/6 stations <=6.2°, all
with field data, 180 kg). The script formalizes the sweep (auditable),
freezes the section FRAME (base point, azimuth, s range, grid) and
generates the QC figure (map + section lithology preview).

Outputs (only ones): RESULTS/stage2/data/section_selection.json
                      RESULTS/stage2/figs/section_selection.png

Runs: 0.Environment/run_madagascar.sh "python3 6.Viscoelastic_Analysis/stage2/select_section.py"
(the figure needs the container's matplotlib; the computation is pure
numpy)
============================================================================
"""
import json
import os
import re

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
# the built models now live under RESULTS/ of the model folder
DEV = os.path.join(PROJ, '2.Build_Models', 'RESULTS')
RES_REMOTO = os.path.join(PROJ, '4.Simulations', 'RESULTS', 'baseline_1m')
OUT_DADOS = os.path.join(VE, 'RESULTS', 'stage2', 'data')
OUT_FIGS = os.path.join(VE, 'RESULTS', 'stage2', 'figs')
os.makedirs(OUT_DADOS, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

EVENTO = '2023_F8'          # user decision (see docstring)
MODELO = 'Model3D_F8'
MARGEM_TRAS = 50.0          # m behind the source (limited by the crop in x)
REC_DEPTH = 2.0             # m below the topography (= rec_depth_m from the 3D chain)

# batch events (same universe as stage0/stage1)
EVENTOS = (['1911_F%02d' % k for k in range(5, 11)] +
           ['2023_F%d' % k for k in (1, 2, 3, 4, 5, 6, 8)])


# source: extract_slice2d.py (read_rsf3d) — verbatim reuse
def read_rsf3d(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    o = lambda k: float(re.findall(r'\bo%s=([-\d.eE+]+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))
    return arr, (o('1'), o('2'), o('3'))


def varre_azimute(geo):
    """Best vertical plane through the source: minimizes median perp deviation."""
    sx, sy = geo['source']['x_m'], geo['source']['y_m']
    dx = np.array([r['x_m'] - sx for r in geo['receivers']])
    dy = np.array([r['y_m'] - sy for r in geo['receivers']])
    rng = np.hypot(dx, dy)
    best = None
    for k in range(1800):                      # 0..179.9° step 0.1°
        th = np.radians(k / 10.0)
        ux, uy = np.cos(th), np.sin(th)
        perp = -dx * uy + dy * ux
        med = float(np.median(np.abs(perp)))
        if best is None or med < best[0]:
            best = (med, k / 10.0)
    med, az = best
    th = np.radians(az)
    ux, uy = np.cos(th), np.sin(th)
    along = dx * ux + dy * uy
    perp = -dx * uy + dy * ux
    ang = np.degrees(np.arcsin(np.minimum(1.0, np.abs(perp) /
                                          np.maximum(rng, 1e-9))))
    return dict(az_deg=az, med_perp_m=round(med, 2),
                along_m=[round(float(v), 1) for v in along],
                perp_m=[round(float(v), 1) for v in perp],
                ang_deg=[round(float(v), 1) for v in ang],
                max_ang_deg=round(float(np.max(ang)), 1),
                n=len(rng))


def main():
    evj = json.load(open(os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')))['events']

    # ---- sweep over all events (auditable) -------------------
    varredura = {}
    for ev in EVENTOS:
        geo = json.load(open(os.path.join(RES_REMOTO, ev,
                                          'geometry_effective.json')))
        varredura[ev] = varre_azimute(geo)
        varredura[ev]['charge_kg'] = evj[ev]['charge_kg']
        varredura[ev]['n_holes'] = evj[ev]['n_holes']
    rank = sorted(varredura, key=lambda e: varredura[e]['max_ang_deg'])
    print('ranking (max ang):',
          [(e, varredura[e]['max_ang_deg']) for e in rank[:4]])

    # ---- frame of the chosen section ------------------------------------
    geo = json.load(open(os.path.join(RES_REMOTO, EVENTO,
                                      'geometry_effective.json')))
    v = varredura[EVENTO]
    az = v['az_deg']
    th = np.radians(az)
    u = np.array([np.cos(th), np.sin(th)])
    src = geo['source']
    sxy = np.array([src['x_m'], src['y_m']])
    crop = json.load(open(os.path.join(DEV, MODELO,
                                       'crop_info.json')))['crop']

    # s0: MARGEM_TRAS behind the source, without leaving the crop
    s0 = -MARGEM_TRAS
    for smin, val, comp in (('x', crop['x'][0], 0), ('y', crop['y'][0], 1)):
        if u[comp] > 1e-6:
            s0 = max(s0, (val - sxy[comp]) / u[comp])
    s0 = float(np.ceil(s0))
    # s1: largest s inside the crop
    s1 = 1e9
    for val, comp in ((crop['x'][1], 0), (crop['y'][1], 1)):
        if u[comp] > 1e-6:
            s1 = min(s1, (val - sxy[comp]) / u[comp])
    s1 = float(np.floor(s1))
    base_xy = sxy + s0 * u
    ns = int(round(s1 - s0)) + 1
    print('frame: az=%.1f°, s=[%g, %g] m, ns=%d, base=(%.1f, %.1f)'
          % (az, s0, s1, ns, base_xy[0], base_xy[1]))

    # ---- section preview (id) + topography ---------------------------
    idvol, (ox, oy, oz) = read_rsf3d(os.path.join(
        DEV, MODELO, 'model3d_id.rsf'))
    ss = np.arange(ns)
    xx = base_xy[0] + ss * u[0]
    yy = base_xy[1] + ss * u[1]
    ix = np.clip(np.round(xx - ox).astype(int), 0, idvol.shape[2] - 1)
    iy = np.clip(np.round(yy - oy).astype(int), 0, idvol.shape[1] - 1)
    sec_id = idvol[:, iy, ix].T                     # (ns, nz)
    nz = sec_id.shape[1]
    topo = np.full(ns, np.nan)
    for j in range(ns):
        rock = np.nonzero(sec_id[j] > 0)[0]
        if len(rock):
            topo[j] = oz + rock[0]                  # z of the 1st rock

    # ---- stations projected onto the section --------------------------------
    nomes = evj[EVENTO]['receivers_names']
    ests = []
    for r, nm in zip(geo['receivers'], nomes):
        dxy = np.array([r['x_m'], r['y_m']]) - sxy
        along = float(dxy @ u)
        j = int(np.clip(round(along - s0), 0, ns - 1))
        z_sec = float(topo[j] + REC_DEPTH)          # 2 m below the SECTION's topography
        ests.append(dict(idx=r['idx'], nome=nm,
                         along_m=round(along, 1),
                         perp_m=v['perp_m'][r['idx']],
                         ang_deg=v['ang_deg'][r['idx']],
                         dist3d_m=r['dist3d_m'],
                         z_real_m=round(r['z_m'], 1),
                         topo_real_m=round(r['topo_m'], 1),
                         z_secao_m=round(z_sec, 1)))

    out = dict(
        _comment=('Etapa 2 (2.5D): varredura de azimute por evento e frame '
                  'congelado da seção 2023_F8. Coordenadas locais do crop; '
                  's = coordenada ao longo da seção, fonte em s=0. '
                  'Seção selecionada: evento 2023_F8; '
                  'alternativas documentadas: 2023_F1, 1911_F06.'),
        varredura=varredura,
        escolha=dict(
            evento=EVENTO, modelo=MODELO, area='C',
            az_deg=az, base_xy_m=[round(float(b), 2) for b in base_xy],
            s_range_m=[s0, s1], ns=ns, nz=int(nz), oz_m=oz,
            d_m=1.0, rec_depth_m=REC_DEPTH,
            fonte=dict(s_m=0.0, x_m=src['x_m'], y_m=src['y_m'],
                       z_m=round(src['z_m'], 2),
                       topo_m=round(src['topo_m'], 2),
                       src_depth_m=src['src_depth_m'],
                       charge_kg=evj[EVENTO]['charge_kg'],
                       n_holes=evj[EVENTO]['n_holes']),
            estacoes=ests))
    pj = os.path.join(OUT_DADOS, 'section_selection.json')
    with open(pj, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)

    # ---- QC figure ----------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1],
                          width_ratios=[1.35, 1.0])

    # (a) map
    axm = fig.add_subplot(gs[0, 0])
    axm.add_patch(plt.Rectangle((crop['x'][0], crop['y'][0]),
                                crop['x'][1] - crop['x'][0],
                                crop['y'][1] - crop['y'][0],
                                fill=False, ec='0.5', ls=':', lw=1))
    p0, p1 = base_xy, base_xy + (s1 - s0) * u
    axm.plot([p0[0], p1[0]], [p0[1], p1[1]], 'k-', lw=1.5,
             label='section (az %.1f°)' % az)
    axm.plot(*sxy, 'r*', ms=16, label='source (180 kg)')
    for e, r in zip(ests, geo['receivers']):
        pproj = sxy + e['along_m'] * u
        axm.plot([r['x_m'], pproj[0]], [r['y_m'], pproj[1]],
                 'b:', lw=0.8)
        axm.plot(r['x_m'], r['y_m'], 'b^', ms=7)
        axm.annotate('%s (%.1f°)' % (e['nome'], e['ang_deg']),
                     (r['x_m'], r['y_m']), fontsize=7,
                     xytext=(4, 4), textcoords='offset points')
    axm.set_xlabel('x (m)'); axm.set_ylabel('y (m)')
    axm.set_aspect('equal'); axm.legend(fontsize=8, loc='lower right')
    axm.set_title('%s — map: stations and section plane' % EVENTO)

    # (b) sweep ranking
    axr = fig.add_subplot(gs[0, 1])
    evs = rank
    yv = np.arange(len(evs))
    cols = ['tab:red' if e == EVENTO else '0.6' for e in evs]
    axr.barh(yv, [varredura[e]['max_ang_deg'] for e in evs], color=cols)
    axr.set_yticks(yv)
    axr.set_yticklabels(['%s (n=%d)' % (e, varredura[e]['n'])
                         for e in evs], fontsize=7)
    axr.invert_yaxis()
    axr.set_xlabel('MAXIMUM angular deviation of the worst station (°)')
    axr.set_title('sweep: best plane per event')
    axr.axvline(6.2, color='tab:red', ls=':', lw=0.8)

    # (c) section lithology preview
    axs = fig.add_subplot(gs[1, :])
    cmap = ListedColormap(['#bfe4f5', '#8c6d31', '#bd9e39',
                           '#e7969c', '#7b4173'])
    ext = [s0, s1, oz + nz - 1, oz]                 # z downward
    axs.imshow(sec_id.T, cmap=cmap, vmin=-0.5, vmax=4.5,
               aspect='auto', extent=ext, interpolation='nearest')
    axs.plot(s0 + ss, topo, 'k-', lw=1)
    axs.plot(0.0, src['z_m'], 'r*', ms=14, label='source (%.1f m depth)'
             % src['src_depth_m'])
    for e in ests:
        axs.plot(e['along_m'], e['z_secao_m'], 'bv', ms=8)
        axs.annotate(e['nome'], (e['along_m'], e['z_secao_m']),
                     fontsize=7, xytext=(0, -10),
                     textcoords='offset points', ha='center')
    axs.set_xlabel('s along the section (m) — source at s=0')
    axs.set_ylabel('z of the model (m, downward)')
    axs.set_title('2.5D section: lithology (0=air, 1=L01, 2=L02, 3=L03, 4=L04), '
                  'topography and projected stations (2 m below the topo)')
    axs.legend(fontsize=8, loc='lower right')

    fig.tight_layout()
    pf = os.path.join(OUT_FIGS, 'section_selection.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
