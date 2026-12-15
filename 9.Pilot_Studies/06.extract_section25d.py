#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
06.extract_section25d.py — section 2023_F8 grids for the
solver
============================================================================

Reads the fixed frame in RESULTS/data/section_selection.json and
extracts the vertical section (arbitrary azimuth, nearest-neighbor 1 m)
from the Model3D_F8 volumes, KEEPING THE AIR (vacuum: vp=vs=0,
rho=1e-6 << rhomin=0.01) — unlike the 2-D pilot, which filled air with rock
(there the effect canceled in the ratio; here the free surface at the
topography is the point).

Writes, in the sfewefd2d_visco_vac format (psava family):
  den.rsf              (n1=z, n2=x)  kg/m3, air=1e-6
  ccc.rsf              (n1=z, n2=x, n3=4) c11,c33,c55,c13 RELAXED
  taup/taus/tauo.rsf   (n1=z, n2=x)  SLS L=1 (air: tau_eps=tau_sigma inert)
  sou.rsf / rec.rsf    physical coordinates (x'=s-s0, model z)
  wav25d.rsf           paper's STF as (n1=1, n2=2 channels, n3=nt):
                       channel 0 = sigma_zz (STF), channel 1 = sigma_xx = 0
  vp/vs/id.rsf         copies for analysis (not solver input)
  par.json             grid, CFL, receivers, lithology fractions

Conventions inherited from the 2-D pilot (03.extract_slice2d.py): F0=12.3 Hz,
tauo=1/(2*pi*F0), Qs(id)=alfa*Vs_litho (calibrate_alpha.json), Qp=2*Qs,
tau_eps=tauo*(1+2/(Q-1)); input vp/vs = RELAXED velocities.

Runs with plain Python + numpy (no container needed):
  python3 9.Pilot_Studies/06.extract_section25d.py
  [--ds 0.5 --out section_F8_dx05 --dt 5e-5 --nt 30001]   (convergence)
Writes only to 9.Pilot_Studies/RESULTS/<out>/.
============================================================================
"""
import argparse
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')
from section25d import (  # noqa: E402
    CAL, DEV, DT_STF, F0, LITO_VS, NT_STF, REC_DS, RHO_AR, SEL, TAUO, WAV,
    read_rsf3d, write_pts, write_rsf)


def main(ds=1.0, out_name='section_F8', dt=1e-4, nt=15001):
    DS, DT, NT = ds, dt, nt
    OUT = os.path.join(RP.PILOT_RESULTS, out_name)
    os.makedirs(OUT, exist_ok=True)
    sel = json.load(open(SEL))['escolha']
    alfa = json.load(open(CAL))['ancora']['alfa']
    base_xy = np.array(sel['base_xy_m'])
    s0, s1 = sel['s_range_m']
    az = np.radians(sel['az_deg'])
    u = np.array([np.cos(az), np.sin(az)])
    nz1, oz = sel['nz'], sel['oz_m']
    ns = int(round((s1 - s0) / DS)) + 1
    nz = int(round((nz1 - 1) / DS)) + 1

    base = os.path.join(DEV, sel['modelo'])
    vols = {k: read_rsf3d(os.path.join(base, 'model3d_%s.rsf' % k))
            for k in ('vel', 'vs', 'rho', 'id')}
    ox, oy, _ = vols['id'][1]
    idvol = vols['id'][0]

    ss = np.arange(ns) * DS
    xx = base_xy[0] + ss * u[0]
    yy = base_xy[1] + ss * u[1]
    ix = np.clip(np.round(xx - ox).astype(int), 0, idvol.shape[2] - 1)
    iy = np.clip(np.round(yy - oy).astype(int), 0, idvol.shape[1] - 1)
    kz = np.clip(np.round(np.arange(nz) * DS).astype(int), 0, nz1 - 1)

    sl = {k: vols[k][0][kz][:, iy, ix].T.copy() for k in vols}  # (ns, nz)
    ids = np.round(sl['id']).astype(int)
    ar = ids == 0

    # vacuum in the air (do NOT fill with rock as in the 2-D pilot)
    sl['vel'][ar] = 0.0
    sl['vs'][ar] = 0.0
    sl['rho'][ar] = RHO_AR

    # RELAXED stiffnesses (isotropy: c33=c11, c13=c11-2*c55)
    c11 = sl['rho'] * sl['vel'] ** 2
    c55 = sl['rho'] * sl['vs'] ** 2
    c13 = c11 - 2.0 * c55
    c33 = c11.copy()

    # tau grids (the 2-D pilot convention); air: tau_eps=tau_sigma (inert)
    qs = np.vectorize(lambda i: alfa * LITO_VS.get(i, LITO_VS[3]))(ids)
    qp = 2.0 * qs
    taus = TAUO * (1.0 + 2.0 / (qs - 1.0))
    taup = TAUO * (1.0 + 2.0 / (qp - 1.0))
    taus[ar] = TAUO
    taup[ar] = TAUO
    tauo = np.full_like(taus, TAUO)

    # section topography (1st rock per column)
    topo = np.array([oz + DS * np.nonzero(ids[j] > 0)[0][0] if
                     (ids[j] > 0).any() else np.nan for j in range(ns)])

    # ---- receivers: 6 projected stations + dense line -------------
    recs, meta = [], []
    for e in sel['estacoes']:
        recs.append((e['along_m'] - s0, e['z_secao_m']))
        meta.append(dict(tipo='estacao', **e))
    sdense = np.arange(np.ceil((s0 + 5)), np.floor(s1 - 5) + 1, REC_DS)
    for s in sdense:
        j = int(np.clip(round((s - s0) / DS), 0, ns - 1))
        z = float(topo[j] + sel['rec_depth_m'])
        recs.append((s - s0, z))
        meta.append(dict(tipo='densa', along_m=float(s), z_secao_m=z))

    # ---- source ---------------------------------------------------------
    src = sel['fonte']
    sou = [(0.0 - s0, src['z_m'])]

    # ---- STF -> 2-channel wavelet (channel 0 = sigma_zz, channel 1 = 0) ----
    stf = np.fromfile(WAV + '@', dtype='<f4')
    assert stf.size == NT_STF, 'STF: expected %d, found %d' % (NT_STF,
                                                                stf.size)
    if abs(DT - DT_STF) > 1e-12 or NT != NT_STF:
        t_stf = np.arange(NT_STF) * DT_STF
        stf = np.interp(np.arange(NT) * DT, t_stf, stf,
                        left=0.0, right=0.0).astype('<f4')
    # ewefd2d layout: ww=alloc3(ns,nc,nt), read nt*nc*ns => binary
    # with n1=ns(=1), n2=nc(=2), n3=nt; channel 1 (sigma_xx) zeroed
    wav = np.zeros((NT, 2, 1), dtype='<f4')
    wav[:, 0, 0] = stf
    binp = os.path.join(OUT, 'wav25d.rsf@')
    wav.tofile(binp)
    with open(os.path.join(OUT, 'wav25d.rsf'), 'w') as f:
        f.write('extract_section25d\n')
        f.write('in="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=1 d1=1 o1=0\n')
        f.write('n2=2 d2=1 o2=0\n')
        f.write('n3=%d d3=%g o3=0\n' % (NT, DT))

    # ---- write grids ------------------------------------------------
    kw = dict(d1=DS, d2=DS, o1=oz, o2=0.0)
    write_rsf(os.path.join(OUT, 'den.rsf'), sl['rho'], **kw)
    write_rsf(os.path.join(OUT, 'ccc.rsf'), [c11, c33, c55, c13], **kw)
    write_rsf(os.path.join(OUT, 'taup.rsf'), taup, **kw)
    write_rsf(os.path.join(OUT, 'taus.rsf'), taus, **kw)
    write_rsf(os.path.join(OUT, 'tauo.rsf'), tauo, **kw)
    write_rsf(os.path.join(OUT, 'vp.rsf'), sl['vel'], **kw)
    write_rsf(os.path.join(OUT, 'vs.rsf'), sl['vs'], **kw)
    write_rsf(os.path.join(OUT, 'id.rsf'), sl['id'], **kw)
    write_pts(os.path.join(OUT, 'sou.rsf'), sou)
    write_pts(os.path.join(OUT, 'rec.rsf'), recs)

    # ---- CFL (2nd order time / 8th order space; factor 1.35 as in 3D) ------
    vpmax = float(sl['vel'].max())
    dt_cfl = DS / (vpmax * np.sqrt(2.0)) / 1.35
    assert DT < dt_cfl, 'CFL: dt=%g >= %g' % (DT, dt_cfl)

    rock = ~ar
    par = dict(
        evento=sel['evento'], modelo=sel['modelo'],
        ns=ns, nz=nz, oz_m=oz, d_m=DS, s_range_m=[s0, s1],
        az_deg=sel['az_deg'], base_xy_m=sel['base_xy_m'],
        dt_s=DT, nt=NT, vpmax_ms=round(vpmax, 1),
        dt_cfl_s=round(dt_cfl, 8),
        rhomin=0.01, rho_ar=RHO_AR, f0_hz=F0, tauo_s=round(TAUO, 6),
        alfa=alfa,
        qs_lito={str(i): round(alfa * v, 2) for i, v in LITO_VS.items()},
        fonte=dict(x_grid_m=0.0 - s0, z_grid_m=src['z_m'],
                   charge_kg=src['charge_kg'], n_holes=src['n_holes'],
                   src_depth_m=src['src_depth_m']),
        n_rec=len(recs), n_estacoes=len(sel['estacoes']),
        rec_ds_m=REC_DS,
        frac_lito={str(i): round(float(np.mean(ids[rock] == i)), 3)
                   for i in LITO_VS},
        frac_ar=round(float(np.mean(ar)), 3),
        receptores=meta)
    with open(os.path.join(OUT, 'par.json'), 'w') as f:
        json.dump(par, f, indent=2, ensure_ascii=False)

    print('section %s: %d x %d (s=[%g,%g], oz=%g), air %.1f%%'
          % (sel['evento'], ns, nz, s0, s1, oz, 100 * par['frac_ar']))
    print('vpmax=%.0f m/s, dt=%g < dt_cfl=%.3g ✓' % (vpmax, DT, dt_cfl))
    print('receivers: %d (6 stations + %d dense every %g m)'
          % (len(recs), len(sdense), REC_DS))
    print('Qs per lithology:', par['qs_lito'])
    print('✓ grids in %s' % OUT)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', type=float, default=1.0)
    ap.add_argument('--out', default='section_F8')
    ap.add_argument('--dt', type=float, default=1e-4)
    ap.add_argument('--nt', type=int, default=15001)
    a = ap.parse_args()
    main(ds=a.ds, out_name=a.out, dt=a.dt, nt=a.nt)
