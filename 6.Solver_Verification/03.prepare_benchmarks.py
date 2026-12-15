#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
models of the solver benchmarks

Cases (--caso):
  lamb      flat L04 half-space; shallow vertical force (nominal 10 m, see
            Source); receivers at 2 m depth, 25-300 m along x, 100 m along
            y and 100 m on the diagonal (grid anisotropy).
            Reference: f-k (pyfk).
  lamb_fundo the same with the source at 87.5 m for EVERY dx (the same
            physical problem along the series of G).
  lamb_mzz  lamb with the PRODUCTION source (ssou=y, tzz only).
            Reference: f-k with Mzz.
  incl      the half-space rotated by THETA (30 degrees) about y: the
            surface becomes a staircase on the grid. Force normal to the
            surface; receivers at 2 m (normal), 25-100 m uphill, 50-100 m
            downhill and 100 m along strike. Reference: that of lamb,
            rotated to the frame of the slope.
  sls       L04 whole space without a surface, SLS with Q_S=12 at F0 and
            Q_P=2Q_S; vertical force; receivers at 25-300 m in x, 100-200
            m in z and 150 m on the diagonal. Reference: analytical Green
            function with the exact complex modulus (analytic_reference).
            The elastic run of the same model is the control.
  sls_mzz   the elastic sls with the PRODUCTION source: isolates the
            injection of Mzz from the free surface. Reference: z derivative
            of the Stokes Green function. Not part of --caso todos.
  camada    20 m of L03 over L01, Q_S = alpha*V_S with the global alpha;
            vertical force at 8 m; receivers as in lamb. Reference: f-k
            with the exact SLS (02.install_fk_reference.py), elastic and
            viscoelastic.

Source: bell of --nbell cells (default 2). With 0 or 1 the solver injects
content at the scale of the grid and misses the amplitude (1.2 to 3.7
times); with 2 or more, FD agrees with the exact superposition. The
reference is the EXACT superposition of the point sources at the nodes
actually injected (nos_fonte in benchmark_lib: trilinear spreading x
bell), each with the physical scale of a node (escala_no).

Placement: the grid origin is aligned so that the source falls on a node;
the depth of the source is the first node below the nominal depth with the
whole bell in rock (so the shallow source moves down on the coarse grids;
the effective value is in par_bench.json). Receivers at the physical
depth, or at the first point with the trilinear stencil in rock. The
reference uses the SAME positions: the benchmark measures the operator,
not the placement (see 8.Viscoelastic_Analysis/18.geometry_control.py).

Usage (container):
  0.Environment/run_madagascar.sh "python3 \
      6.Solver_Verification/03.prepare_benchmarks.py --caso lamb --dx 5"
  --estima only prints the expected cells and RAM.
Output: 6.Solver_Verification/RESULTS/runs/<case>_dx<dx>[_<label>]/
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

import benchmark_lib as B  # noqa: E402

CASOS = ('lamb', 'lamb_fundo', 'lamb_mzz', 'incl', 'sls', 'camada')
L01 = dict(vp=3348.0, vs=2038.0, rho=2920.0)
L03 = dict(vp=2682.0, vs=1745.0, rho=3460.0)
NT = 4501            # 0.45 s: the Rayleigh wave reaches 300 m at ~0.35 s
PROF_FONTE = 10.0
PROF_FONTE_FUNDO = 87.5
SEP_FK = 5.0         # m: minimum vertical node-receiver separation (f-k is
                     # ~100x slower with 1 m)
PROF_REC = 2.0
THETA = 30.0
H_CAMADA = 20.0
PROF_FONTE_CAMADA = 8.0
MARGEM = 80.0        # m between the outermost receiver/source and the edge
FUNDO = 150.0        # m below the surface
ALFA_PUB = os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')


def no_abaixo(d, dx):
    """first node (at (k+1/2) dx from the face) with depth >= d."""
    k = max(0, int(np.ceil(d / dx - 0.5 - 1e-9)))
    return (k + 0.5) * dx


def alinhado(a, dx):
    """lower edge aligned with the grid that has a node at 0."""
    return -np.ceil(a / dx - 1e-9) * dx


def soma_sino(nbell):
    if nbell == 0:
        return 1.0
    i = np.arange(-nbell, nbell + 1)
    s = 2.0 / nbell ** 2
    g = np.exp(-i ** 2 * s)
    return float(g.sum() ** 3)


def prof_segura(d, dx):
    """depth below the flat face with the whole stencil in rock (nodes at
    (k+1/2) dx from the face)."""
    return max(d, 0.5 * dx)


def receptores_planos(prof):
    xs = [25.0, 50.0, 100.0, 200.0, 300.0]
    r = [(x, 0.0) for x in xs] + [(0.0, 100.0)]
    r.append((100.0 / np.sqrt(2.0), 100.0 / np.sqrt(2.0)))
    return np.array([(x, y, prof) for x, y in r])


def monta(caso, dx, nbell, rotulo, estima, margem, fundo, qs_sls,
          esponja_m=None):
    nome = '%s_dx%g' % (caso, dx) + ('_%s' % rotulo if rotulo else '')
    run = os.path.join(B.RUNS, nome)
    nb = B.NB if esponja_m is None else max(B.NB, int(np.ceil(esponja_m / dx)))
    par = dict(caso=caso, dx_m=dx, nt=NT, dt_s=B.DT, nb=nb,
               nbell=nbell, ricker_hz=B.RICKER_F, ricker_t0_s=B.RICKER_T0,
               margem_m=margem, fundo_m=fundo,
               G_40hz_L04=B.L04['vs'] / (40.0 * dx))
    forca = (1.0, 0.0, 0.0)       # (z, x, y) of the injected force
    ssou = False
    visco = False
    q_s = None
    ar = max(2 * dx, 6.0)

    if caso in ('lamb', 'lamb_fundo', 'lamb_mzz', 'camada'):
        dfonte = {'camada': PROF_FONTE_CAMADA,
                  'lamb_fundo': PROF_FONTE_FUNDO}.get(caso, PROF_FONTE)
        zr = prof_segura(PROF_REC, dx)
        # whole bell in rock: top node at >= dx/2 from the face
        zs = no_abaixo(max(dfonte, (nbell + 0.5) * dx,
                           zr + SEP_FK + nbell * dx), dx)
        if caso == 'camada' and H_CAMADA < 2 * dx:
            print('WARNING %s: layer of %g m with dx=%g (less than 2 cells)'
                  % (nome, H_CAMADA, dx))
        fonte = np.array([0.0, 0.0, zs])
        recs = receptores_planos(zr)
        x0 = alinhado(margem, dx)
        g = B.Grade(dx, x0, 300.0 + margem, x0, 100.0 + margem,
                    -ar, fundo + zs, zface=0.0)
        Y, X, Z = g.malha()
        rocha = Z > 0.0
        if caso == 'camada':
            alfa = json.load(open(ALFA_PUB))['ancora']['alfa']
            q_s = dict(L03=alfa * L03['vs'], L01=alfa * L01['vs'])

            def props(Y, X, Z):
                topo = Z < H_CAMADA
                return {k: np.where(topo, L03[k], L01[k])
                        for k in ('vp', 'vs', 'rho')}
            par.update(h_camada_m=H_CAMADA, alfa=alfa, qs=q_s,
                       camadas=dict(topo=L03, base=L01))
        else:
            props = B.L04
        if caso == 'lamb_mzz':
            ssou = True
        par.update(fonte_m=fonte.tolist(), receptores_m=recs.tolist(),
                   prof_fonte_nominal_m=dfonte, prof_rec_nominal_m=PROF_REC)

    elif caso == 'incl':
        th = np.radians(THETA)
        n = np.array([np.sin(th), 0.0, np.cos(th)])   # normal into the rock
        t1 = np.array([np.cos(th), 0.0, -np.sin(th)])  # uphill
        t2 = np.array([0.0, 1.0, 0.0])
        ss = [25.0, 50.0, 100.0, -50.0, -100.0]
        ext = 100.0 * np.cos(th) + margem
        zmin = -(100.0 + margem) * np.sin(th) - ar
        x0, z0 = alinhado(ext, dx), alinhado(-zmin, dx)
        y0 = alinhado(margem, dx)
        orig = (x0, y0, z0)

        def em_rocha(P):
            return bool(np.all(P[:, 0] * n[0] + P[:, 2] * n[2] > 1e-6))

        # minimum (normal) depth with the whole stencil in rock; the source is
        # off the nodes (trilinear spreading, included in the reference)
        hr = PROF_REC
        while not all(em_rocha(B.nos_fonte(s * t1 + hr * n, orig, dx, 0)[0])
                      for s in ss) or not em_rocha(
                B.nos_fonte(100.0 * t2 + hr * n, orig, dx, 0)[0]):
            hr += 0.25
        hs = PROF_FONTE
        while True:
            Pn = B.nos_fonte(hs * n, orig, dx, nbell)[0]
            if em_rocha(Pn) and (Pn @ n).min() >= hr + SEP_FK:
                break
            hs += 0.25
        fonte = hs * n
        recs = [s * t1 + hr * n for s in ss] + [100.0 * t2 + hr * n]
        recs = np.array(recs)
        zmax = (100.0 + margem) * np.sin(th) + fundo + hs
        g = B.Grade(dx, x0, ext, y0, 100.0 + margem, z0, zmax)
        Y, X, Z = g.malha()
        rocha = (X * n[0] + Z * n[2]) > 0.0
        props = B.L04
        forca = (n[2], n[0], 0.0)
        par.update(theta_graus=THETA, normal=n.tolist(), t1=t1.tolist(),
                   t2=t2.tolist(), fonte_m=fonte.tolist(),
                   receptores_m=recs.tolist(),
                   offsets_m=ss + [100.0], azimute_rec=['t1'] * 5 + ['t2'],
                   prof_normal_fonte_m=hs, prof_normal_rec_m=hr)

    elif caso in ('sls', 'sls_mzz'):
        fonte = np.array([0.0, 0.0, 0.0])
        rr = [(x, 0.0, 0.0) for x in (25.0, 50.0, 100.0, 200.0, 300.0)]
        rr += [(0.0, 0.0, 100.0), (0.0, 0.0, 200.0),
               (150.0 / np.sqrt(2), 0.0, 150.0 / np.sqrt(2))]
        recs = np.array(rr)
        a0 = alinhado(margem, dx)
        g = B.Grade(dx, a0, 300.0 + margem, a0, margem, a0,
                    200.0 + margem)
        Y, X, Z = g.malha()
        rocha = np.ones(X.shape, bool)
        props = B.L04
        par.update(fonte_m=fonte.tolist(), receptores_m=recs.tolist())
        if caso == 'sls_mzz':
            ssou = True
            par.update(caso='sls', mzz=True)
        else:
            visco = True
            q_s = qs_sls
            par.update(qs=q_s, qp=2 * q_s, f0_hz=B.F0)

    P_nos = B.nos_fonte(fonte, (g.ox, g.oy, g.oz), dx, nbell)[0]
    dmin = np.array([np.linalg.norm(P_nos - r, axis=1).min() for r in recs])
    manter = dmin >= 2.0 * dx
    if not manter.all():
        par['receptores_excluidos_m'] = recs[~manter].tolist()
        recs = recs[manter]
        par['receptores_m'] = recs.tolist()
        for k in ('offsets_m', 'azimute_rec'):
            if k in par:
                par[k] = [v for v, m in zip(par[k], manter) if m]
        print('  %s: %d receiver(s) less than 2 dx from a source node, '
              'fora' % (nome, (~manter).sum()))
    g.nb = nb
    mc = g.mcel
    ram = 0.3 + mc * (0.20 if (visco or caso == 'camada') else 0.13)
    par.update(nz=g.nz, nx=g.nx, ny=g.ny, mcel_com_borda=round(mc, 2),
               ram_prevista_gb=round(ram, 1), forca_zxy=list(forca),
               ssou=ssou, visco=bool(visco or caso == 'camada'),
               soma_sino=soma_sino(nbell),
               origem_m=[float(g.ox), float(g.oy), float(g.oz)],
               escala_no=B.escala_no(dx, ssou))
    # physical scale of the source (see benchmark_lib): force = ww*1e6*dx^3*sum
    # (N); ssou: M_zz = -ww*1e9*dx^3*sum (N m)
    if ssou:
        par['escala_fonte'] = -1e9 * dx ** 3 * par['soma_sino']
        par['unid_fonte'] = 'N m (Mzz per unit of wavelet)'
    else:
        par['escala_fonte'] = 1e6 * dx ** 3 * par['soma_sino']
        par['unid_fonte'] = 'N (force per unit of wavelet)'
    print('%-22s %4d x %4d x %4d  (%6.2f Mc with boundary, RAM ~%.1f GB)'
          % (nome, g.nx, g.ny, g.nz, mc, ram))
    if estima:
        return
    os.makedirs(run, exist_ok=True)
    if caso == 'camada':
        # tau per layer (Q_S = alpha V_S); escreve_modelo has a single Q
        B.escreve_modelo(run, g, rocha, props)
        tso = 1.0 / (2.0 * np.pi * B.F0)
        topo = Z < H_CAMADA
        tes = np.full(X.shape, tso)
        tep = np.full(X.shape, tso)
        for msk, q in ((topo & rocha, q_s['L03']), (~topo & rocha,
                                                   q_s['L01'])):
            tes[msk] = B.tau_sls(q)[0]
            tep[msk] = B.tau_sls(2.0 * q)[0]
        ax = g.eixos()
        B.write_rsf(run, 'taus', tes, ax)
        B.write_rsf(run, 'taup', tep, ax)
        B.write_rsf(run, 'tauo', np.full(X.shape, tso), ax)
    else:
        B.escreve_modelo(run, g, rocha, props, visco=visco, q_s=q_s)
    B.escreve_geometria(run, fonte, recs, NT, forca=forca)
    B.salva_par(run, **par)
    print('  -> %s' % run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--caso', required=True,
                    choices=CASOS + ('todos', 'sls_mzz'))
    ap.add_argument('--dx', default='1,2,5,10,25',
                    help='list of grid spacings (m)')
    ap.add_argument('--nbell', type=int, default=2,
                    help='source bell in cells (>= 2; see docstring)')
    ap.add_argument('--margem', type=float, default=MARGEM)
    ap.add_argument('--fundo', type=float, default=FUNDO)
    ap.add_argument('--qs', type=float, default=B.QS,
                    help='Q_S of the sls case (at F0)')
    ap.add_argument('--esponja-m', type=float, default=None,
                    help='minimum thickness of the absorbing boundary in m '
                         '(nb = max(30, esponja/dx)); omitted = 30 cells')
    ap.add_argument('--rotulo', default='')
    ap.add_argument('--estima', action='store_true')
    a = ap.parse_args()
    casos = CASOS if a.caso == 'todos' else (a.caso,)
    for caso in casos:
        nb = a.nbell
        for dx in [float(v) for v in a.dx.split(',')]:
            monta(caso, dx, nb, a.rotulo, a.estima, a.margem, a.fundo,
                  a.qs, a.esponja_m)


if __name__ == '__main__':
    main()
