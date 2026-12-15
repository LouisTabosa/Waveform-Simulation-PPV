#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
independent reference solutions of the benchmarks

For each prepared run (RESULTS/runs/<name>) writes
RESULTS/refs/<name>.npz with the reference displacement (m) at the
receivers, in the physical scale of the source of the solver
(par_bench.json: escala_no), per unit of wavelet:
  t (s), u_<variant> (nt, nrec, 3) in the frame of the solver (z, x, y),
  z down.
Variants: 'elast' (always) and 'visco' (cases sls and camada).

The FD source is not a point: it is the trilinear spreading convolved with
the bell (nos_fonte in benchmark_lib). The reference is the EXACT
superposition of the point sources at those nodes (superpoe_plano; for
sls, the sum of the analytical Green functions).

Origin of the references:
  lamb, lamb_mzz, incl, camada -> pyfk (Zhu & Rivera 2002), half-space or
      layer over half-space; the viscoelastic camada uses the copy with
      the exact SLS (02.install_fk_reference.py). incl: the flat
      half-space in the frame of the slope, rotated back to the grid;
  sls, sls_mzz -> analytic_reference.stokes (whole space).

Conventions of pyfk, calibrated against the whole-space analytical
solution (--calibra): z component UP; vertical force = srcType 'sf' with
dip 90; the 7-component 'dc' only accepts the DEVIATORIC part of the
tensor, so Mzz = 1 is built as diag(-1/3, -1/3, 2/3) in 'dc' plus 1/3 of
an explosion ('ep'); unit factors to m/N and m/(N m): FATOR_SF and
FATOR_DC.

Usage (host, environment with pyfk; see 0.Environment):
  python3 6.Solver_Verification/05.compute_references.py --todos
  ... --calibra             checks the conventions of pyfk
  ... --converge lamb_dx5   convergence of the wavenumber integral
The Mzz cases are written with --saida 6.Solver_Verification/RESULTS/refs_mzz
"""
import argparse
import json
import os
import sys

import multiprocessing as mp

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

import benchmark_lib as B  # noqa: E402
from analytic_reference import stokes  # noqa: E402

DT_REF = 5e-4
NPT = 2048           # 1.024 s
Q_ELAST = 1e6
FATOR_SF = 0.5       # m/N per unit of pyfk (force)
FATOR_DC = 50.0      # m/(N m) per unit of pyfk (tensor)
PARAM_FK = dict(dk=0.1, kmax=50.0, pmax=1.0)   # see --converge
LOTE_DIST = 4        # distances per call (cost ~ sum, grows with d)
N_PROC = int(os.environ.get('BENCH_NPROC', os.cpu_count() or 1))


def _pyfk(sls=False):
    """always the copy with SLS: with Q > 0 the kernel is the original one,
    and the calibration below validates the copy against the analytical
    solution."""
    d = os.path.join(RP.SOLVER, '_pyfk_sls')
    if d not in sys.path:
        sys.path.insert(0, d)
    import pyfk
    assert '_pyfk_sls' in pyfk.__file__, pyfk.__file__
    return pyfk


def modelo_fk(camadas):
    """camadas: list (thickness_m, dict vp/vs/rho, qs or None or -Q0)."""
    linhas = []
    for h, p, qs in camadas:
        q = Q_ELAST if qs is None else qs
        linhas.append([h / 1e3, p['vs'] / 1e3, p['vp'] / 1e3,
                       p['rho'] / 1e3, q, 2.0 * q])
    return np.array(linhas)


def fk(mod, sdep_m, rdep_m, dists_m, tipo, sls=False, param=None,
       f0=B.F0):
    """(nt_ref, nrec, 2): [u_z down, u_radial] in m per unit of source (N or
    N m), STF = Ricker wavelet of the solver, at t = k*DT_REF."""
    if sls and tipo != 'forca':
        raise ValueError('SLS with forces only: the source coefficients of '
                         'dc/ep use a real mu (02.install_fk_reference.py)')
    pyfk = _pyfk(sls)
    from obspy import Trace
    if sls:
        from pyfk.gf.waveform_integration import set_sls_f0
        set_sls_f0(f0)
    param = dict(PARAM_FK, **(param or {}))
    nt = NPT
    stf = Trace(data=B.ricker(nt, DT_REF))
    stf.stats.delta = DT_REF
    if tipo == 'forca':
        partes = [('sf', [1.0, 0.0, 90.0], FATOR_SF)]
    else:   # Mzz = 1 N m
        partes = [('dc', [1.0, -1 / 3., 0, 0, -1 / 3., 0, 2 / 3.],
                   FATOR_DC),
                  ('ep', [1.0], FATOR_DC / 3.0)]
    t = np.arange(nt) * DT_REF
    out = np.zeros((nt, len(dists_m), 2))
    for st_tipo, mec, fator in partes:
        src = pyfk.SourceModel(sdep=sdep_m / 1e3, srcType=st_tipo,
                               source_mechanism=mec)
        cfg = pyfk.Config(model=pyfk.SeisModel(model=mod), source=src,
                          receiver_distance=[d / 1e3 for d in dists_m],
                          npt=NPT, dt=DT_REF, rdep=rdep_m / 1e3,
                          samples_before_first_arrival=50, **param)
        sy = pyfk.calculate_sync(pyfk.calculate_gf(cfg), cfg, 0, stf)
        for k, st in enumerate(sy):
            for c, sinal in ((0, -1.0), (1, 1.0)):
                tr = st[c]
                tt = tr.stats.sac.b + np.arange(tr.stats.npts) * DT_REF
                out[:, k, c] += sinal * fator * np.interp(
                    t, tt, tr.data, left=0.0, right=0.0)
    return t, out


def _fk_tarefa(a):
    mod, sdep, rdep, dists, tipo, sls, param = a
    return fk(mod, sdep, rdep, dists, tipo, sls=sls, param=param)


def superpoe_plano(mod, Q, w, R, tipo, sls=False, param=None):
    """Exact superposition, in a flat half-space (or layers), of sources
    axisymmetric about the normal (normal force or Mzz) at the nodes Q
    (n, 3) = (q1, q2, depth) with weights w; receivers R (nr, 3), all at
    the same depth. One f-k call per node depth, with all the horizontal
    node-receiver distances. Returns (t, u (nt, nr, 3) in the frame
    (q1, q2, q3 = depth))."""
    rdep = float(R[0, 2])
    assert np.allclose(R[:, 2], rdep)
    prof = np.round(Q[:, 2], 6)
    grupos, tarefas = [], []
    for d in np.unique(prof):
        sel = prof == d
        Qd, wd = Q[sel], w[sel]
        dh = R[None, :, :2] - Qd[:, None, :2]           # (nn, nr, 2)
        chave = np.round(np.maximum(np.hypot(dh[..., 0], dh[..., 1]),
                                    0.5), 3)
        unicas = np.unique(chave)
        sdep = d + 0.01 if abs(d - rdep) < 0.005 else d
        grupos.append((Qd, wd, dh, chave, unicas))
        for i in range(0, len(unicas), LOTE_DIST):
            tarefas.append((len(grupos) - 1, i, (mod, sdep, rdep,
                            list(unicas[i:i + LOTE_DIST]), tipo, sls,
                            param)))
    # the cost grows with distance: the longest first, one by one
    ordem = sorted(range(len(tarefas)), key=lambda j: -max(tarefas[j][2][3]))
    with mp.get_context('fork').Pool(N_PROC) as pool:
        res = dict(zip(ordem, pool.imap(
            _fk_tarefa, [tarefas[j][2] for j in ordem], chunksize=1)))
    gfs = [np.zeros((NPT, len(g[4]), 2)) for g in grupos]
    for j, (ig, i, _) in enumerate(tarefas):
        t, uzr = res[j]
        gfs[ig][:, i:i + uzr.shape[1]] = uzr
    u = np.zeros((NPT, len(R), 3))
    for (Qd, wd, dh, chave, unicas), uzr in zip(grupos, gfs):
        idx = np.searchsorted(unicas, chave)            # (nn, nr)
        h = np.hypot(dh[..., 0], dh[..., 1])
        cs = np.where(h[..., None] > 1e-9,
                      dh / np.maximum(h, 1e-9)[..., None], 0.0)
        for i in range(len(Qd)):
            g = uzr[:, idx[i]]                          # (nt, nr, 2)
            u[:, :, 0] += wd[i] * g[:, :, 1] * cs[i, :, 0]
            u[:, :, 1] += wd[i] * g[:, :, 1] * cs[i, :, 1]
            u[:, :, 2] += wd[i] * g[:, :, 0]
    return t, u


def ref_de(nome, param=None):
    run = os.path.join(B.RUNS, nome)
    par = B.le_par(run)
    caso = par['caso']
    dx = par['dx_m']
    esc = par['escala_no']
    recs = np.array(par['receptores_m'])
    fonte = np.array(par['fonte_m'])
    P, w = B.nos_fonte(fonte, par['origem_m'], dx, par['nbell'])
    saida = dict(n_nos=len(w))
    if caso in ('lamb', 'lamb_fundo', 'lamb_mzz', 'camada'):
        tipo = 'dc' if caso == 'lamb_mzz' else 'forca'
        if caso == 'camada':
            h = par['h_camada_m']
            top, bas = par['camadas']['topo'], par['camadas']['base']
            q = par['qs']
            variantes = {
                'elast': (modelo_fk([(h, top, None), (0.0, bas, None)]),
                          False),
                'visco': (modelo_fk([(h, top, -q['L03']),
                                     (0.0, bas, -q['L01'])]), True)}
        else:
            # half-space: two equal layers (pyfk requires an interface)
            variantes = {'elast': (modelo_fk([(1000.0, B.L04, None),
                                              (0.0, B.L04, None)]),
                                   False)}
        for v, (mod, sls) in variantes.items():
            t, u = superpoe_plano(mod, P, w, recs, tipo, sls=sls,
                                  param=param)
            saida['u_' + v] = u[:, :, [2, 0, 1]] * esc
    elif caso == 'incl':
        n, t1, t2 = (np.array(par[k]) for k in ('normal', 't1', 't2'))
        E = np.stack([t1, t2, n])                       # rows: q1 q2 q3
        mod = modelo_fk([(1000.0, B.L04, None), (0.0, B.L04, None)])
        t, uq = superpoe_plano(mod, P @ E.T, w, recs @ E.T, 'forca',
                               param=param)
        u = uq @ E                                      # (nt, nr, 3) xyz
        saida['u_elast'] = u[:, :, [2, 0, 1]] * esc
    elif caso == 'sls' and par.get('mzz'):
        # Mzz = 1 N m in a whole space (case sls_mzz): -dG_iz/dz by centred
        # difference, as in calibra()
        t = np.arange(NPT) * DT_REF
        f = B.ricker(NPT, DT_REF)
        h = 0.05
        ez = np.array([0.0, 0.0, h])
        u = np.zeros((NPT, len(recs), 3))
        for p_, wi in zip(P, w):
            up, um = (stokes(f, DT_REF, (0, 0, 1), recs - p_ + s * ez,
                             B.L04['vp'], B.L04['vs'], B.L04['rho'])
                      for s in (1.0, -1.0))
            u += wi * (-(up - um) / (2 * h))
        saida['u_elast'] = u[:, :, [2, 0, 1]] * esc
    elif caso == 'sls':
        t = np.arange(NPT) * DT_REF
        f = B.ricker(NPT, DT_REF)
        fz, fx, fy = par['forca_zxy']
        for v, q in (('elast', None), ('visco', par['qs'])):
            u = np.zeros((NPT, len(recs), 3))
            for p_, wi in zip(P, w):
                u += wi * stokes(f, DT_REF, (fx, fy, fz), recs - p_,
                                 B.L04['vp'], B.L04['vs'], B.L04['rho'],
                                 qs=q, f0=par['f0_hz'])
            saida['u_' + v] = u[:, :, [2, 0, 1]] * esc
    else:
        raise ValueError(caso)
    saida['t'] = t
    return saida


def grava(nome, param=None, saida=None):
    saida = saida or B.REFS
    os.makedirs(saida, exist_ok=True)
    s = ref_de(nome, param=param)
    if param:
        s['param_fk'] = np.array(json.dumps(dict(PARAM_FK, **param)))
    np.savez(os.path.join(saida, nome + '.npz'), **s)
    print('%s: %s (%d source nodes)'
          % (nome, ', '.join(k for k in s if k.startswith('u_')),
             s['n_nos']))


def calibra():
    """Gate of the pyfk conventions against the analytical solution (whole
    space with the source at 1 km: surface reflections outside the
    window)."""
    mod = modelo_fk([(3000.0, B.L04, None), (0.0, B.L04, None)])
    janela = np.arange(NPT) * DT_REF < 0.6
    h = 0.05
    res = []
    for x, z in ((400.0, 300.0), (300.0, 150.0), (150.0, 200.0)):
        for tipo in ('forca', 'dc'):
            _, u = fk(mod, 1000.0, 1000.0 + z, [x], tipo)
            f = B.ricker(NPT, DT_REF)
            if tipo == 'forca':
                ref = stokes(f, DT_REF, (0, 0, 1), np.array([[x, 0, z]]),
                             B.L04['vp'], B.L04['vs'], B.L04['rho'])
            else:
                up = stokes(f, DT_REF, (0, 0, 1),
                            np.array([[x, 0, z + h]]), B.L04['vp'],
                            B.L04['vs'], B.L04['rho'])
                um = stokes(f, DT_REF, (0, 0, 1),
                            np.array([[x, 0, z - h]]), B.L04['vp'],
                            B.L04['vs'], B.L04['rho'])
                ref = -(up - um) / (2 * h)
            for c, ic in (('z', 2), ('r', 0)):
                a, b = u[janela, 0, 0 if c == 'z' else 1], ref[janela, 0, ic]
                cc = float(np.dot(a, b) / np.linalg.norm(a) /
                           np.linalg.norm(b))
                rp = float(np.abs(a).max() / np.abs(b).max())
                res.append((tipo, x, z, c, cc, rp))
                print('%-5s x=%4g z=%4g %s: corr %.5f  peak fk/analyt %.4f'
                      % (tipo, x, z, c, cc, rp))
    # SLS copy of pyfk against the analytical Green function with the exact
    # modulus
    mod_q = modelo_fk([(3000.0, B.L04, -B.QS), (0.0, B.L04, -B.QS)])
    for x, z in ((300.0, 150.0), (100.0, 50.0)):
        _, u = fk(mod_q, 1000.0, 1000.0 + z, [x], 'forca', sls=True)
        ref = stokes(B.ricker(NPT, DT_REF), DT_REF, (0, 0, 1),
                     np.array([[x, 0, z]]), B.L04['vp'], B.L04['vs'],
                     B.L04['rho'], qs=B.QS, f0=B.F0)
        for c, ic in (('z', 2), ('r', 0)):
            a, b = u[janela, 0, 0 if c == 'z' else 1], ref[janela, 0, ic]
            cc = float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
            rp = float(np.abs(a).max() / np.abs(b).max())
            res.append(('sls', x, z, c, cc, rp))
            print('sls   x=%4g z=%4g %s: corr %.5f  peak fk/analyt %.4f'
                  % (x, z, c, cc, rp))
    ok = all(r[4] > 0.995 and abs(r[5] - 1) < 0.02 for r in res)
    print('CALIBRATION %s' % ('OK' if ok else 'FAILED'))
    return ok


def converge(nome):
    """Sensitivity of the reference to the parameters of the k integral."""
    base = ref_de(nome)
    for p in (dict(dk=0.2, kmax=20.0), dict(dk=0.1, kmax=100.0),
              dict(dk=0.05, kmax=100.0)):
        alt = ref_de(nome, param=p)
        for k in base:
            if not k.startswith('u_'):
                continue
            a, b = base[k], alt[k]
            d = (np.linalg.norm(a - b, axis=0) /
                 np.linalg.norm(b, axis=0).clip(1e-30))
            print('%s %s vs %s: rel. dif. max %.2e (median %.2e)'
                  % (nome, k, p, d.max(), np.median(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', default=[])
    ap.add_argument('--todos', action='store_true')
    ap.add_argument('--calibra', action='store_true')
    ap.add_argument('--converge', default=None)
    ap.add_argument('--dk', type=float, default=None,
                    help='dk of the f-k integral (default: PARAM_FK); '
                         '0.1 does not converge at 26 m from the source')
    ap.add_argument('--saida', default=None,
                    help='directory of the references (default: refs/)')
    a = ap.parse_args()
    if a.calibra:
        sys.exit(0 if calibra() else 1)
    if a.converge:
        converge(a.converge)
        return
    nomes = list(a.run)
    if a.todos:
        nomes += sorted(n for n in os.listdir(B.RUNS)
                        if os.path.exists(os.path.join(B.RUNS, n,
                                                       'par_bench.json')))
    param = dict(dk=a.dk) if a.dk is not None else None
    for n in nomes:
        grava(n, param=param, saida=a.saida)


if __name__ == '__main__':
    main()
