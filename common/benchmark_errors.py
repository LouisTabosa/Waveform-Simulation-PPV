#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 6.Solver_Verification/06.benchmark_errors.py (errors of the
solver against the reference solutions).

The method is documented in that script.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt

import benchmark_lib as B  # noqa: E402

DT_REF = 5e-4
VARIANTE = {'vm0': 'u_elast', 'vm1': 'u_elast',
            'visco_vm0': 'u_visco', 'visco_vm1': 'u_visco'}
LIMIAR = 0.10
ENERGIA_MIN = 0.90   # fraction of the energy of the reference inside the window
FOLGA_S = 0.06       # half width of the 15-Hz Ricker wavelet (start of the pulse)
RAMPA_S = 0.02


JANELA = '--janela' in sys.argv
ABC_TOL = 0.05       # relative (rms) difference tolerated between margins


def controle_abc(nome, tag, u_fd, n):
    """if <name>_m<M> (larger margin) or <name>_e<E> (thicker absorbing
    boundary) exists, the same run with a more distant edge, returns per
    receiver the relative rms difference between the two FD results (the
    effect of the absorbing boundary); None without a control."""
    alts = sorted(d for d in os.listdir(B.RUNS)
                  if (d.startswith(nome + '_m') or d.startswith(nome + '_e'))
                  and
                  os.path.exists(os.path.join(B.RUNS, d, 'dat_%s.json' % tag)))
    if not alts:
        return None
    run2 = os.path.join(B.RUNS, alts[-1])
    par2 = B.le_par(run2)
    u2 = fd_em_m(run2, tag, len(par2['receptores_m']))
    m = min(n, len(u2))
    fs = 1.0 / DT_REF
    out = []
    for k in range(u_fd.shape[1]):
        a = np.stack([B.banda(u_fd[:m, k, c], fs) for c in range(3)])
        b = np.stack([B.banda(u2[:m, k, c], fs) for c in range(3)])
        out.append(float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-60)))
    return dict(controle=alts[-1], dif=out)


def t_borda(par, k):
    """earliest arrival of a reflection at the non-free faces of the grid (P
    wave, source mirrored at the face, where the boundary starts)."""
    o = np.array(par['origem_m'], float)
    n = np.array([par['nx'], par['ny'], par['nz']])
    fim = o + (n - 1) * par['dx_m']
    fonte = np.array(par['fonte_m'], float)
    rec = np.array(par['receptores_m'][k], float)
    livre_topo = par['caso'] != 'sls'
    ts = []
    for eixo in range(3):
        for lado, face in ((0, o[eixo]), (1, fim[eixo])):
            if eixo == 2 and lado == 0 and livre_topo and par['caso'] != 'incl':
                continue
            esp = fonte.copy()
            esp[eixo] = 2 * face - fonte[eixo]
            ts.append(np.linalg.norm(rec - esp) / B.L04['vp'])
    if par['caso'] == 'incl':
        # the upper face of the grid is in air; the air corner above the slope
        # does not reflect (vacuum), but the downhill x face does
        pass
    return B.RICKER_T0 + min(ts) - FOLGA_S


def janela(nt, t_fim):
    w = np.ones(nt)
    t = np.arange(nt) * DT_REF
    if not np.isfinite(t_fim):
        return w
    w[t > t_fim] = 0.0
    r = (t > t_fim - RAMPA_S) & (t <= t_fim)
    w[r] = 0.5 * (1 + np.cos(np.pi * (t[r] - (t_fim - RAMPA_S)) / RAMPA_S))
    return w


def fd_em_m(run, tag, nr):
    d = B.read_rsf(os.path.join(run, 'dat_%s.rsf' % tag))  # (nt, 3, nr)
    d = d.reshape(d.shape[0], 3, nr).astype(float) * 1e3
    b, a = butter(8, 0.8 * (0.5 / DT_REF) / (0.5 / B.DT))
    d = filtfilt(b, a, d, axis=0)
    j = int(round(DT_REF / B.DT))
    return np.transpose(d[::j], (0, 2, 1))          # (nt', nr, 3) z,x,y


def eixos(par, k):
    """two unit vectors (x, y, z) of the analysed components."""
    rec = np.array(par['receptores_m'][k])
    fonte = np.array(par['fonte_m'])
    if par['caso'] == 'incl':
        n = np.array(par['normal'])
        er = (np.array(par['t2']) if par['azimute_rec'][k] == 't2'
              else np.sign(par['offsets_m'][k]) * np.array(par['t1']))
        return (('normal', n), ('radial', er))
    if par['caso'] == 'sls':
        return (('z', np.array([0, 0, 1.0])), ('x', np.array([1.0, 0, 0])))
    d = rec[:2] - fonte[:2]
    h = np.hypot(*d)
    er = np.array([d[0] / h, d[1] / h, 0.0])
    return (('vertical', np.array([0, 0, 1.0])), ('radial', er))


def proj(u, v):
    """u (nt, 3) in z,x,y; v in x,y,z."""
    return u[:, 1] * v[0] + u[:, 2] * v[1] + u[:, 0] * v[2]


def analisa(nome, tag):
    run = os.path.join(B.RUNS, nome)
    par = B.le_par(run)
    nr = len(par['receptores_m'])
    ref = np.load(os.path.join(B.REFS, nome + '.npz'))
    u_ref = ref[VARIANTE[tag]]
    u_fd = fd_em_m(run, tag, nr)
    n = min(len(u_fd), len(u_ref))
    fs = 1.0 / DT_REF
    abc = controle_abc(nome, tag, u_fd, n)
    linhas, fora = [], []
    for k in range(nr):
        tb = t_borda(par, k) if JANELA else np.inf
        w = janela(n, tb)
        comps = []
        for c, v in eixos(par, k):
            r_ = B.banda(proj(u_ref[:n, k], v), fs)
            e_in = float(np.sum((r_ * w) ** 2) / (np.sum(r_ ** 2) + 1e-60))
            comps.append((c, B.banda(proj(u_fd[:n, k], v), fs) * w,
                          r_ * w, e_in))
        pico = max(np.abs(r).max() for _, _, r, _ in comps)
        rec = np.array(par['receptores_m'][k])
        dist = float(np.linalg.norm(rec - np.array(par['fonte_m'])))
        for c, s, r, e_in in comps:
            if np.abs(r).max() < LIMIAR * pico:
                continue
            if e_in < ENERGIA_MIN:
                fora.append(dict(rec=k, comp=c, dist_m=round(dist, 1),
                                 energia_na_janela=round(e_in, 3),
                                 t_borda_s=round(tb, 3)))
                continue
            dif_abc = abc['dif'][k] if abc else None
            if dif_abc is not None and dif_abc > ABC_TOL:
                fora.append(dict(rec=k, comp=c, dist_m=round(dist, 1),
                                 dif_abc=round(dif_abc, 3)))
                continue
            m = B.misfits(s, r)
            m.update(rec=k, comp=c, dist_m=round(dist, 1), dif_abc=dif_abc,
                     lag_ms=m.pop('lag') * DT_REF * 1e3,
                     t_borda_s=round(tb, 3), energia_na_janela=round(e_in, 3))
            linhas.append(m)
    if not linhas:
        return dict(run=nome, caso=par['caso'], tag=tag, dx_m=par['dx_m'],
                    G=par['G_40hz_L04'], nbell=par['nbell'], tracos=[],
                    fora_da_janela=fora, n_tracos=0)
    em = np.array([abs(x['em']) for x in linhas])
    pm = np.array([abs(x['pm']) for x in linhas])
    rp = np.array([abs(x['razao_pico'] - 1) for x in linhas])
    return dict(run=nome, caso=par['caso'], tag=tag, dx_m=par['dx_m'],
                G=par['G_40hz_L04'], nbell=par['nbell'],
                em_med=float(np.median(em)), em_max=float(em.max()),
                pm_med=float(np.median(pm)), pm_max=float(pm.max()),
                pico_med=float(np.median(rp)), pico_max=float(rp.max()),
                corr_min=float(min(x['corr0'] for x in linhas)),
                n_tracos=len(linhas), tracos=linhas, fora_da_janela=fora,
                controle_abc=abc['controle'] if abc else None)


# example trace for the figure of the article: viscoelastic layer under the
# traction-free surface, vertical component, at the receiver of median phase
# error, at dx 2 and dx 5 (same receiver)
EXEMPLO = (('camada_dx2_e150', 'visco_vm1'), ('camada_dx5_m250', 'visco_vm1'))


def exporta_exemplo(res):
    base = next(r for r in res if (r['run'], r['tag']) == EXEMPLO[0])
    vs = sorted((abs(x['pm']), x['rec']) for x in base['tracos']
                if x['comp'] == 'vertical')
    k = vs[len(vs) // 2][1]
    out = {'rec': k}
    fs = 1.0 / DT_REF
    for nome, tag in EXEMPLO:
        run = os.path.join(B.RUNS, nome)
        par = B.le_par(run)
        nr = len(par['receptores_m'])
        u_ref = np.load(os.path.join(B.REFS, nome + '.npz'))[VARIANTE[tag]]
        u_fd = fd_em_m(run, tag, nr)
        n = min(len(u_fd), len(u_ref))
        v = dict(eixos(par, k))['vertical']
        w = janela(n, t_borda(par, k) if JANELA else np.inf)
        rot = nome.split('_')[1]
        out['ref_' + rot] = B.banda(proj(u_ref[:n, k], v), fs) * w
        out['fd_' + rot] = B.banda(proj(u_fd[:n, k], v), fs) * w
        out.setdefault('dist_m', float(np.linalg.norm(   # that of dx 2 m
            np.array(par['receptores_m'][k]) - np.array(par['fonte_m']))))
    out['dt_s'] = DT_REF
    np.savez(os.path.join(B.DADOS, 'example_layer.npz'), **out)
    print('example: receiver %d (%.0f m)' % (k, out['dist_m']))
