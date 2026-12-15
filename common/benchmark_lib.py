#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmarks of the solver: shared definitions

Cases, all independent of the solver sfewefd3d_visco_vac:

  lamb   homogeneous half-space with a flat surface and a buried vertical
         point force (Lamb's problem) -> f-k reference (pyfk);
  incl   the same half-space with the surface tilted by THETA degrees with
         respect to the grid (staircase) -> f-k in the rotated frame;
  camada ("layer") layer over half-space -> f-k;
  sls    viscoelastic whole space (SLS, Q_S = 12 at F0), no surface ->
         analytical Green function in the frequency domain with the EXACT
         complex modulus of the SLS (correspondence principle); the same
         elastic case is the control.

Conventions of the solver:
  - model axes: n1=z (down), n2=x, n3=y; units km, km/s, g/cm3;
    ccc = den*v^2 in 9 components (c11 c22 c33 c44 c55 c66 c12 c13 c23);
    vacuum = den 0 and ccc 0;
  - source/receivers: n1=3 (x, y, z) in km;
  - wavelet: n1=1, n2=3, n3=nt; ssou=n injects FORCE (components z, x, y
    of the acceleration); nbell=0 = pure trilinear point source;
  - output dat: (nt, 3, NR), components (z, x, y) of displacement.

The flat surface lies half a cell above the first rock node (upper face
of the cell), as in the topo_L04 convention of the models.
"""
import json
import os
import re

import numpy as np
import repo_paths as RP

RUNS = RP.BENCH_RUNS
REFS = RP.BENCH_REFS
DADOS = RP.VERIF_DATA
BIN = os.path.join(RP.SOLVER_BIN, 'sfewefd3d_visco_vac')

# properties of the units (Table 1 of the article)
L04 = dict(vp=3053.0, vs=1866.0, rho=3220.0)
L02 = dict(vp=3188.0, vs=1987.0, rho=3320.0)
F0 = 12.3          # Hz, global F0
QS = 12.0          # Q_S of the top unit L04 in the global calibration
DT = 1e-4          # s, production time step
NB = 30            # cells of absorbing boundary
RICKER_F = 15.0    # Hz: energy up to ~40 Hz (edge of the band)
RICKER_T0 = 0.10   # s


def ricker(nt, dt, f=RICKER_F, t0=RICKER_T0):
    t = np.arange(nt) * dt - t0
    a = (np.pi * f * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def tau_sls(q, f0=F0):
    """(tau_eps, tau_sigma) of the SLS with exact Q at f0."""
    tso = 1.0 / (2.0 * np.pi * f0)
    return tso * (1.0 + 2.0 / (q - 1.0)), tso


def modulo_sls(m_r, q, w, f0=F0):
    """M(w) = M_R (1 + i w te) / (1 + i w ts), convention of the solver."""
    te, ts = tau_sls(q, f0)
    return m_r * (1.0 + 1j * w * te) / (1.0 + 1j * w * ts)


def write_rsf(run, name, arr, axes):
    """arr with axes in reverse RSF order (last index = n1).
    axes: list [(n, d, o, label)] in the order n1, n2, ..."""
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    binp = os.path.join(run, 'RSFDATA', name + '.rsf@')
    np.ascontiguousarray(arr, dtype='<f4').tofile(binp)
    with open(os.path.join(run, name + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        for k, (n, d, o, lab) in enumerate(axes, start=1):
            f.write('n%d=%d\nd%d=%g\no%d=%g\nlabel%d="%s"\n'
                    % (k, n, k, d, k, o, k, lab))
    return name + '.rsf'


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    ultimo = {}
    for k, v in re.findall(r'\bn(\d)=(\d+)', txt):
        ultimo[int(k)] = int(v)          # the RSF history repeats keys
    ns = [ultimo[k] for k in sorted(ultimo)]
    a_ = np.fromfile(_binario(path, txt), dtype='<f4')
    while len(ns) > 1 and np.prod(ns) > a_.size and ns[-1] == 1:
        ns.pop()
    return a_.reshape(ns[::-1])


def _binario(path, txt):
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return binf


class Grade:
    """Regular grid (z down), coordinates in metres."""

    def __init__(self, dx, x0, x1, y0, y1, z0, z1, zface=None):
        self.dx = dx
        self.nx = int(round((x1 - x0) / dx)) + 1
        self.ny = int(round((y1 - y0) / dx)) + 1
        self.ox, self.oy = x0, y0
        if zface is None:
            self.oz = z0
        else:
            # nodes half a cell from the face zface (flat surface)
            k = int(np.ceil((zface - z0) / dx))
            self.oz = zface - (k - 0.5) * dx
        self.nz = int(round((z1 - self.oz) / dx)) + 1
        self.x = self.ox + dx * np.arange(self.nx)
        self.y = self.oy + dx * np.arange(self.ny)
        self.z = self.oz + dx * np.arange(self.nz)

    @property
    def mcel(self):
        nb = getattr(self, 'nb', NB)
        return ((self.nx + 2 * nb) * (self.ny + 2 * nb)
                * (self.nz + 2 * nb) / 1e6)

    def eixos(self):
        k = 1e-3
        return [(self.nz, self.dx * k, self.oz * k, 'Z'),
                (self.nx, self.dx * k, self.ox * k, 'X'),
                (self.ny, self.dx * k, self.oy * k, 'Y')]

    def malha(self):
        """(Y, X, Z) in memory order (n3, n2, n1)."""
        return np.meshgrid(self.y, self.x, self.z, indexing='ij')


def escreve_modelo(run, g, rocha, props, visco=False, q_s=None):
    """rocha: bool (ny, nx, nz), rock mask; props: dict or function
    (Y,X,Z)->dict of arrays vp, vs, rho (m/s, kg/m3)."""
    Y, X, Z = g.malha()
    p = props(Y, X, Z) if callable(props) else {
        k: np.full(Y.shape, v) for k, v in props.items()}
    den = np.where(rocha, p['rho'] * 1e-3, 0.0)
    vp = np.where(rocha, p['vp'] * 1e-3, 0.0)
    vs = np.where(rocha, p['vs'] * 1e-3, 0.0)
    c11 = den * vp ** 2
    c44 = den * vs ** 2
    c12 = c11 - 2.0 * c44
    ccc = np.stack([c11, c11, c11, c44, c44, c44, c12, c12, c12])
    ax = g.eixos()
    write_rsf(run, 'den', den, ax)
    write_rsf(run, 'ccc', ccc, ax + [(9, 1, 0, 'C')])
    if visco:
        tso = 1.0 / (2.0 * np.pi * F0)
        tes = np.full(den.shape, tso)
        tep = np.full(den.shape, tso)
        te_s, _ = tau_sls(q_s)
        te_p, _ = tau_sls(2.0 * q_s)
        tes[rocha], tep[rocha] = te_s, te_p
        write_rsf(run, 'taus', tes, ax)
        write_rsf(run, 'taup', tep, ax)
        write_rsf(run, 'tauo', np.full(den.shape, tso), ax)


def escreve_geometria(run, fonte_m, recs_m, nt, forca=(1.0, 0.0, 0.0)):
    """fonte_m (x, y, z); recs_m (NR, 3); forca = components (z, x, y) of
    the injected force."""
    write_rsf(run, 'source', np.asarray(fonte_m) * 1e-3,
              [(3, 1, 0, 'xyz')])
    write_rsf(run, 'receivers', np.asarray(recs_m) * 1e-3,
              [(3, 1, 0, 'xyz'), (len(recs_m), 1, 0, 'r')])
    w = ricker(nt, DT)
    wav = np.zeros((nt, 3, 1))
    for c in range(3):
        wav[:, c, 0] = forca[c] * w
    write_rsf(run, 'wavelet', wav,
              [(1, 1, 0, ''), (3, 1, 0, 'c'), (nt, DT, 0, 't')])


def salva_par(run, **par):
    with open(os.path.join(run, 'par_bench.json'), 'w') as f:
        json.dump(par, f, indent=1, ensure_ascii=False, default=float)


def le_par(run):
    return json.load(open(os.path.join(run, 'par_bench.json')))


# ----------------------------------------------------------------------
# metrics (band of the article; single-valued envelope and phase misfits of
# Kristekova et al. 2009)
# ----------------------------------------------------------------------
def banda(x, fs, fmin=2.0, fmax=40.0):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, fmax / (0.5 * fs), btype='low')
    y = filtfilt(b, a, x)
    b, a = butter(2, fmin / (0.5 * fs), btype='high')
    return filtfilt(b, a, y)


def misfits(s, ref):
    """Single-valued EM and PM (Kristekova et al.), lag of the maximum
    cross-correlation (samples), zero-lag correlation and peak ratio."""
    from scipy.signal import hilbert
    hs, hr = hilbert(s), hilbert(ref)
    den = np.sqrt(np.sum(np.abs(hr) ** 2)) + 1e-30
    em = np.sqrt(np.sum((np.abs(hs) - np.abs(hr)) ** 2)) / den
    dphi = np.angle(hs * np.conj(hr))
    pm = np.sqrt(np.sum((np.abs(hr) * dphi / np.pi) ** 2)) / den
    xc = np.correlate(s, ref, 'full')
    lag = int(np.argmax(xc)) - (len(ref) - 1)
    c0 = float(np.dot(s, ref) / (np.linalg.norm(s) * np.linalg.norm(ref)
                                 + 1e-30))
    rp = float(np.max(np.abs(s)) / (np.max(np.abs(ref)) + 1e-30))
    return dict(em=float(em), pm=float(pm), lag=lag, corr0=c0,
                razao_pico=rp)


# ----------------------------------------------------------------------
# effective source of the solver: trilinear spreading (lint3d_make, nodes of
# the model grid) convolved with the bell (lint3d_bell: weight
# exp(-2(i^2+j^2+k^2)/n^2), not normalised). The exact reference is the
# superposition of point sources at these nodes, each with the physical scale
# of a node: 1e6 dx^3 N (force) or -1e9 dx^3 N m (ssou=y).
# ----------------------------------------------------------------------
def nos_fonte(fonte_m, origem_m, dx, nbell, peso_min=1e-6):
    """fonte_m, origem_m: (x, y, z) in m; returns (P (n, 3) in m, w (n,))."""
    f = (np.asarray(fonte_m, float) - np.asarray(origem_m, float)) / dx
    j = np.floor(f + 1e-6)
    r = np.clip(f - j, 0.0, 1.0)
    r[np.abs(r) < 1e-6] = 0.0
    cantos, pc = [], []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = ((r[0] if a else 1 - r[0]) * (r[1] if b else 1 - r[1])
                     * (r[2] if c else 1 - r[2]))
                if w > 0:
                    cantos.append(j + (a, b, c))
                    pc.append(w)
    if nbell > 0:
        i = np.arange(-nbell, nbell + 1)
        I, J, K = np.meshgrid(i, i, i, indexing='ij')
        off = np.stack([I.ravel(), J.ravel(), K.ravel()], 1)
        wb = np.exp(-(off ** 2).sum(1) * 2.0 / nbell ** 2)
    else:
        off, wb = np.zeros((1, 3), int), np.ones(1)
    acc = {}
    for cn, w in zip(cantos, pc):
        for o, b in zip(off, wb):
            k = tuple(int(v) for v in cn + o)
            acc[k] = acc.get(k, 0.0) + w * b
    ks = np.array(list(acc.keys()), float)
    ws = np.array(list(acc.values()))
    keep = ws >= peso_min * ws.max()
    P = np.asarray(origem_m, float) + ks[keep] * dx
    return P, ws[keep]


def escala_no(dx, ssou):
    return -1e9 * dx ** 3 if ssou else 1e6 * dx ** 3
