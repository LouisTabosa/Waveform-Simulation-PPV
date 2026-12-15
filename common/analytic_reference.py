#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
whole-space Green function (Stokes), elastic or exact SLS, for a point
force

In the frequency domain (convention X(w) = int x(t) e^{-iwt} dt, that of
the solver and of pyfk), for a force F_j(w) at the origin and a receiver
at x:

  u_i = F_j / (4 pi rho) [ (3 g_i g_j - d_ij) / r^3 * I(w)
                           + g_i g_j / (a^2 r) e^{-iw r/a}
                           - (g_i g_j - d_ij) / (b^2 r) e^{-iw r/b} ],
  I(w) = int_{r/a}^{r/b} tau e^{-iw tau} d tau
       = F(r/b) - F(r/a),   F(tau) = e^{-iw tau} (1 + iw tau) / w^2,

(Aki & Richards, eq. 4.23, transformed). By the correspondence principle,
a^2 = M_P(w)/rho and b^2 = M_S(w)/rho with the EXACT complex modulus of
the SLS of the solver, M(w) = M_R (1+iw te)/(1+iw ts), Q_P = 2 Q_S,
ts = 1/(2 pi F0). Without Q, a and b are real (elastic).

The primitive F holds for complex tau (analytic continuation), so the
near-field term is also exact in the viscoelastic medium.
"""
import numpy as np


def _modulos(vp, vs, rho, w, qs, f0):
    mp = rho * vp ** 2 + 0j * w
    ms = rho * vs ** 2 + 0j * w
    if qs is not None:
        ts = 1.0 / (2.0 * np.pi * f0)
        for q, nome in ((2.0 * qs, 'p'), (qs, 's')):
            te = ts * (1.0 + 2.0 / (q - 1.0))
            fac = (1.0 + 1j * w * te) / (1.0 + 1j * w * ts)
            if nome == 'p':
                mp = mp * fac
            else:
                ms = ms * fac
    return mp, ms


def stokes(fonte_t, dt, forca_xyz, rec_xyz, vp, vs, rho, qs=None,
           f0=12.3, npad=8):
    """Displacement (m) at the receivers, shape (nt, nrec, 3) in (x, y, z),
    z down. fonte_t: force (N) sampled at dt from t=0; forca_xyz: unit
    direction; rec_xyz: (nrec, 3) in m relative to the source; vp, vs
    (m/s) and rho (kg/m3) RELAXED; qs: Q_S at f0 (None = elastic)."""
    nt = len(fonte_t)
    n = int(2 ** np.ceil(np.log2(nt * npad)))
    w = 2.0 * np.pi * np.fft.rfftfreq(n, dt)
    fw = np.fft.rfft(fonte_t, n)
    mp, ms = _modulos(vp, vs, rho, w, qs, f0)
    a = np.sqrt(mp / rho)
    b = np.sqrt(ms / rho)
    # root with positive real part (physical velocity)
    a = np.where(a.real < 0, -a, a)
    b = np.where(b.real < 0, -b, b)
    fvec = np.asarray(forca_xyz, float)
    out = np.zeros((nt, len(rec_xyz), 3))
    ws = w.copy()
    ws[0] = 1.0  # the DC term is zeroed below (the Ricker wavelet has zero mean)
    for k, x in enumerate(np.asarray(rec_xyz, float)):
        r = np.linalg.norm(x)
        g = x / r
        ta, tb = r / a, r / b
        prim = lambda tau: np.exp(-1j * ws * tau) * (1 + 1j * ws * tau) / ws ** 2
        I = prim(tb) - prim(ta)
        ea = np.exp(-1j * ws * ta)
        eb = np.exp(-1j * ws * tb)
        gf = g @ fvec
        for i in range(3):
            gi = g[i]
            perto = (3.0 * gi * gf - fvec[i]) / r ** 3 * I
            longe_p = gi * gf / (a ** 2 * r) * ea
            longe_s = -(gi * gf - fvec[i]) / (b ** 2 * r) * eb
            u = fw * (perto + longe_p + longe_s) / (4.0 * np.pi * rho)
            u[0] = 0.0
            out[:, k, i] = np.fft.irfft(u, n)[:nt]
    return out


if __name__ == '__main__':
    # self-test: static limit (constant force) -> Kelvin solution
    dt = 1e-3
    t = np.arange(4000) * dt
    rampa = np.clip(t / 0.05, 0, 1)
    vp, vs, rho = 3053.0, 1866.0, 3220.0
    rec = np.array([[30.0, 0.0, 40.0]])
    u = stokes(rampa, dt, (0, 0, 1), rec, vp, vs, rho, npad=16)
    mu = rho * vs ** 2
    nu = (vp ** 2 - 2 * vs ** 2) / (2 * (vp ** 2 - vs ** 2))
    r = 50.0
    g = rec[0] / r
    kel = 1.0 / (16 * np.pi * mu * (1 - nu) * r) * (
        (3 - 4 * nu) * np.array([0, 0, 1]) + g * g[2])
    # the zeroed DC removes the mean; compare the change from t=0.2 to 2 s
    print('Kelvin  :', kel)
    print('Stokes  :', u[2000, 0] - u[0, 0])


def nos_sino(nbell, dx):
    """offsets (m) and weights of the nodes of the solver bell
    (fdbell3d_init): weight exp(-(i^2+j^2+k^2) 2/n^2), not normalised."""
    if nbell == 0:
        return np.zeros((1, 3)), np.ones(1)
    i = np.arange(-nbell, nbell + 1)
    I, J, K = np.meshgrid(i, i, i, indexing='ij')
    w = np.exp(-(I ** 2 + J ** 2 + K ** 2) * 2.0 / nbell ** 2)
    off = np.stack([I.ravel(), J.ravel(), K.ravel()], 1) * dx
    return off.astype(float), w.ravel()


def fonte_sino(fonte_t, dt, tipo, rec_xyz, nbell, dx, vp, vs, rho,
               qs=None, f0=12.3, h=0.05, peso_min=1e-4):
    """EXACT superposition of the point sources at the nodes of the bell
    (positions relative to the central source). tipo: 'forca_z' (unit
    vertical force per node, N) or 'mzz' (unit Mzz per node, N m).
    Returns (nt, nrec, 3) in (x, y, z)."""
    off, w = nos_sino(nbell, dx)
    keep = w >= peso_min * w.max()
    off, w = off[keep], w[keep]
    rec = np.asarray(rec_xyz, float)
    out = np.zeros((len(fonte_t), len(rec), 3))
    for o, p in zip(off, w):
        rel = rec - o
        if tipo == 'forca_z':
            out += p * stokes(fonte_t, dt, (0, 0, 1), rel, vp, vs, rho,
                              qs=qs, f0=f0)
        else:   # u_i = -Mzz dG_iz/dx_z
            up = stokes(fonte_t, dt, (0, 0, 1), rel + [0, 0, h], vp, vs,
                        rho, qs=qs, f0=f0)
            um = stokes(fonte_t, dt, (0, 0, 1), rel - [0, 0, h], vp, vs,
                        rho, qs=qs, f0=f0)
            out += -p * (up - um) / (2.0 * h)
    return out
