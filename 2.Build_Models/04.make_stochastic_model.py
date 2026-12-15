#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
STOCHASTIC TEST — intra-unit von Kármán realization over the Model3D
============================================================================

Hypothesis to test: the missing coda and the
drop in correlation with distance come from the lack of fine
heterogeneity within the units (smooth deterministic model, properties
constant per lithology).

Generates ONE reproducible realization (fixed seed) of an anisotropic
von Kármán random field and applies it multiplicatively to the
properties ONLY in the rock (id>0):

    vp' = vp·(1+δ),  vs' = vs·(1+δ)  (same field → Vp/Vs preserved)
    ρ'  = ρ·(1+δ/2)

    PSD(k) ∝ (1 + (kx·ax)² + (ky·ay)² + (kz·az)²)^-(ν+3/2)
    ax=ay=20 m, az=5 m (layered texture), ν=0.3, σ=5%, clip ±3σ

Output: 2.Build_Models/RESULTS/Model3D_stoch/ (same file names as
Model3D; id and topo_L04 copied unchanged) + QC in RESULTS/figs.
The run that uses it is in 4.Elastic_Simulations/02.run_signature_variants.sh.

Usage:
  0.Environment/run_madagascar.sh \
      "python3 2.Build_Models/04.make_stochastic_model.py"
============================================================================
"""
import os
import re
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('models')

SRC = os.path.join(RP.MODELS, 'Model3D')
DST = os.path.join(RP.MODELS, 'Model3D_stoch')
FIGS = os.path.join(RP.MODELS, 'figs')
os.makedirs(DST, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

SEED = 42
SIGMA = 0.05          # fractional standard deviation of Vp/Vs
SIGMA_RHO = 0.5       # ρ receives δ·SIGMA_RHO
AX = AY = 20.0        # horizontal correlation lengths (m)
AZ = 5.0              # vertical (m) — layered texture
NU = 0.3              # Hurst exponent (von Kármán)
CLIP = 3.0            # clip at ±CLIP·σ

# ─── read original model (header: n1=X, n2=Y, n3=Z; Fortran, x fastest) ─
def parse_hdr(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return {k: g(k) for k in ('n1', 'd1', 'o1', 'n2', 'd2', 'o2',
                              'n3', 'd3', 'o3')}


hdr = parse_hdr(os.path.join(SRC, 'model3d_vel.rsf'))
nx, ny, nz = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
shape_zyx = (nz, ny, nx)          # reshape C: [z][y][x]
print(f'Model: {nx} x {ny} x {nz} (X,Y,Z), d=1 m')

vol = {}
for name in ('vel', 'vs', 'rho', 'id'):
    vol[name] = np.fromfile(os.path.join(SRC, f'model3d_{name}.rsf@'),
                            dtype=np.float32).reshape(shape_zyx)

rock = vol['id'] > 0.5

# ─── von Kármán field (spectral method) ────────────────────────────────────
rng = np.random.default_rng(SEED)
noise = rng.standard_normal(shape_zyx).astype(np.float32)
F = np.fft.rfftn(noise)
kz = 2 * np.pi * np.fft.fftfreq(nz, d=1.0)
ky = 2 * np.pi * np.fft.fftfreq(ny, d=1.0)
kx = 2 * np.pi * np.fft.rfftfreq(nx, d=1.0)
KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing='ij')
amp = (1.0 + (KX * AX) ** 2 + (KY * AY) ** 2 + (KZ * AZ) ** 2) ** (-(NU + 1.5) / 2.0)
field = np.fft.irfftn(F * amp, s=shape_zyx).astype(np.float32)
del F, KZ, KY, KX, noise
field -= field[rock].mean()
field /= field[rock].std()
delta = np.clip(SIGMA * field, -CLIP * SIGMA, CLIP * SIGMA)
del field
print(f'δ in the rock: std={delta[rock].std():.4f} '
      f'min={delta[rock].min():.3f} max={delta[rock].max():.3f}')

# ─── apply and write ────────────────────────────────────────────────────────
out = {
    'vel': np.where(rock, vol['vel'] * (1 + delta), vol['vel']),
    'vs':  np.where(rock, vol['vs'] * (1 + delta), vol['vs']),
    'rho': np.where(rock, vol['rho'] * (1 + SIGMA_RHO * delta), vol['rho']),
    'id':  vol['id'],
}
for name, arr in out.items():
    binf = os.path.join(DST, f'model3d_{name}.rsf@')
    arr.astype(np.float32).tofile(binf)
    src_hdr = open(os.path.join(SRC, f'model3d_{name}.rsf'),
                   errors='ignore').read()
    new_hdr = re.sub(r'in="[^"]*"', f'in="{os.path.abspath(binf)}"', src_hdr)
    with open(os.path.join(DST, f'model3d_{name}.rsf'), 'w') as f:
        f.write(new_hdr)
for extra in ('topo_L04.rsf', 'topo_L04.rsf@'):
    shutil.copy2(os.path.join(SRC, extra), os.path.join(DST, extra))
hdr_topo = os.path.join(DST, 'topo_L04.rsf')
txt = open(hdr_topo, errors='ignore').read()
open(hdr_topo, 'w').write(re.sub(
    r'in="[^"]*"', f'in="{os.path.join(DST, "topo_L04.rsf@")}"', txt))

vp_max = float(out['vel'].max())
# EMPIRICAL limit of sfewefd3d_vac (8th order): classical CFL / 1.35
# (a 19% margin on the classical limit is not enough at dt=100 µs)
dt_cfl = 1.0 / (vp_max * np.sqrt(3.0) * 1.35)   # dx=1 m, vp in m/s -> s
print(f'Perturbed Vp max: {vp_max:.0f} m/s -> dt_safe={dt_cfl*1e6:.0f} µs '
      f'(simulation dt = 100 µs: {"OK" if dt_cfl > 1e-4 else "REDUCE DT!"})')

# ─── QC ─────────────────────────────────────────────────────────────────────
iy = int(round(274.0 - hdr['o2']))              # y plane of source E2
fig, axes = plt.subplots(3, 1, figsize=(13, 11))
ex = [hdr['o1'], hdr['o1'] + nx - 1, hdr['o3'] + nz - 1, hdr['o3']]
for ax, (dat, tit, cmap, vmin, vmax) in zip(axes, [
        (vol['vel'][:, iy, :], '(a) Original Vp — y = 274 m (E2 source plane)',
         'viridis', 2500, 3400),
        (out['vel'][:, iy, :], '(b) Perturbed Vp — von Kármán '
         f'(ax=ay={AX:.0f} m, az={AZ:.0f} m, ν={NU}, σ={SIGMA*100:.0f}%, '
         f'seed={SEED})', 'viridis', 2500, 3400),
        (np.where(rock, delta, np.nan)[:, iy, :] * 100,
         '(c) Perturbation δ (%) — rock only', 'seismic', -15, 15)]):
    im = ax.imshow(dat, aspect='equal', cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=ex)
    ax.set_ylabel('Z (m)')
    ax.set_title(tit, fontsize=10)
    plt.colorbar(im, ax=ax, pad=0.01)
axes[-1].set_xlabel('X (m)')
plt.tight_layout()
outfig = os.path.join(FIGS, 'stoch_model_qc.png')
plt.savefig(outfig, dpi=150, bbox_inches='tight')
print(f'✓ {outfig}\n✓ stochastic model in {DST}')
