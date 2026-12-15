#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
upscale_crop.py — box moving average (air-masked) + block decimation
                  for the 1-m models
============================================================================

Input   : Model3D_*/model3d_{vel,vs,rho,id}.rsf(+@) — (X,Y,Z), meters,
          m/s and kg/m³ (convention from 02.build_model_crop.py).
Output  : upscaled/<crop>/L{W}dx{G}[_backus]/ with the SAME file names
          as the fine model (model3d_*.rsf) — SConstruct points to it via
          MODELDIR= — plus topo_L04.rsf(+@) = upper FACE of the 1st rock
          cell per column (for positioning), topo_center.npy,
          report.json and qc.png.

Definitions (documented in the paper):
  * coarse cell k covers the fine block [k·G, (k+1)·G); window W >= G is
    extended symmetrically and clipped at the edges;
  * average only over ROCK voxels (id>0) within the window;
  * coarse cell becomes AIR (vacuum) if the rock fraction within the
    window < 0.5;
  * lithology = majority vote (IDs 1-4);
  * origin of the coarse grid = block centers: o_c = o_fine + (G-1)/2.

Operators (--operator):
  box    : masked arithmetic average of Vp, Vs and ρ (default).
  backus : ρ* = arithmetic average; moduli M=ρVp², µ=ρVs² by HARMONIC
           average within the window (Backus style, isotropic
           projection); Vp* = sqrt(M*/ρ*), Vs* = sqrt(µ*/ρ*). A/B in
           E2/L25dx25.

Usage (container):
  0.Environment/run_madagascar.sh "python3 upscale_crop.py --model Model3D_1911
      [--combos 10x10,25x25,50x50,25x10,50x10] [--operator box]"
============================================================================
"""
import argparse, json, os, time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

LITHO = {0: 'AR', 1: 'L01', 2: 'L02', 3: 'L03', 4: 'L04'}


def parse_hdr(path):
    import re
    txt = open(path).read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return {k: g(k) for k in ('n1', 'd1', 'o1', 'n2', 'd2', 'o2',
                              'n3', 'd3', 'o3')}


def write_hdr(path, bname, n, d, o, labels=('X', 'Y', 'Z'), unit='m'):
    with open(path, 'w') as f:
        f.write('in="%s"\n' % bname)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        for i in range(len(n)):
            f.write('n%d=%d\nd%d=%g\no%d=%g\nlabel%d="%s"\nunit%d="%s"\n'
                    % (i + 1, n[i], i + 1, d[i], i + 1, o[i],
                       i + 1, labels[i], i + 1, unit))


def build_integral(S, V):
    S.fill(0.0)
    S[1:, 1:, 1:] = V
    np.cumsum(S, axis=0, out=S)
    np.cumsum(S, axis=1, out=S)
    np.cumsum(S, axis=2, out=S)


def box_sums(S, xlo, xhi, ylo, yhi, zlo, zhi):
    return (S[np.ix_(xhi, yhi, zhi)] - S[np.ix_(xlo, yhi, zhi)]
            - S[np.ix_(xhi, ylo, zhi)] - S[np.ix_(xhi, yhi, zlo)]
            + S[np.ix_(xlo, ylo, zhi)] + S[np.ix_(xlo, yhi, zlo)]
            + S[np.ix_(xhi, ylo, zlo)] - S[np.ix_(xlo, ylo, zlo)])


def axis_bounds(N, G, W):
    # ceil: the last PARTIAL block becomes a coarse cell (window clipped
    # at the edge by the clipping below). With floor, coverage would
    # shrink by up to G-1 cells at the +x/+y edge and stations within the
    # 50 m margin would fall OUTSIDE the coarse grid in L50dx50.
    n_c = -(-N // G)
    lo_ext = (W - G) // 2
    hi_ext = (W - G) - lo_ext
    k = np.arange(n_c)
    lo = np.clip(k * G - lo_ext, 0, N).astype(np.int64)
    hi = np.clip((k + 1) * G + hi_ext, 0, N).astype(np.int64)
    return n_c, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True,
                    help='name of the fine crop directory (e.g., Model3D_1911)')
    ap.add_argument('--combos', default='10x10,25x25,50x50,25x10,50x10')
    ap.add_argument('--operator', default='box', choices=['box', 'backus'])
    ap.add_argument('--outroot', default=RP.UPSCALED)
    args = ap.parse_args()

    mdir = os.path.join(RP.MODELS, args.model)
    hdr = parse_hdr(os.path.join(mdir, 'model3d_vel.rsf'))
    NX, NY, NZ = int(hdr['n1']), int(hdr['n2']), int(hdr['n3'])
    OX, OY, OZ = hdr['o1'], hdr['o2'], hdr['o3']
    assert abs(hdr['d1'] - 1.0) < 1e-6, 'expected a 1 m fine crop'

    t0 = time.time()
    shape = (NX, NY, NZ)
    load = lambda b: np.fromfile(os.path.join(mdir, b), dtype=np.float32) \
        .reshape(shape, order='F')
    lid = np.rint(load('model3d_id.rsf@')).astype(np.int8)
    rock = lid > 0
    combos = []
    for tok in args.combos.split(','):
        W, G = (int(v) for v in tok.lower().split('x'))
        assert W >= G, tok
        combos.append((W, G))

    C = {}
    for W, G in combos:
        nxc, xlo, xhi = axis_bounds(NX, G, W)
        nyc, ylo, yhi = axis_bounds(NY, G, W)
        nzc, zlo, zhi = axis_bounds(NZ, G, W)
        C[(W, G)] = dict(nxc=nxc, nyc=nyc, nzc=nzc, xlo=xlo, xhi=xhi,
                         ylo=ylo, yhi=yhi, zlo=zlo, zhi=zhi,
                         cnt={}, wsum={})

    S = np.zeros((NX + 1, NY + 1, NZ + 1), dtype=np.float64)
    for c in (1, 2, 3, 4):
        build_integral(S, (lid == c).astype(np.float32))
        for cc in C.values():
            cc['cnt'][c] = box_sums(S, cc['xlo'], cc['xhi'], cc['ylo'],
                                    cc['yhi'], cc['zlo'], cc['zhi'])

    # fields to integrate according to the operator
    if args.operator == 'box':
        fields = {'vp': load('model3d_vel.rsf@'),
                  'vs': load('model3d_vs.rsf@'),
                  'rho': load('model3d_rho.rsf@')}
    else:
        vp = load('model3d_vel.rsf@'); vs = load('model3d_vs.rsf@')
        rho = load('model3d_rho.rsf@')
        M = rho * vp * vp
        MU = rho * vs * vs
        fields = {'rho': rho,
                  'invM': np.where(rock, 1.0 / np.where(M > 0, M, 1), 0.0),
                  'invMU': np.where(rock, 1.0 / np.where(MU > 0, MU, 1), 0.0)}
        del vp, vs, M, MU
    for name, arr in fields.items():
        build_integral(S, np.where(rock, arr, 0.0).astype(np.float64))
        for cc in C.values():
            cc['wsum'][name] = box_sums(S, cc['xlo'], cc['xhi'], cc['ylo'],
                                        cc['yhi'], cc['zlo'], cc['zhi'])
    del S, fields

    frac_fina = {LITHO[c]: float((lid == c).mean()) for c in range(5)}

    for (W, G), cc in C.items():
        combo = 'L%ddx%d' % (W, G) + ('_backus' if args.operator == 'backus'
                                      else '')
        odir = os.path.join(args.outroot, args.model, combo)
        os.makedirs(odir, exist_ok=True)

        rocksum = sum(cc['cnt'][c] for c in (1, 2, 3, 4))
        # volume of the window clipped at the edges
        lx = (cc['xhi'] - cc['xlo']).astype(np.float64)
        ly = (cc['yhi'] - cc['ylo']).astype(np.float64)
        lz = (cc['zhi'] - cc['zlo']).astype(np.float64)
        vol = lx[:, None, None] * ly[None, :, None] * lz[None, None, :]
        air = (rocksum / vol) < 0.5
        stack = np.stack([cc['cnt'][c] for c in (1, 2, 3, 4)])
        lid_c = (np.argmax(stack, axis=0) + 1).astype(np.float32)
        lid_c[air] = 0.0
        safe = np.where(rocksum > 0, rocksum, 1.0)

        if args.operator == 'box':
            vp_c = (cc['wsum']['vp'] / safe).astype(np.float32)
            vs_c = (cc['wsum']['vs'] / safe).astype(np.float32)
            rho_c = (cc['wsum']['rho'] / safe).astype(np.float32)
        else:
            rho_c = (cc['wsum']['rho'] / safe).astype(np.float32)
            M_c = (safe / np.maximum(cc['wsum']['invM'], 1e-30))
            MU_c = (safe / np.maximum(cc['wsum']['invMU'], 1e-30))
            vp_c = np.sqrt(M_c / np.maximum(rho_c, 1e-30)).astype(np.float32)
            vs_c = np.sqrt(MU_c / np.maximum(rho_c, 1e-30)).astype(np.float32)
        for a in (vp_c, vs_c, rho_c):
            a[air] = 0.0

        off = (G - 1) / 2.0
        n = (cc['nxc'], cc['nyc'], cc['nzc'])
        d = (G, G, G)
        o = (OX + off, OY + off, OZ + off)
        # F order (x fastest), like the fine model
        for stem, arr in (('model3d_vel', vp_c), ('model3d_vs', vs_c),
                          ('model3d_rho', rho_c), ('model3d_id', lid_c)):
            with open(os.path.join(odir, stem + '.rsf@'), 'wb') as f:
                f.write(arr.astype(np.float32).tobytes(order='F'))
            write_hdr(os.path.join(odir, stem + '.rsf'), stem + '.rsf@',
                      n, d, o)

        # topography: upper face of the 1st rock cell per column (x,y)
        has_rock = (lid_c > 0).any(axis=2)
        k0 = np.argmax(lid_c > 0, axis=2)
        topo_center = (o[2] + k0 * G).astype(np.float32)
        topo_face = (topo_center - G / 2.0).astype(np.float32)
        topo_center[~has_rock] = np.nan
        topo_face[~has_rock] = np.nan
        np.save(os.path.join(odir, 'topo_center.npy'), topo_center)
        with open(os.path.join(odir, 'topo_L04.rsf@'), 'wb') as f:
            f.write(np.nan_to_num(topo_face, nan=1e9)
                    .astype(np.float32).tobytes(order='F'))
        write_hdr(os.path.join(odir, 'topo_L04.rsf'), 'topo_L04.rsf@',
                  n[:2], d[:2], o[:2], labels=('X', 'Y'))

        rock_c = lid_c > 0
        report = dict(
            combo=combo, window_m=W, dx_m=G, operator=args.operator,
            dims_xyz=[int(v) for v in n], origin_xyz_m=list(o),
            rockfrac_coarse=float(rock_c.mean()),
            litho_frac_fina=frac_fina,
            litho_frac_coarse={LITHO[c]: float((np.rint(lid_c) == c).mean())
                               for c in range(5)},
            rock_means_coarse=dict(vp=float(vp_c[rock_c].mean()),
                                   vs=float(vs_c[rock_c].mean()),
                                   rho=float(rho_c[rock_c].mean())))
        with open(os.path.join(odir, 'report.json'), 'w') as f:
            json.dump(report, f, indent=2)

        # QC: fine vs coarse central y slice
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            vp_f = load('model3d_vel.rsf@')
            iyf = NY // 2; iyc = cc['nyc'] // 2
            fig, ax = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
            ax[0].imshow(vp_f[:, iyf, :].T, aspect='auto', cmap='viridis',
                         vmin=2500, vmax=3400,
                         extent=[OX, OX + NX, OZ + NZ, OZ])
            ax[0].set_title('%s Vp 1 m (y=%.0f m)' % (args.model, OY + iyf))
            ax[1].imshow(vp_c[:, iyc, :].T, aspect='auto', cmap='viridis',
                         vmin=2500, vmax=3400,
                         extent=[o[0], o[0] + n[0] * G, o[2] + n[2] * G,
                                 o[2]])
            ax[1].set_title('Vp %s' % combo)
            for a in ax:
                a.set_xlabel('X (m)'); a.set_ylabel('Z (m)')
            fig.tight_layout()
            fig.savefig(os.path.join(odir, 'qc.png'), dpi=110)
            plt.close(fig)
        except Exception as e:
            print('  (QC skipped: %s)' % e)

        print('  %s/%s: %dx%dx%d rock=%.3f Vp mean=%.0f'
              % (args.model, combo, n[0], n[1], n[2],
                 report['rockfrac_coarse'],
                 report['rock_means_coarse']['vp']))

    print('%s completed in %.1f s' % (args.model, time.time() - t0))


if __name__ == '__main__':
    main()
