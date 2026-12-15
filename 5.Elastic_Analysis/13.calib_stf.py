#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
13.calib_stf.py — amplitude factor A(dx) of the source across grids, empirical STF
============================================================================

The sfewefd3d_vac source injection (lint3d_bell into the stress tensor,
with no cell-volume factor) changes the effective seismic moment with the
grid step -> amplitudes across grids require the A(dx) factor. With a
20-Hz Ricker wavelet (calib_factors_legacy.json), A(dx) ~ 0.00944*dx^3.12,
with a wide spread at dx=50 (IQR/median 27.6%). This script measures it with
the source of the simulations (wav_stf_nt15001, dt=1e-4, 1.5 s): an exponent
~3 is expected, with a smaller IQR (lower frequency -> less dispersion).

Design: homogeneous L04 cube (Vp=3053, Vs=1866,
ρ=3220), 200 m side, NO free surface (full space; sponge on all
faces), source at the center (100,100,100), 6 receivers at EXACT NODES
of every grid (±50 m along x, y, z). nb=30 cells, nbell=5, ssou=y
(σzz), rhomin=0.01, dt=1e-4, nt=15001.

Metric: PVS per receiver (gradient -> zero-phase Butterworth LP 40 Hz ->
max |v| 3C); A(dx) = median_receivers(PVS_dx / PVS_1m); fit
log A = p*log dx + c. GATE: IQR/median < 20% per dx.

Output: 4.Elastic_Simulations/RESULTS/calib_stf/{runs/R001..R050, calib_factors_stf.json,
calib_fit.png}

Usage (container; ~1 h, dominated by dx=1):
  ../0.Environment/run_madagascar.sh "python3 5.Elastic_Analysis/13.calib_stf.py"
============================================================================
"""
import json, os, subprocess, time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl')
import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

OUT = RP.CALIB_STF
WAV = os.path.join(RP.STF, 'wav_stf_nt15001.rsf@')

VP, VS, RHO = 3.053, 1.866, 3.220        # km/s, g/cm³ (operator's units)
CUBE = 200.0                             # m
SRC = (100.0, 100.0, 100.0)              # m (x, y, z)
RECS = [(150, 100, 100), (50, 100, 100), (100, 150, 100),
        (100, 50, 100), (100, 100, 150), (100, 100, 50)]
DXS = [1, 10, 25, 50]
NT, DT = 15001, 1e-4
NB, NBELL = 30, 5
LP_HZ = 40.0


def write_hdr(path, bname, dims):
    """dims = [(n,d,o,label,unit), ...] axis 1..len"""
    with open(path, 'w') as f:
        f.write('in="%s"\n' % bname)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        for i, (n, d, o, lab, un) in enumerate(dims):
            f.write('n%d=%d\nd%d=%g\no%d=%g\nlabel%d="%s"\nunit%d="%s"\n'
                    % (i + 1, n, i + 1, d, i + 1, o, i + 1, lab, i + 1, un))


def build_run(dx):
    rdir = os.path.join(OUT, 'runs', 'R%03d' % dx)
    os.makedirs(rdir, exist_ok=True)
    n = int(CUBE / dx) + 1
    dkm = dx / 1000.0
    ax3 = [(n, dkm, 0.0, 'Z', 'km'), (n, dkm, 0.0, 'X', 'km'),
           (n, dkm, 0.0, 'Y', 'km')]

    den = np.full((n, n, n), RHO, dtype=np.float32)      # (Z,X,Y) F-order
    with open(os.path.join(rdir, 'den.rsf@'), 'wb') as f:
        f.write(den.tobytes(order='F'))
    write_hdr(os.path.join(rdir, 'den.rsf'), 'den.rsf@', ax3)

    c11 = RHO * VP * VP
    c44 = RHO * VS * VS
    c12 = c11 - 2 * c44
    cvals = [c11, c11, c11, c44, c44, c44, c12, c12, c12]
    with open(os.path.join(rdir, 'ccc.rsf@'), 'wb') as f:
        for cv in cvals:
            f.write(np.full((n, n, n), cv, dtype=np.float32)
                    .tobytes(order='F'))
    write_hdr(os.path.join(rdir, 'ccc.rsf'), 'ccc.rsf@',
              ax3 + [(9, 1, 0, '', '')])

    # source and receivers: (3, npts) — [x, y, z] km per column
    def pts_file(name, pts):
        arr = np.array([[p[0] / 1000.0, p[1] / 1000.0, p[2] / 1000.0]
                        for p in pts], dtype=np.float32).T
        with open(os.path.join(rdir, name + '.rsf@'), 'wb') as f:
            f.write(arr.tobytes(order='F'))
        write_hdr(os.path.join(rdir, name + '.rsf'), name + '.rsf@',
                  [(3, 1, 0, '', ''), (len(pts), 1, 0, '', '')])
    pts_file('sou', [SRC])
    pts_file('rec', RECS)

    # wavelet (1, 3, nt): [w, 0, 0] per step (uniaxial σzz, ssou=y)
    w = np.fromfile(WAV, dtype=np.float32)
    assert w.size == NT
    ww = np.zeros((NT, 3), dtype=np.float32)
    ww[:, 0] = w
    with open(os.path.join(rdir, 'wav.rsf@'), 'wb') as f:
        f.write(ww.tobytes(order='C'))       # n1=1,n2=3,n3=nt (F) == C(nt,3)
    write_hdr(os.path.join(rdir, 'wav.rsf'), 'wav.rsf@',
              [(1, 1, 0, '', ''), (3, 1, 0, '', ''), (NT, DT, 0, 'T', 's')])
    return rdir, n


def run_sim(rdir):
    env = dict(os.environ, DATAPATH=rdir + os.sep)
    cmd = ('sfewefd3d_vac den=den.rsf rec=rec.rsf sou=sou.rsf ccc=ccc.rsf '
           'wfl=wfl.rsf dabc=y snap=y verb=n jsnap=%d jdata=1 nb=%d '
           'nbell=%d ssou=y rhomin=0.01 < wav.rsf > rec_calib.rsf'
           % (NT - 1, NB, NBELL))
    subprocess.run(cmd, shell=True, cwd=rdir, env=env, check=True)


def pvs_of(rdir):
    import re
    from scipy.signal import butter, filtfilt
    txt = open(os.path.join(rdir, 'rec_calib.rsf')).read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    n1, n2, n3 = int(g('n1')), int(g('n2')), int(g('n3'))
    binp = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binp):
        binp = os.path.join(rdir, binp)
    arr = np.fromfile(binp, dtype=np.float32).reshape(n3, n2, n1)
    assert np.isfinite(arr).all(), rdir + ': NaN in rec!'
    b, a = butter(4, LP_HZ / (0.5 / DT), 'low')
    out = []
    for r in range(n1):
        v = np.stack([filtfilt(b, a, np.gradient(arr[:, c, r], DT))
                      for c in range(n2)])
        out.append(float(np.sqrt((v ** 2).sum(axis=0)).max()))
    return np.array(out)


def main():
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    pvs = {}
    for dx in DXS:
        rdir = os.path.join(OUT, 'runs', 'R%03d' % dx)
        if not os.path.exists(os.path.join(rdir, 'rec_calib.rsf')):
            t0 = time.time()
            rdir, n = build_run(dx)
            print('R%03d: cube %d^3, running...' % (dx, n))
            run_sim(rdir)
            print('  %.0f s' % (time.time() - t0))
        pvs[dx] = pvs_of(rdir)
        print('R%03d: PVS per receiver: %s'
              % (dx, np.array2string(pvs[dx], precision=3)))

    ref = pvs[1]
    factors, iqr = {}, {}
    for dx in DXS:
        r = pvs[dx] / ref
        factors[dx] = float(np.median(r))
        q1, q3 = np.percentile(r, [25, 75])
        iqr[dx] = float((q3 - q1) / np.median(r))
    ldx = np.log([d for d in DXS if d > 1])
    lA = np.log([factors[d] for d in DXS if d > 1])
    p, c = np.polyfit(ldx, lA, 1)
    gate = all(iqr[d] < 0.20 for d in DXS)
    res = dict(factors={str(k): v for k, v in factors.items()},
               iqr_over_median={str(k): v for k, v in iqr.items()},
               exponent=float(p), prefactor=float(np.exp(c)),
               valid_gate_spread_lt_20pct=bool(gate),
               fonte='empirical STF of event 2 (wav_stf_nt15001)', nt=NT, dt=DT,
               note='divide the amplitudes of a dx run by factors[dx] '
                    'to bring them to the scale of the 1-m baseline')
    with open(os.path.join(OUT, 'calib_factors_stf.json'), 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        dxs = np.array(DXS, float)
        ax.loglog(dxs, [factors[d] for d in DXS], 'o', label='measured (STF)')
        xx = np.linspace(1, 60, 100)
        ax.loglog(xx, np.exp(c) * xx ** p, '-',
                  label='fit: %.4f·dx^%.2f' % (np.exp(c), p))
        ax.loglog(xx, xx ** 3 * factors[10] / 10 ** 3, ':', label='~dx³')
        ax.set_xlabel('dx (m)'); ax.set_ylabel('A(dx)')
        ax.legend(); ax.grid(True, which='both', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'calib_fit.png'), dpi=130)
    except Exception as e:
        print('(figure skipped: %s)' % e)


if __name__ == '__main__':
    main()
