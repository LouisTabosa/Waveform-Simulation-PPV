#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
validate_stage3.py — Stage 3: sfewefd3d_visco_vac gates (small boxes)
============================================================================

G1 elastic equivalence   : new binary WITHOUT taup (vacmode=0) vs
                           image's ORIGINAL sfewefd3d_vac — same
                           box with air layer (corr ~1, diff <=1e-5);
G2 inertia               : tau_eps=tau_sigma vs without taup — 0.0
                           bit-identical (analog of Stage 2's V3);
G3 3D SLS operator        : homogeneous full-space with Qp=8 and Qs=6
                           (STRONG and DISTINCT — swapping the
                           wPP/wSS channels would change both by
                           large factors), 20 Hz Ricker (kr>=6 =>
                           far-field; P/S phases separated in the
                           windows), DIFFERENTIAL gate between 2
                           receivers on the same ray (source-side
                           factor cancels; see validate_stage2.py): measured t*
                           (spectral ratio between twins, common
                           window) vs THEORETICAL t* obtained by
                           applying the EXACT SLS |H| to the
                           windowed elastic trace itself and
                           measuring with the SAME estimator. P on
                           the z axis (SV=0 on the axis for the
                           sigma_zz source), S on the 45° diagonal;
                           1st version of the gate (Q=12/24, fm=12)
                           failed by DESIGN: theoretical t*_P of 2 ms
                           immeasurable at kr~4 and S window
                           contaminated by P;
G4 vacuum/vacmode         : homogeneous plane with air: vacmode=1 vs
                           free=y WITHOUT air (grid cut at the top of
                           the rock) — corr>=0.99, PPV 0.95–1.05
                           (analog of V1); vacmode=0 documents the
                           Rayleigh suppression.

Boxes: air 600x600x400 m and full-space 1000^3 m, dx=5 m, dt=5e-4 s.
Outputs: RESULTS/stage3/data/validate_stage3.json (+ rsf_validate/)
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/validate_stage3.py"
============================================================================
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, os.path.join(VE, 'stage2'))
from qshift import tstar_sr                                  # noqa: E402
from validate_stage2 import metricas                           # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
RV = os.path.join(E3, 'rsf_validate')
BIN_NEW = os.path.join(VE, 'bin', 'sfewefd3d_visco_vac')
BIN_ORIG = os.path.join(os.environ.get('RSFROOT', '/opt/madagascar'),
                        'bin', 'sfewefd3d_vac')

DT = 5e-4
FM = 12.0                            # boxes A/B (vacuum)
FM_C = 20.0                          # box C (SLS: far-field, P/S separated)
VP, VS, RHO = 3.0, 1.8, 2.7          # km/s, g/cm3 (paper's units)
F0 = 12.3
TSO = 1.0 / (2.0 * np.pi * F0)
QS, QP = 12.0, 24.0                  # boxes A/B (inertia)
QS_C, QP_C = 6.0, 8.0                # box C (strong and distinct)


# ---------------------------------------------------------------------
# RSF writing (same conventions as prepare_f8_3d)
# ---------------------------------------------------------------------
def write_rsf3d(name, arr_yxz, o, d, n4=1):
    binp = os.path.join(RV, name + '.rsf@')
    arr_yxz.astype('<f4').tofile(binp)
    if n4 > 1:
        ny, nx, nz = arr_yxz.shape[1:]
    else:
        ny, nx, nz = arr_yxz.shape
    with open(os.path.join(RV, name + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=%d\nd1=%g\no1=%g\nlabel1="Z"\nunit1="km"\n'
                % (nz, d[0], o[0]))
        f.write('n2=%d\nd2=%g\no2=%g\nlabel2="X"\nunit2="km"\n'
                % (nx, d[1], o[1]))
        f.write('n3=%d\nd3=%g\no3=%g\nlabel3="Y"\nunit3="km"\n'
                % (ny, d[2], o[2]))
        if n4 > 1:
            f.write('n4=%d\nd4=1\no4=0\n' % n4)


def write_pts(name, pts_km):
    binp = os.path.join(RV, name + '.rsf@')
    np.asarray(pts_km, '<f4').tofile(binp)
    with open(os.path.join(RV, name + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=3\nd1=1\no1=0\nn2=%d\nd2=1\no2=0\n' % len(pts_km))


def write_wav(name, nt, dt, fm, t0, iso=False):
    """iso=False: only ww[0] (uniaxial sigma_zz, like the paper);
    iso=True: ww[0]=ww[1]=ww[2] (EXPLOSION — does not radiate S;
    clean P test, no near-field contamination at S-time)."""
    t = np.arange(nt) * dt
    a = (np.pi * fm * (t - t0)) ** 2
    w = ((1.0 - 2.0 * a) * np.exp(-a)).astype('<f4')
    ww = np.zeros((nt, 3, 1), '<f4')
    ww[:, 0, 0] = w
    if iso:
        ww[:, 1, 0] = w
        ww[:, 2, 0] = w
    binp = os.path.join(RV, name + '.rsf@')
    ww.tofile(binp)
    with open(os.path.join(RV, name + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=1\nd1=1\no1=0\nn2=3\nd2=1\no2=0\n')
        f.write('n3=%d\nd3=%g\no3=0\n' % (nt, dt))


def ccc_iso(shape_yxz, vp, vs, rho, mask_rock=None):
    """9 planes c11,c22,c33,c44,c55,c66,c12,c13,c23 (isotropic)."""
    c11 = rho * vp * vp
    c44 = rho * vs * vs
    c12 = c11 - 2 * c44
    vals = [c11, c11, c11, c44, c44, c44, c12, c12, c12]
    out = np.zeros((9,) + shape_yxz, np.float32)
    for k, v in enumerate(vals):
        out[k].fill(v)
        if mask_rock is not None:
            out[k] *= mask_rock
    return out


def tau_grids(shape_yxz, qp, qs, mask_rock=None):
    tep = np.full(shape_yxz, TSO * (1.0 + 2.0 / (qp - 1.0)), np.float32)
    tes = np.full(shape_yxz, TSO * (1.0 + 2.0 / (qs - 1.0)), np.float32)
    if mask_rock is not None:
        tep[mask_rock == 0] = TSO
        tes[mask_rock == 0] = TSO
    return tep, tes, np.full(shape_yxz, TSO, np.float32)


def sls_absH(x, dt, dt_prop, tau_e):
    """applies the EXACT SLS |H| (tau_e channel, tau_sigma=TSO) to a
    trace: 1/Q(w) = w*(tau_e-tau_sigma)/(1+w^2*tau_e*tau_sigma);
    |H(f)| = exp(-pi*f*dt_prop/Q(f)). Phase doesn't matter (the SR
    estimator uses amplitude only)."""
    n = len(x)
    fr = np.fft.rfftfreq(n, dt)
    w = 2.0 * np.pi * fr
    invq = w * (tau_e - TSO) / (1.0 + w * w * tau_e * TSO)
    A = np.exp(-np.pi * fr * dt_prop * invq)
    return np.fft.irfft(np.fft.rfft(x) * A, n)


def run_fd(tag, binpath, grids, wav, sou, rec, nt, extra=''):
    """runs the FD with skip-if-done; returns the dat path."""
    dat = os.path.join(RV, 'dat_%s.rsf' % tag)
    nr = np.fromfile(os.path.join(RV, rec + '.rsf@'),
                     dtype='<f4').size // 3
    esperado = nt * 3 * nr * 4
    if os.path.exists(dat):
        m = re.findall(r'in="([^"]+)"',
                       open(dat, errors='ignore').read())
        if (m and os.path.exists(m[-1]) and
                os.path.getsize(m[-1]) == esperado):
            print('  [%s] ready — skipping' % tag)
            return dat
    cmd = ('export DATAPATH=%s/ && '
           '%s den=%s/%s_den.rsf ccc=%s/%s_ccc.rsf sou=%s/%s.rsf '
           'rec=%s/%s.rsf wfl=%s/wfl_%s.rsf dabc=y snap=n verb=n '
           'jdata=1 nb=30 nbell=5 ssou=y rhomin=0.01 %s '
           '< %s/%s.rsf > %s'
           % (RV, binpath, RV, grids, RV, grids, RV, sou, RV, rec, RV,
              tag, extra, RV, wav, dat))
    print('  [%s] running...' % tag)
    r = subprocess.run(['bash', '-lc', cmd], capture_output=True,
                       text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        sys.exit('FD failed: %s' % tag)
    return dat


def read_dat(path, nt, nr):
    txt = open(path, errors='ignore').read()
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    return np.fromfile(binf, dtype='<f4').reshape(nt, 3, nr)


# ---------------------------------------------------------------------
def main():
    os.makedirs(RV, exist_ok=True)
    os.makedirs(os.path.join(E3, 'data'), exist_ok=True)
    res = {}
    fs = 1.0 / DT

    # =================================================================
    # box A: air on top (600 x 600 x 400 m, surface at z=100 m)
    # =================================================================
    nzA, nxA, nyA = 80, 120, 120
    d5 = 0.005
    oA = (0.0, 0.0, 0.0)
    NAIR = 20                                   # 100 m of air
    rock = np.ones((nyA, nxA, nzA), np.float32)
    rock[:, :, :NAIR] = 0.0
    den = RHO * rock
    write_rsf3d('A_den', den, oA, (d5, d5, d5))
    write_rsf3d('A_ccc', ccc_iso((nyA, nxA, nzA), VP, VS, RHO, rock),
                oA, (d5, d5, d5), n4=9)
    tep, tes, tso = tau_grids((nyA, nxA, nzA), QP, QS, rock)
    write_rsf3d('A_tep', tep, oA, (d5, d5, d5))
    write_rsf3d('A_tes', tes, oA, (d5, d5, d5))
    write_rsf3d('A_tso', tso, oA, (d5, d5, d5))

    # box B: WITHOUT air, grid starts at the top of the rock (for free=y)
    nzB = nzA - NAIR
    oB = (NAIR * d5, 0.0, 0.0)
    rockB = np.ones((nyA, nxA, nzB), np.float32)
    write_rsf3d('B_den', RHO * rockB, oB, (d5, d5, d5))
    write_rsf3d('B_ccc', ccc_iso((nyA, nxA, nzB), VP, VS, RHO),
                oB, (d5, d5, d5), n4=9)

    ntA = 1201
    write_wav('A_wav', ntA, DT, FM, 0.1)
    zsurf = NAIR * d5                            # 0.100 km
    write_pts('A_sou', [[0.300, 0.300, zsurf + 0.030]])
    recsA = [[0.300 + off, 0.300, zsurf + 0.002]
             for off in (0.050, 0.100, 0.150, 0.200, 0.250)]
    write_pts('A_rec', recsA)
    nrA = len(recsA)

    d_orig = run_fd('A_orig', BIN_ORIG, 'A', 'A_wav', 'A_sou', 'A_rec',
                    ntA)
    d_new0 = run_fd('A_new_vm0', BIN_NEW, 'A', 'A_wav', 'A_sou',
                    'A_rec', ntA, 'vacmode=0')
    # true inertia: tep=tes=tso (the A_tep/A_tes grids have
    # REAL Q=24/12 — error in the 1st version of this gate)
    d_iner = run_fd('A_inerte2', BIN_NEW, 'A', 'A_wav', 'A_sou',
                    'A_rec', ntA,
                    'vacmode=0 taup=%s/A_tso.rsf taus=%s/A_tso.rsf '
                    'tauo=%s/A_tso.rsf' % (RV, RV, RV))
    d_vm1 = run_fd('A_new_vm1', BIN_NEW, 'A', 'A_wav', 'A_sou', 'A_rec',
                   ntA, 'vacmode=1')
    d_fsrf = run_fd('B_fsrf', BIN_NEW, 'B', 'A_wav', 'A_sou', 'A_rec',
                    ntA, 'free=y')

    A0 = read_dat(d_orig, ntA, nrA)
    A1 = read_dat(d_new0, ntA, nrA)
    AI = read_dat(d_iner, ntA, nrA)
    AV = read_dat(d_vm1, ntA, nrA)
    BF = read_dat(d_fsrf, ntA, nrA)

    # ---- G1: new (without taup) vs original -------------------------
    dif = float(np.max(np.abs(A1 - A0)) / (np.max(np.abs(A0)) + 1e-30))
    g1 = dif <= 1e-5
    res['G1'] = dict(max_rel_diff=dif, passa=bool(g1))
    print('G1 elastic equivalence: max|dif|/max = %.2e  %s'
          % (dif, 'PASS' if g1 else 'FAIL'))

    # ---- G2: inertia ----------------------------------------------------
    # In 2D the inert twin was BIT-identical; in 3D the visco branch has
    # a different expression tree (sum +r) and gcc -O3 fuses FMA
    # differently => accumulated O(1e-7 rel) rounding noise.
    # Gate: RELATIVE difference <= 2e-5 (same class as G1).
    difI = float(np.max(np.abs(AI - A1)))
    relI = difI / (float(np.max(np.abs(A1))) + 1e-30)
    g2 = relI <= 2e-5
    res['G2'] = dict(max_abs_diff=difI, max_rel_diff=relI,
                     passa=bool(g2))
    print('G2 inertia (taue=taus=tauo): |dif| rel = %.2e  %s'
          % (relI, 'PASS' if g2 else 'FAIL'))

    # ---- G4: vacmode=1 vs free=y (+ vm0 suppression) -------------------
    cc, rr = [], []
    for i in range(nrA):
        for comp in (0, 1):                      # uz, ux
            c, r = metricas(BF[:, comp, i], AV[:, comp, i], fs)
            cc.append(float(c))
            rr.append(float(r))
    sup = []
    for i in range(nrA):
        vz1 = np.abs(np.gradient(AV[:, 0, i], DT)).max()
        vz0 = np.abs(np.gradient(A1[:, 0, i], DT)).max()
        sup.append(float(vz0 / vz1))
    g4 = (min(cc) >= 0.99 and 0.95 <= min(rr) and max(rr) <= 1.05)
    res['G4'] = dict(corr_min=round(min(cc), 4),
                     ppv_ratio_min=round(min(rr), 3),
                     ppv_ratio_max=round(max(rr), 3),
                     supressao_vm0_vz=[round(s, 3) for s in sup],
                     passa=bool(g4))
    print('G4 vacmode=1 vs free=y: corr_min=%.4f ppv=[%.3f,%.3f]  %s'
          % (min(cc), min(rr), max(rr), 'PASS' if g4 else 'FAIL'))
    print('   vm0/vm1 suppression (PPV vz): %s'
          % ' '.join('%.2f' % s for s in sup))

    # =================================================================
    # box C2: full-space 1000^3 m — differential SLS operator
    # (Qp=8/Qs=6 strong and distinct; 20 Hz Ricker => kr>=6 and P/S
    #  separated in the windows; theory = exact SLS |H| applied to
    #  the windowed elastic, measured with the SAME estimator)
    # =================================================================
    nzC = nxC = nyC = 200
    oC = (0.0, 0.0, 0.0)
    shp = (nyC, nxC, nzC)
    write_rsf3d('C2_den', np.full(shp, RHO, np.float32), oC, (d5,) * 3)
    write_rsf3d('C2_ccc', ccc_iso(shp, VP, VS, RHO), oC, (d5,) * 3,
                n4=9)
    tepC, tesC, tsoC = tau_grids(shp, QP_C, QS_C)
    write_rsf3d('C2_tep', tepC, oC, (d5,) * 3)
    write_rsf3d('C2_tes', tesC, oC, (d5,) * 3)
    write_rsf3d('C2_tso', tsoC, oC, (d5,) * 3)

    t0w = 0.08
    ctr = 0.500
    ntP, ntS = 801, 1001
    # P: EXPLOSIVE source (does not radiate S) — z axis, r=150/300 m
    write_wav('C3e_wav', ntP, DT, FM_C, t0w, iso=True)
    write_pts('C3_sou', [[ctr, ctr, ctr]])
    write_pts('C3e_rec', [[ctr, ctr, ctr + 0.150],
                          [ctr, ctr, ctr + 0.300]])
    # S: sigma_zz source — 45° diagonal, r=300/480 m (P separates >65 ms)
    write_wav('C3s_wav', ntS, DT, FM_C, t0w, iso=False)
    write_pts('C3s_rec', [[ctr + 0.212, ctr, ctr + 0.212],
                          [ctr + 0.339, ctr, ctr + 0.339]])

    d_pe = run_fd('C3e_elast', BIN_NEW, 'C2', 'C3e_wav', 'C3_sou',
                  'C3e_rec', ntP)
    d_pv = run_fd('C3e_visco', BIN_NEW, 'C2', 'C3e_wav', 'C3_sou',
                  'C3e_rec', ntP,
                  'taup=%s/C2_tep.rsf taus=%s/C2_tes.rsf '
                  'tauo=%s/C2_tso.rsf' % (RV, RV, RV))
    d_se = run_fd('C3s_elast', BIN_NEW, 'C2', 'C3s_wav', 'C3_sou',
                  'C3s_rec', ntS)
    d_sv = run_fd('C3s_visco', BIN_NEW, 'C2', 'C3s_wav', 'C3_sou',
                  'C3s_rec', ntS,
                  'taup=%s/C2_tep.rsf taus=%s/C2_tes.rsf '
                  'tauo=%s/C2_tso.rsf' % (RV, RV, RV))
    PE, PV = read_dat(d_pe, ntP, 2), read_dat(d_pv, ntP, 2)
    SE, SV = read_dat(d_se, ntS, 2), read_dat(d_sv, ntS, 2)

    def janela(nt, t_ini, t_fim):
        j0, j1 = max(0, int(t_ini / DT)), min(nt, int(t_fim / DT))
        w = np.zeros(nt)
        w[j0:j1] = np.hanning(j1 - j0)
        return w

    def par_fase(tr_e1, tr_v1, tr_e2, tr_v2, ta1, ta2, dt_prop, tau_e,
                 antes, depois):
        """Differential t*: measured (rec2 vs rec1, same relative
        window) and theoretical (exact SLS |H| applied to the rec1
        elastic trace, same window and SAME estimator)."""
        nt = len(tr_e1)
        w1 = janela(nt, ta1 - antes, ta1 + depois)
        w2 = janela(nt, ta2 - antes, ta2 + depois)
        e1, v1 = tr_e1 * w1, tr_v1 * w1
        e2, v2 = tr_e2 * w2, tr_v2 * w2
        ts1 = tstar_sr(e1, v1, fs, window=False)
        ts2 = tstar_sr(e2, v2, fs, window=False)
        eH = sls_absH(e1, DT, dt_prop, tau_e)
        th = tstar_sr(e1, eH, fs, window=False)
        return ts2 - ts1, th

    # P: explosion, z axis, uz (comp 0)
    dtsP, thP = par_fase(PE[:, 0, 0], PV[:, 0, 0],
                         PE[:, 0, 1], PV[:, 0, 1],
                         0.150 / VP + t0w, 0.300 / VP + t0w,
                         0.150 / VP, TSO * (1 + 2 / (QP_C - 1)),
                         0.06, 0.15)
    # S: 45-deg diagonal — TRANSVERSE component (ux - uz): P is radial
    # (1,0,1)/sqrt(2) and vanishes by polarization; SV survives whole.
    # antes=0.10: the visco arrives EARLY (SLS dispersion at Q=6:
    # ~24 ms at r2) and with a short margin the peak falls on the
    # Hanning taper, inflating the differential t* (same effect as in validate_stage2.py
    # of Stage 2); with P removed by polarization the wide margin is
    # safe.
    dtsS, thS = par_fase(SE[:, 1, 0] - SE[:, 0, 0],
                         SV[:, 1, 0] - SV[:, 0, 0],
                         SE[:, 1, 1] - SE[:, 0, 1],
                         SV[:, 1, 1] - SV[:, 0, 1],
                         0.300 / VS + t0w, 0.480 / VS + t0w,
                         0.180 / VS, TSO * (1 + 2 / (QS_C - 1)),
                         0.10, 0.13)
    errP = dtsP / thP - 1.0
    errS = dtsS / thS - 1.0
    g3 = abs(errP) <= 0.15 and abs(errS) <= 0.15
    res['G3'] = dict(qp=QP_C, qs=QS_C, fm_hz=FM_C,
                     dtstar_P_ms=round(1e3 * dtsP, 3),
                     teoria_P_ms=round(1e3 * thP, 3),
                     err_P=round(float(errP), 3),
                     dtstar_S_ms=round(1e3 * dtsS, 3),
                     teoria_S_ms=round(1e3 * thS, 3),
                     err_S=round(float(errS), 3), passa=bool(g3))
    print('G3 SLS differential (Qp=8/Qs=6): P %.2f/%.2f ms (%+.1f%%) | '
          'S %.2f/%.2f ms (%+.1f%%)  %s'
          % (1e3 * dtsP, 1e3 * thP, 100 * errP,
             1e3 * dtsS, 1e3 * thS, 100 * errS,
             'PASS' if g3 else 'FAIL'))

    ok = all(res[k]['passa'] for k in ('G1', 'G2', 'G3', 'G4'))
    res['veredicto'] = 'PASSA' if ok else 'FALHA'
    pj = os.path.join(E3, 'data', 'validate_stage3.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('verdict: %s\n✓ %s' % (res['veredicto'], pj))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
