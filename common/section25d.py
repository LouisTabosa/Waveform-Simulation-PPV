#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 9.Pilot_Studies/06.extract_section25d.py (section 2023_F8 grids
for the solver).

The method is documented in that script.
"""
import argparse
import json
import os
import re

import numpy as np
import repo_paths as RP

DEV = RP.MODELS
SEL = os.path.join(RP.PILOT_DATA, 'section_selection.json')
CAL = os.path.join(RP.VISCO_DATA, 'calibrate_alpha.json')
WAV = os.path.join(RP.STF, 'wav_stf_nt15001.rsf')

F0 = 12.3
TAUO = 1.0 / (2.0 * np.pi * F0)
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}
RHO_AR = 1e-6          # << rhomin=0.01 of the solver => vacuum
REC_DS = 5.0           # dense line: step (m)
NT_STF, DT_STF = 15001, 1e-4    # paper's STF (wav_stf_nt15001)


# as in 9.Pilot_Studies/03.extract_slice2d.py (read_rsf3d)
def read_rsf3d(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    o = lambda k: float(re.findall(r'\bo%s=([-\d.eE+]+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    arr = np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))
    return arr, (o('1'), o('2'), o('3'))


# as write_rsf2d in 03.extract_slice2d.py, generalized for origins and axis 3
def write_rsf(path, planos, d1=1.0, d2=1.0, o1=0.0, o2=0.0,
              d3=1.0, o3=0.0, label=('z', 'x', '')):
    """planos: array (nx, nz) or list of (nx, nz) — n1=z, n2=x, n3=len."""
    if isinstance(planos, np.ndarray):
        planos = [planos]
    binp = path + '@'
    with open(binp, 'wb') as f:
        for p in planos:
            p.astype('<f4').tofile(f)
    nx, nz = planos[0].shape
    with open(path, 'w') as f:
        f.write('extract_section25d\n')
        f.write('in="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=%d d1=%g o1=%g label1="%s"\n' % (nz, d1, o1, label[0]))
        f.write('n2=%d d2=%g o2=%g label2="%s"\n' % (nx, d2, o2, label[1]))
        if len(planos) > 1:
            f.write('n3=%d d3=%g o3=%g\n' % (len(planos), d3, o3))


def write_pts(path, pts):
    """sou/rec for pt2dread1: n1=2 (x,z), n2=npts."""
    arr = np.array(pts, dtype='<f4')      # (npts, 2)
    binp = path + '@'
    arr.tofile(binp)
    with open(path, 'w') as f:
        f.write('extract_section25d\n')
        f.write('in="%s"\n' % os.path.abspath(binp))
        f.write('esize=4\ndata_format="native_float"\n')
        f.write('n1=2 d1=1 o1=0\n')
        f.write('n2=%d d2=1 o2=0\n' % len(pts))
