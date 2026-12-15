#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
08.run_section25d.py — visco/elastic twins on the 2023_F8 section
============================================================================


Runs sfewefd2d_visco_vac on the extracted section (RESULTS/section_F8):

  visco : taup/taus/tauo from the section (SLS L=1, Qs ∝ Vs from the 2-D pilot)
  elast : taup=taus=tauo (inert memory — exact elastic, same binary)

Source: paper's STF (wav25d.rsf: sigma_zz channel; identical to the 3D
run for 2023_F8: WAV=wav_stf_nt15001 DT=1e-4 NT=15001),
ssou=y, nbell=5, dabc=y nb=30, vacuum at the topography (rhomin=0.01
default).

Outputs per twin (in section_F8/): dat_<tag>.rsf  (n1=nr, n2=2 [z,x],
n3=nt; DISPLACEMENT, like the 3D rec_model) and wfl_<tag>.rsf (snapshots,
jsnap=500).

Expected cost: 636x359+sponge grid, nt=15001 — minutes per twin (scale
of the 34 the 2-D pilot runs).

Usage (container):
  0.Environment/run_madagascar.sh "python3 9.Pilot_Studies/08.run_section25d.py"
============================================================================
"""
import argparse
import json
import os
import re
import subprocess

import numpy as np
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')

BIN = os.path.join(RP.SOLVER_BIN, 'sfewefd2d_visco_vac')

_ap = argparse.ArgumentParser()
_ap.add_argument('--sec', default='section_F8')
_ap.add_argument('--runs', default='elast,visco,elast_v1,visco_v1')
_ap.add_argument('--nb', type=int, default=30)      # sponge cells
_ap.add_argument('--nosnap', action='store_true')   # no wfl (fine dx)
ARGS = _ap.parse_args()
SEC = os.path.join(RP.PILOT_RESULTS, ARGS.sec)

NB, NBELL, JSNAP = ARGS.nb, 5, 500


def read_dat(path):
    """dat: (n1=nr, n2=2, n3=nt) -> array (nt, 2, nr)."""
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'), g('1'))


def pronto(path):
    """exists AND has a valid header (a previous abort does not count)."""
    return os.path.exists(path) and 'in="' in open(
        path, errors='ignore').read()


def run_one(tag, taup, taus, tauo, vacmode):
    dat = os.path.join(SEC, 'dat_%s.rsf' % tag)
    if pronto(dat):
        print('%s: already exists — skipped' % tag)
        return dat
    env = dict(os.environ)
    env['DATAPATH'] = SEC + os.sep
    snap = ('snap=y jsnap=%d wfl=%s/wfl_%s.rsf'
            % (JSNAP, SEC, tag)) if not ARGS.nosnap else 'snap=n'
    cmd = ('%s < %s/wav25d.rsf ccc=%s/ccc.rsf den=%s/den.rsf '
           'sou=%s/sou.rsf rec=%s/rec.rsf '
           'taup=%s/%s taus=%s/%s tauo=%s/%s vacmode=%d '
           'ssou=y dabc=y free=n nb=%d nbell=%d verb=y '
           '%s > %s'
           % (BIN, SEC, SEC, SEC, SEC, SEC,
              SEC, taup, SEC, taus, SEC, tauo, vacmode,
              NB, NBELL, snap, dat))
    print('>>', tag)
    subprocess.run(cmd, shell=True, check=True, env=env, cwd=SEC)
    return dat


def main():
    assert os.path.exists(BIN), \
        'compile first: bash 6.Solver_Verification/src/build.sh'
    par = json.load(open(os.path.join(SEC, 'par.json')))
    print('section %s: %dx%d, nt=%d, %d receivers'
          % (par['evento'], par['ns'], par['nz'], par['nt'], par['n_rec']))

    # vacmode=0 (clamped air): same family as the paper's 3D -> gate V4
    #   and visco/elastic ratio within the chain's family;
    # vacmode=1 (free-traction air): physically correct surface (V1:
    #   identical to the stock's free=y on a flat surface) -> production
    #   vs field.
    todos = {'elast': ('tauo.rsf', 'tauo.rsf', 'tauo.rsf', 0),
             'visco': ('taup.rsf', 'taus.rsf', 'tauo.rsf', 0),
             'elast_v1': ('tauo.rsf', 'tauo.rsf', 'tauo.rsf', 1),
             'visco_v1': ('taup.rsf', 'taus.rsf', 'tauo.rsf', 1)}
    runs = [(k,) + todos[k] for k in ARGS.runs.split(',')]
    for tag, tp, ts, to, vm in runs:
        dat = run_one(tag, tp, ts, to, vm)
        d = read_dat(dat)
        assert np.isfinite(d).all(), '%s: NaN/Inf (unstable!)' % tag
        uz = d[:, 0, :par['n_estacoes']]
        print('   %s: max|uz| stations = %.3e (finite ✓)'
              % (tag, np.abs(uz).max()))
    print('✓ twins completed in %s' % SEC)


if __name__ == '__main__':
    main()
