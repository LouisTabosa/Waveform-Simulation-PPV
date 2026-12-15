#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 9.Pilot_Studies/17.analyze_reference_event.py (analysis of the
2023_F8 3D twins).

The method is documented in that script.
"""
import json
import os
import re
import sys

import numpy as np
import repo_paths as RP

from qshift import tstar_sr, tstar_cfs_match                 # noqa: E402
from tstar_estimators import janela_grupo, env                    # noqa: E402
from loao_chain import band_filter, centroid      # noqa: E402
from stf_transfer import load_field, corr_frozen             # noqa: E402

RUN = os.path.join(RP.VISCO_RUNS, '2023_F8')
EVJSON = RP.EVENTS_JSON
DT = 1e-4
NR = 132
TAGS = ('elast_vm0', 'visco_vm0', 'elast_vm1', 'visco_vm1')


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'),
                                                  g('1'))


def on_field(sv, t3, fd):
    """Replicates syn_V_on_field from stf_transfer for OUR trace:
    interp on the field's clock, lag via envelope in [0; 0,8 s],
    window = support of the synthetic. (corr afterwards via
    corr_frozen.)"""
    sV = np.interp(fd['t'], t3, sv, left=0.0, right=0.0)
    fs = fd['fs']
    ef, es = env(fd['V']), env(sV)
    xc = np.correlate(ef - ef.mean(), es - es.mean(), 'full')
    lags = np.arange(len(xc)) - (len(es) - 1)
    ok = (lags >= 0) & (lags <= int(0.8 * fs))
    lag = int(lags[ok][np.argmax(xc[ok])])
    sh = np.zeros_like(sV)
    sh[lag:] = sV[:len(sV) - lag]
    dur = t3[-1]
    m = (fd['t'] >= lag / fs) & (fd['t'] <= lag / fs + dur)
    return fd['V'][m], sh[m], fs
