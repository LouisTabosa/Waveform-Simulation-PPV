#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions of 7.Viscoelastic_Simulations/05.prepare_event_3d.py (3D visco
inputs for an arbitrary event).

The method is documented in that script.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import repo_paths as RP

KIT = os.path.join(RP.ELASTIC_SIM, 'batch_1m')
LOTE = RP.BASELINE_1M

F0 = 12.3
LITO_VS = {1: 2038.0, 2: 1987.0, 3: 1745.0, 4: 1866.0}

DEV = RP.MODELS
MRES = RP.MULTIRES
CONFIGS = ('L10dx10', 'L25dx25', 'L50dx50', 'L25dx10', 'L50dx10',
           'D10')


def fine_model_of(event):
    """name of the 1 m fine model (model_of from run_multires.sh)."""
    if event == '2':
        return 'Model3D'
    if event.startswith('1911_'):
        return 'Model3D_1911'
    return 'Model3D_F' + event.split('F')[-1]

# event -> (name of the paper's run in RESULTS/baseline_1m, MODELDIR)
# (same list as 4.Elastic_Simulations/01.run_baseline_1m.sh)
EVENTOS = {
    '2':        ('2', os.path.join(RP.MODELS, 'Model3D')),
    '1911_F05': ('1911_F05', os.path.join(RP.MODELS, 'Model3D_1911')),
    '1911_F06': ('1911_F06', os.path.join(RP.MODELS, 'Model3D_1911')),
    '1911_F07': ('1911_F07', os.path.join(RP.MODELS, 'Model3D_1911')),
    '1911_F08': ('1911_F08', os.path.join(RP.MODELS, 'Model3D_1911')),
    '1911_F09': ('1911_F09', os.path.join(RP.MODELS, 'Model3D_1911')),
    '1911_F10': ('1911_F10', os.path.join(RP.MODELS, 'Model3D_1911')),
    '2023_F1':  ('2023_F1', os.path.join(RP.MODELS, 'Model3D_F1')),
    '2023_F2':  ('2023_F2', os.path.join(RP.MODELS, 'Model3D_F2')),
    '2023_F3':  ('2023_F3', os.path.join(RP.MODELS, 'Model3D_F3')),
    '2023_F4':  ('2023_F4', os.path.join(RP.MODELS, 'Model3D_F4')),
    '2023_F5':  ('2023_F5', os.path.join(RP.MODELS, 'Model3D_F5')),
    '2023_F6':  ('2023_F6', os.path.join(RP.MODELS, 'Model3D_F6')),
    '2023_F8':  ('2023_F8', os.path.join(RP.MODELS, 'Model3D_F8')),
}


def parse_hdr(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: float(re.findall(r'\b%s=([-\d.eE+]+)' % k, txt)[-1])
    return dict((k, g(k)) for k in ('n1', 'd1', 'o1', 'n2', 'd2', 'o2',
                                    'n3', 'd3', 'o3'))
