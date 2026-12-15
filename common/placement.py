#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
placement: utilities of the geometry control
============================================================================

Reads the effective geometries (1-m and coarse grids), writes sources and
receivers in the format of the solver and copies the model headers of a
base run without duplicating binaries.
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

import event_inputs as PREP  # noqa: E402

MRES = PREP.MRES
LOTE = PREP.LOTE
# configurations with push-down (D10 uses the sampling without push-down and
# the same bell in cells: it stays out of the control)
CONFIGS_GEO = ('L10dx10', 'L25dx10', 'L50dx10', 'L25dx25', 'L50dx50')
DX_DE = {'L10dx10': 10.0, 'L25dx10': 10.0, 'L50dx10': 10.0,
         'L25dx25': 25.0, 'L50dx50': 50.0}
BELL_FIXO_M = 50.0      # footprint of the default bell at dx=10
RHOMIN = 0.01


def geo_fina(evento):
    run_art, _ = PREP.EVENTOS[evento]
    return json.load(open(os.path.join(LOTE, run_art,
                                       'geometry_effective.json')))


def geo_grossa(evento, cfg):
    return json.load(open(os.path.join(MRES, '%s__%s' % (evento, cfg),
                                       'geometry_effective.json')))


def xyz(p):
    return [float(p['x_m']), float(p['y_m']), float(p['z_m'])]


def ultimo_in(hdr):
    return re.findall(r'in="([^"]+)"',
                      open(hdr, errors='ignore').read())[-1]


def copia_cabecalhos(base, run, nomes=('den_final', 'ccc', 'wavelet')):
    """copies the headers; a relative in= becomes absolute (base binary)."""
    for nome in nomes:
        src = os.path.join(base, nome + '.rsf')
        txt = open(src, errors='ignore').read()
        b = ultimo_in(src)
        if not os.path.isabs(b):
            ab = os.path.join(base, b)
            txt = txt.replace('in="%s"' % b, 'in="%s"' % ab)
        open(os.path.join(run, nome + '.rsf'), 'w').write(txt)


def escreve_pontos(run, fonte_m, recs_m):
    os.makedirs(os.path.join(run, 'RSFDATA'), exist_ok=True)
    for nome, arr, eixos in (
            ('source', np.asarray(fonte_m, float).reshape(1, 3),
             'n1=3\nd1=1\no1=0\n'),
            ('receivers', np.asarray(recs_m, float),
             'n1=3\nd1=1\no1=0\nn2=%d\nd2=1\no2=0\n' % len(recs_m))):
        binp = os.path.join(run, 'RSFDATA', nome + '.rsf@')
        (arr / 1000.0).astype('<f4').tofile(binp)
        with open(os.path.join(run, nome + '.rsf'), 'w') as f:
            f.write('in="%s"\ndata_format="native_float"\nesize=4\n'
                    'type="float"\n%s' % (binp, eixos))


class Densidade:
    """den_final (z, x, y) as a memmap, to test the trilinear stencil."""

    def __init__(self, hdr):
        h = PREP.parse_hdr(hdr)
        self.n = (int(h['n1']), int(h['n2']), int(h['n3']))
        self.o = (h['o1'] * 1e3, h['o2'] * 1e3, h['o3'] * 1e3)
        self.d = (h['d1'] * 1e3, h['d2'] * 1e3, h['d3'] * 1e3)
        b = ultimo_in(hdr)
        if not os.path.isabs(b):
            b = os.path.join(os.path.dirname(hdr), b)
        self.a = np.memmap(b, dtype='<f4', mode='r',
                           shape=self.n[::-1])          # (y, x, z)

    def em_rocha(self, x, y, z):
        f = [(z - self.o[0]) / self.d[0], (x - self.o[1]) / self.d[1],
             (y - self.o[2]) / self.d[2]]
        for v, n in zip(f, self.n):
            if not 0 <= v <= n - 1:
                return False
        for iz in {int(np.floor(f[0])), int(np.ceil(f[0]))}:
            for ix in {int(np.floor(f[1])), int(np.ceil(f[1]))}:
                for iy in {int(np.floor(f[2])), int(np.ceil(f[2]))}:
                    if self.a[iy, ix, iz] <= RHOMIN:
                        return False
        return True

    def profundidade_ar(self, x, y, z):
        """how many metres above z the first air cell is, in the nearest
        column (diagnostic only)."""
        ix = int(round((x - self.o[1]) / self.d[1]))
        iy = int(round((y - self.o[2]) / self.d[2]))
        col = np.asarray(self.a[iy, ix, :])
        rocha = np.nonzero(col > RHOMIN)[0]
        if len(rocha) == 0:
            return None
        topo = self.o[0] + (rocha[0] - 0.5) * self.d[0]
        return float(z - topo)

    def empurra(self, x, y, z, passo=0.5, max_passos=200):
        z0 = z
        k = 0
        while not self.em_rocha(x, y, z) and k < max_passos:
            z += passo
            k += 1
        if k >= max_passos:
            raise RuntimeError('no rock below (%.1f, %.1f)' % (x, y))
        return z, z - z0


def salva_par3d(run, par):
    with open(os.path.join(run, 'par3d.json'), 'w') as f:
        json.dump(par, f, indent=2, ensure_ascii=False)
