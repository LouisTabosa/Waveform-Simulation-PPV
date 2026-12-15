#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
copy of pyfk with the EXACT complex modulus of the SLS

pyfk (Zhu & Rivera 2002) applies attenuation as constant Q with the
Futterman dispersion (reference 1 Hz):
    v(w) = v (1 + [ln(w/2pi)/pi + i/2] / Q).
The solver uses one SLS (Zener) per channel, M(w) = M_R (1+iw te)/(1+iw ts),
whose Q equals Q0 only at F0. Comparing the two would measure the
difference in rheology, not the numerical error.

In this copy, a layer with Q < 0 gets the complex velocity
    v(w) = v_R sqrt[(1 + i w te) / (1 + i w ts)],
and the shear modulus of the propagator matrices (REAL in the original
code even with Q) becomes the complex
    mu(w) = mu_R (1 + i w te)/(1 + i w ts),
consistent with the wavenumber (mu ks = rho w^2), as the correspondence
principle requires. The source coefficients of a force ('sf') do not
depend on mu; those of 'dc'/'ep' do, so the SLS is used with forces only
(05.compute_references.py refuses the rest). te = ts (1 + 2/(|Q| - 1)) and
ts = 1/(2 pi F0), the formulas of 05.prepare_event_3d.py, evaluated at the
complex frequency w = omega - i sigma of pyfk (analytic continuation).
Q > 0 keeps the original behaviour. The time convention of pyfk is that of
the solver, so the sign of the imaginary part does not change.

Needs pyfk 0.3.0, cython, numpy and a C compiler on the host (see
0.Environment/requirements_benchmarks.txt). Output:
6.Solver_Verification/_pyfk_sls/pyfk. Gate: with Q > 0 the result is
identical to the installed pyfk (05.compute_references.py --portao).
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402

DEST = os.path.join(RP.SOLVER, '_pyfk_sls')

ORIG = ("""            kp_list_each_rank[ik-wc1+1, idep] = (w /
                                                 (vp[idep] * (1. + att / qp[idep])))**2
            ks_list_each_rank[ik-wc1+1, idep] = (w /
                                                 (vs[idep] * (1. + att / qs[idep])))**2""")
NOVO = ("""            if qp[idep] < 0:
                fac = csqrt((1. + 1j * w * _ts * (1. + 2. / (-qp[idep] - 1.)))
                            / (1. + 1j * w * _ts))
                kp_list_each_rank[ik-wc1+1, idep] = (w / (vp[idep] * fac))**2
            else:
                kp_list_each_rank[ik-wc1+1, idep] = (w /
                                                     (vp[idep] * (1. + att / qp[idep])))**2
            if qs[idep] < 0:
                fac = csqrt((1. + 1j * w * _ts * (1. + 2. / (-qs[idep] - 1.)))
                            / (1. + 1j * w * _ts))
                ks_list_each_rank[ik-wc1+1, idep] = (w / (vs[idep] * fac))**2
                muc_list[ik-wc1+1, idep] = mu[idep] * fac * fac
            else:
                ks_list_each_rank[ik-wc1+1, idep] = (w /
                                                     (vs[idep] * (1. + att / qs[idep])))**2
                muc_list[ik-wc1+1, idep] = mu[idep]""")
DECL_ORIG = "        double ztemp, k, kc2, omega, z, aj0, aj1, aj2, filtering, phi"
DECL_NOVO = DECL_ORIG + "\n        double complex fac"
TROCAS = [
    # list of complex mu per frequency
    ("""        double complex[:, ::1] ks_list = np.zeros((nfft2-wc1+1, len(thickness)), dtype=complex)\n""",
     """        double complex[:, ::1] ks_list = np.zeros((nfft2-wc1+1, len(thickness)), dtype=complex)\n"""
     """        double complex[:, ::1] muc_list = np.zeros((nfft2-wc1+1, len(thickness)), dtype=complex)\n"""),
    # kernel call
    ("""            mu,\n            si,\n""",
     """            muc_list[ik-wc1+1, :],\n            si,\n"""),
    # signature and variable of the kernel
    ("""                 double[:] mu, double[:, :] si, double[:] thickness, int src_type""",
     """                 double complex[:] mu, double[:, :] si, double[:] thickness, int src_type"""),
    ("""        double kd, mu2\n""",
     """        double kd\n        double complex mu2\n"""),
    # helper functions
    ("""double complex r, double mu2, double complex[:, ::1] temppp""",
     """double complex r, double complex mu2, double complex[:, ::1] temppp"""),
]
TROCAS_TODAS = [("double mu2):", "double complex mu2):")]

GLOBAL = '''
cdef double _ts = 1.0 / (2.0 * pi * 12.3)


def set_sls_f0(double f0):
    """F0 (Hz) of the SLS of layers with Q < 0: ts = 1/(2 pi F0)."""
    global _ts
    _ts = 1.0 / (2.0 * pi * f0)

'''


def main():
    import pyfk
    src = os.path.dirname(pyfk.__file__)
    if os.path.isdir(DEST):
        shutil.rmtree(DEST)
    pk = os.path.join(DEST, 'pyfk')
    shutil.copytree(src, pk, ignore=shutil.ignore_patterns(
        '__pycache__', 'tests', 'waveform_integration*.so'))
    pyx = os.path.join(pk, 'gf', 'waveform_integration.pyx')
    txt = open(pyx).read()
    for a, b in [(ORIG, NOVO), (DECL_ORIG, DECL_NOVO)] + TROCAS:
        assert txt.count(a) == 1, 'kernel snippet not found: %r' % a
        txt = txt.replace(a, b)
    for a, b in TROCAS_TODAS:
        assert txt.count(a) == 4, 'expected 4 helpers with mu2: %r' % a
        txt = txt.replace(a, b)
    marca = 'def _waveform_integration('
    i = txt.index(marca)
    txt = txt[:i] + GLOBAL + txt[i:]
    open(pyx, 'w').write(txt)

    setup = os.path.join(DEST, '_setup.py')
    open(setup, 'w').write('''
import numpy, os
from setuptools import setup, Extension
from Cython.Build import cythonize
ext = Extension('pyfk.gf.waveform_integration',
                ['pyfk/gf/waveform_integration.pyx'],
                include_dirs=[numpy.get_include()])
setup(ext_modules=cythonize([ext], language_level=3,
      compile_time_env={'PYFK_USE_MPI': '0'}), script_args=['build_ext', '--inplace'])
''')
    r = subprocess.run([sys.executable, '_setup.py'], cwd=DEST,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit('compilation failed:\n' + r.stderr[-3000:])
    sys.path.insert(0, DEST)
    import importlib
    for m in [m for m in sys.modules if m.startswith('pyfk')]:
        del sys.modules[m]
    wi = importlib.import_module('pyfk.gf.waveform_integration')
    assert wi.__file__.startswith(DEST), wi.__file__
    wi.set_sls_f0(12.3)
    print('pyfk-SLS compiled in %s' % os.path.dirname(wi.__file__))


if __name__ == '__main__':
    main()
