# -*- coding: utf-8 -*-
"""
Generates wav_stf_nt15001.rsf: E2's empirical STF (2_stf/wav_stf.rsf,
n1=10001, d1=1e-4) with ZERO-PAD up to n1=15001 (1.5 s), the length of
the simulations (NT=15001). The STF support ends at ~0.7 s, so the pad
is continuous (checked below). The header has a RELATIVE in= (basename):
the file and its @ are copied side by side into each run directory.

Usage: 0.Environment/run_madagascar.sh "python3 3.Source_STF/04.make_wav_nt15001.py"
"""
import numpy as np, os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('variants')

SRC = os.path.join(RP.SIGNATURE_VARIANTS, '2_stf', 'wav_stf.rsf@')
OUT = os.path.join(RP.STF, 'wav_stf_nt15001.rsf')
N_OUT, DT = 15001, 1e-4

w = np.fromfile(SRC, dtype=np.float32)
assert w.size == 10001, w.size
assert np.isfinite(w).all()

# seam: the STF has already been windowed (Tukey) and is ZERO
# after ~0.95 s; just check that the last 5 ms are null -> continuous
# pad, no step
seam = np.abs(w[-50:])
print('max |STF| = %.3e; max |last 5 ms| = %.3e' %
      (np.abs(w).max(), seam.max()))
assert seam.max() < 1e-6 * np.abs(w).max(), 'non-null seam: check the window'

wp = np.zeros(N_OUT, dtype=np.float32)
wp[:w.size] = w
wp.tofile(OUT + '@')

with open(OUT, 'w') as f:
    f.write('in="%s@"\n' % os.path.basename(OUT))
    f.write('data_format="native_float"\nesize=4\ntype="float"\n')
    f.write('n1=%d\nd1=%g\no1=0\nlabel1="Time"\nunit1="s"\n' % (N_OUT, DT))
    f.write('n2=1\nd2=1\no2=0\nn3=1\nd3=1\no3=0\n')

print('OK: %s (n1=%d, d1=%g)' % (OUT, N_OUT, DT))

