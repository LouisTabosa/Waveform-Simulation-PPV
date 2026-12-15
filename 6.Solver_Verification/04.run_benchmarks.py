#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
runs the solver on the models of 03.prepare_benchmarks.py

Same command line as production (07.run_event_3d.py): dabc=y nb=30
rhomin=0.01 jdata=1, with nbell and ssou from par_bench.json. Runs:
  vm0, vm1              elastic, clamped air / traction-free surface
  visco_vm0, visco_vm1  SLS (only if the model has taup/taus/tauo)
Default: cases with a surface -> vm0,vm1 (+ visco_* for camada);
         sls -> vm0 (elastic, control) and visco_vm0.
Skips complete results. Records time and maximum RSS in dat_<tag>.json.

Usage (container):
  0.Environment/run_madagascar.sh "python3 \
      6.Solver_Verification/04.run_benchmarks.py --run lamb_dx5"
  --todos runs everything prepared, from the smallest to the largest;
  --max-mc limits the size in million cells.
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')

import benchmark_lib as B  # noqa: E402


def padrao(nome, par):
    """the traces that the article uses in each case"""
    if nome.startswith('sls_mzz'):
        return ['vm0']
    if par['caso'] == 'sls':
        return ['vm0', 'visco_vm0']
    if par['caso'] == 'camada':
        return ['vm1', 'visco_vm1']
    if nome.startswith('lamb_mzz') or nome.endswith('_e150'):
        return ['vm1']
    return ['vm0', 'vm1']


def roda(nome, tag):
    run = os.path.join(B.RUNS, nome)
    par = B.le_par(run)
    nr = len(par['receptores_m'])
    dat = os.path.join(run, 'dat_%s.rsf' % tag)
    binp = os.path.join(run, 'RSFDATA', 'dat_%s.rsf@' % tag)
    esperado = par['nt'] * 3 * nr * 4
    # run here (RSFDATA/) or unpacked from the results pack (run folder)
    if any(os.path.exists(b) and os.path.getsize(b) == esperado
           for b in (binp, dat + '@')):
        print('[%s/%s] done, skipping' % (nome, tag))
        return
    visco = tag.startswith('visco')
    if visco and not os.path.exists(os.path.join(run, 'taup.rsf')):
        sys.exit('%s: no taup.rsf for %s' % (nome, tag))
    vac = 1 if tag.endswith('vm1') else 0
    extra = 'vacmode=%d' % vac
    if visco:
        extra += ' taup=taup.rsf taus=taus.rsf tauo=tauo.rsf'
    cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
           '%s den=den.rsf ccc=ccc.rsf sou=source.rsf rec=receivers.rsf '
           'wfl=wfl_dummy_%s.rsf dabc=y snap=n verb=n jdata=1 nb=%d '
           'nbell=%d ssou=%s rhomin=0.01 %s < wavelet.rsf > dat_%s.rsf'
           % (run, run, B.BIN, tag, par['nb'], par['nbell'],
              'y' if par['ssou'] else 'n', extra, tag))
    print('[%s/%s] running (%.2f Mc)...' % (nome, tag,
                                           par['mcel_com_borda']),
          flush=True)
    t0 = time.time()
    r = subprocess.run(['bash', '-lc', cmd], capture_output=True,
                       text=True)
    el = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576.0
    if r.returncode != 0:
        sys.exit('[%s/%s] FAILED: %s' % (nome, tag, r.stderr[-1500:]))
    if os.path.getsize(binp) != esperado:
        sys.exit('[%s/%s] wrong size' % (nome, tag))
    with open(os.path.join(run, 'dat_%s.json' % tag), 'w') as f:
        json.dump(dict(tag=tag, segundos=round(el, 1),
                       rss_max_gb_aprox=round(rss, 2),
                       threads=os.environ.get('OMP_NUM_THREADS')), f)
    print('[%s/%s] ok in %.0f s (max RSS ~%.1f GB)' % (nome, tag, el, rss),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', default=[])
    ap.add_argument('--todos', action='store_true')
    ap.add_argument('--max-mc', type=float, default=1e9)
    ap.add_argument('--tags', default=None,
                    help='list; the default depends on the case')
    a = ap.parse_args()
    nomes = list(a.run)
    if a.todos:
        tam = []
        for n in sorted(os.listdir(B.RUNS)):
            p = os.path.join(B.RUNS, n, 'par_bench.json')
            if os.path.exists(p):
                tam.append((json.load(open(p))['mcel_com_borda'], n))
        nomes += [n for mc, n in sorted(tam) if mc <= a.max_mc]
    for nome in nomes:
        par = B.le_par(os.path.join(B.RUNS, nome))
        tags = a.tags.split(',') if a.tags else padrao(nome, par)
        for tag in tags:
            roda(nome, tag)


if __name__ == '__main__':
    main()
