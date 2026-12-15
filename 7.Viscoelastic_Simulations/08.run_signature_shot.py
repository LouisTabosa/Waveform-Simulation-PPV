#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
08.run_signature_shot.py — 3D runs of E2 (STF anchor)
============================================================================

Runs of event '2' (Model3D crop, 7 receivers). Default queue:
elast_vm0 (end-to-end gate vs rec_model
from 2 — aborts if corr<0,999) -> visco_vm1 -> elast_vm1
(~3,6 + 8,6 + 3,6 h). skip-if-done; log RUN/log_run.txt.

Usage (container):
  0.Environment/run_madagascar.sh "python3 7.Viscoelastic_Simulations/08.run_signature_shot.py --probe"
  0.Environment/run_madagascar.sh "python3 7.Viscoelastic_Simulations/08.run_signature_shot.py"
============================================================================
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'common'))
import repo_paths as RP  # noqa: E402
RP.need('solver')

RUN = os.path.join(RP.VISCO_RUNS, '2')
BIN = os.path.join(RP.SOLVER_BIN, 'sfewefd3d_visco_vac')
RECMODEL = os.path.join(RP.BASELINE_1M, '2', 'rec_model.rsf')
NT, DT = 15001, 1e-4
NR = 7
LOG = os.path.join(RUN, 'log_run.txt')

RUNS = {
    'elast_vm0': dict(vacmode=0, visco=False),
    'visco_vm0': dict(vacmode=0, visco=True),
    'elast_vm1': dict(vacmode=1, visco=False),
    'visco_vm1': dict(vacmode=1, visco=True),
}


def log(msg):
    line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def read_rsf(path):
    txt = open(path, errors='ignore').read()
    g = lambda k: int(re.findall(r'\bn%s=(\d+)' % k, txt)[-1])
    binf = re.findall(r'in="([^"]+)"', txt)[-1]
    if not os.path.isabs(binf):
        binf = os.path.join(os.path.dirname(os.path.abspath(path)), binf)
    return np.fromfile(binf, dtype='<f4').reshape(g('3'), g('2'),
                                                  g('1'))


def binf_of(dat):
    if not os.path.exists(dat):
        return None
    m = re.findall(r'in="([^"]+)"', open(dat, errors='ignore').read())
    if not m:
        return None
    # headers of the results pack are relative to their own folder
    return m[-1] if os.path.isabs(m[-1]) else os.path.join(
        os.path.dirname(os.path.abspath(dat)), m[-1])


def rss_gb(pid):
    total = 0
    pids = [pid]
    try:
        for p in os.listdir('/proc'):
            if not p.isdigit():
                continue
            try:
                st = open('/proc/%s/stat' % p).read().split()
                if int(st[3]) in pids:
                    pids.append(int(p))
            except (OSError, ValueError, IndexError):
                pass
        for p in pids:
            try:
                for ln in open('/proc/%d/status' % p):
                    if ln.startswith('VmRSS'):
                        total += int(ln.split()[1])
                        break
            except OSError:
                pass
    except OSError:
        pass
    return total / 1048576.0


def monitor(proc, dat, per_row, tag, stop_ev, out):
    t0 = time.time()
    last = (t0, 0)
    binf = None
    while not stop_ev.wait(30.0):
        r = rss_gb(proc.pid)
        out['rss_max'] = max(out.get('rss_max', 0.0), r)
        if binf is None:
            binf = binf_of(dat)
        try:
            steps = os.path.getsize(binf) // per_row if binf else 0
        except OSError:
            steps = 0
        now = time.time()
        dsteps = steps - last[1]
        sps = dsteps / (now - last[0]) if dsteps > 0 else 0.0
        last = (now, steps)
        if sps > 0:
            eta_h = (out['nt'] - steps) / sps / 3600.0
            log('  [%s] step %d/%d | %.2f steps/s | ETA %.1f h | '
                'RSS %.1f GB' % (tag, steps, out['nt'], sps, eta_h, r))
        else:
            log('  [%s] init/IO | RSS %.1f GB' % (tag, r))


def roda(tag, nt=NT, wav='wavelet.rsf', abort_on_fail=True):
    cfg = RUNS[tag]
    dat = os.path.join(RUN, 'dat_%s.rsf' % tag)
    per_row = 3 * NR * 4
    binf0 = binf_of(dat)
    if (binf0 and os.path.exists(binf0) and
            os.path.getsize(binf0) == nt * per_row and nt == NT):
        log('[%s] ready — skipping' % tag)
        return dat
    extra = 'vacmode=%d' % cfg['vacmode']
    if cfg['visco']:
        extra += (' taup=%s/taup.rsf taus=%s/taus.rsf tauo=%s/tauo.rsf'
                  % (RUN, RUN, RUN))
    cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
           '%s den=den_final.rsf ccc=ccc.rsf sou=source.rsf '
           'rec=receivers.rsf wfl=wfl_dummy_%s.rsf dabc=y snap=n '
           'verb=n jdata=1 nb=30 nbell=5 ssou=y rhomin=0.01 %s '
           '< %s > dat_%s.rsf'
           % (RUN, RUN, BIN, tag, extra, wav, tag))
    log('[%s] STARTING (nt=%d, visco=%s, vacmode=%d)'
        % (tag, nt, cfg['visco'], cfg['vacmode']))
    t0 = time.time()
    proc = subprocess.Popen(['bash', '-lc', cmd],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    stop_ev = threading.Event()
    out = dict(nt=nt)
    th = threading.Thread(target=monitor,
                          args=(proc, dat, per_row, tag, stop_ev, out))
    th.start()
    _, err = proc.communicate()
    stop_ev.set()
    th.join()
    el = time.time() - t0
    if proc.returncode != 0:
        log('[%s] FAILED (rc=%d): %s' % (tag, proc.returncode,
                                         (err or '')[-1500:]))
        sys.exit(1)
    log('[%s] DONE in %.0f s (%.2f h) | RSS max %.1f GB'
        % (tag, el, el / 3600.0, out.get('rss_max', 0.0)))

    d = np.fromfile(binf_of(dat), dtype='<f4').reshape(nt, 3, NR)
    fin = bool(np.isfinite(d).all())
    pico = float(np.abs(d).max())
    tarde = float(np.abs(d[int(0.9 * nt):]).max())
    ok = fin and (pico > 0) and (tarde <= 2.0 * pico)
    log('[%s] stability: finite=%s peak=%.3e late/peak=%.2f -> %s'
        % (tag, fin, pico, tarde / (pico + 1e-30),
           'ok' if ok else 'SUSPICIOUS'))
    if not ok and abort_on_fail:
        sys.exit('instability in %s' % tag)
    return dat


def gate_end_to_end():
    from solver2d_tools import metricas
    ours = read_rsf(os.path.join(RUN, 'dat_elast_vm0.rsf'))
    ref = read_rsf(RECMODEL)
    fs = 1.0 / DT
    cc, rr = [], []
    for i in range(min(NR, ref.shape[2])):
        for comp in range(3):
            a = ref[:, comp, i]
            if np.abs(a).max() == 0:
                continue
            c, r = metricas(a, ours[:, comp, i], fs)
            cc.append(float(c))
            rr.append(float(r))
    ok = min(cc) >= 0.999 and 0.99 <= min(rr) and max(rr) <= 1.01
    log('GATE end-to-end vs rec_model 2: corr_min=%.5f '
        'ppv=[%.4f,%.4f] -> %s'
        % (min(cc), min(rr), max(rr), 'PASS' if ok else 'FAIL'))
    with open(os.path.join(RP.VISCO_GATES, 'gate_2_short.json'),
              'w') as f:
        json.dump(dict(corr_min=float(min(cc)), ppv_min=float(min(rr)),
                       ppv_max=float(max(rr)), passa=bool(ok)),
                  f, indent=2)
    if not ok:
        sys.exit('E2 end-to-end gate FAILED — queue aborted')


def probe():
    wav = read_rsf(os.path.join(RUN, 'wavelet.rsf'))
    nt = 51
    binp = os.path.join(RUN, 'RSFDATA', 'wav_probe.rsf@')
    wav[:nt].astype('<f4').tofile(binp)
    with open(os.path.join(RUN, 'wav_probe.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=1\nd1=1\no1=0\nn2=3\nd2=1\no2=0\n')
        f.write('n3=%d\nd3=%g\no3=0\n' % (nt, DT))

    def limpa():
        hdr = os.path.join(RUN, 'dat_visco_vm1.rsf')
        b = binf_of(hdr)
        for p in (b, hdr):
            if p and os.path.exists(p):
                os.remove(p)

    limpa()
    log('PROBE E2: visco_vm1 nt=51')
    roda('visco_vm1', nt=nt, wav='wav_probe.rsf', abort_on_fail=False)
    limpa()
    log('PROBE done — GO if RSS <= 18 GB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--runs', default='elast_vm0,visco_vm1,elast_vm1')
    a = ap.parse_args()
    os.makedirs(RP.VISCO_GATES, exist_ok=True)
    if a.probe:
        probe()
        return
    fila = [r.strip() for r in a.runs.split(',') if r.strip()]
    log('QUEUE E2: %s' % ' -> '.join(fila))
    for tag in fila:
        roda(tag)
        if tag == 'elast_vm0':
            gate_end_to_end()
    log('QUEUE E2 COMPLETE.')


if __name__ == '__main__':
    main()
