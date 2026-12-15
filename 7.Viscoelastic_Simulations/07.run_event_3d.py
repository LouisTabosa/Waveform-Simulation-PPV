#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
07.run_event_3d.py — 3D visco runs of an arbitrary event
============================================================================

Default queue:
  gate  = SHORT elast_vm0 (nt=3001) compared to the first samples of
          the paper's rec_model (corr>=0,999, PPV 0,99-1,01) — validates
          den/ccc/source/receivers/geometry at ~20% of the cost of
          the full elastic; ABORTS the queue if it fails;
  visco_vm1 = production (elastic reference = paper's rec_model vm0,
          already on disk).
skip-if-done; log RESULTS/runs/<EVENT>/log_run.txt.

Usage (container):
  0.Environment/run_madagascar.sh
    "python3 7.Viscoelastic_Simulations/07.run_event_3d.py --event 2023_F5 --probe"
  0.Environment/run_madagascar.sh
    "python3 7.Viscoelastic_Simulations/07.run_event_3d.py --event 1911_F06"

Resolution factorial: --config <cfg> runs the coarse grid prepared by
prepare --config (run in runs/<ev>__<cfg>; gate vs the RESULTS/multires
rec_model via par3d['recmodel']).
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

BIN = os.path.join(RP.SOLVER_BIN, 'sfewefd3d_visco_vac')
LOTE = RP.BASELINE_1M
NT, DT = 15001, 1e-4
GATE_NT = 3001

RUNS = {
    'elast_vm0': dict(vacmode=0, visco=False),
    'visco_vm0': dict(vacmode=0, visco=True),
    'elast_vm1': dict(vacmode=1, visco=False),
    'visco_vm1': dict(vacmode=1, visco=True),
}

# globals filled in main() from --event
EVENT = RUN = RECMODEL = LOG = None
NR = 0

NBELL = 5   # source bell in cells; main() reads par3d.json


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
            log('  [%s/%s] step %d/%d | %.2f steps/s | ETA %.1f h | '
                'RSS %.1f GB' % (EVENT, tag, steps, out['nt'], sps,
                                 eta_h, r))
        else:
            log('  [%s/%s] init/IO | RSS %.1f GB' % (EVENT, tag, r))


def trunca_wav(nome, nt):
    wav = read_rsf(os.path.join(RUN, 'wavelet.rsf'))
    binp = os.path.join(RUN, 'RSFDATA', nome + '.rsf@')
    wav[:nt].astype('<f4').tofile(binp)
    with open(os.path.join(RUN, nome + '.rsf'), 'w') as f:
        f.write('in="%s"\n' % binp)
        f.write('data_format="native_float"\nesize=4\ntype="float"\n')
        f.write('n1=1\nd1=1\no1=0\nn2=3\nd2=1\no2=0\n')
        f.write('n3=%d\nd3=%g\no3=0\n' % (nt, DT))
    return nome + '.rsf'


def roda(tag, nt=NT, wav='wavelet.rsf', dat_name=None,
         abort_on_fail=True):
    cfg = RUNS[tag]
    stem = dat_name or ('dat_%s' % tag)
    dat = os.path.join(RUN, stem + '.rsf')
    per_row = 3 * NR * 4
    binf0 = binf_of(dat)
    if (binf0 and os.path.exists(binf0) and
            os.path.getsize(binf0) == nt * per_row):
        log('[%s/%s] ready — skipping' % (EVENT, stem))
        return dat
    extra = 'vacmode=%d' % cfg['vacmode']
    if cfg['visco']:
        extra += (' taup=%s/taup.rsf taus=%s/taus.rsf tauo=%s/tauo.rsf'
                  % (RUN, RUN, RUN))
    cmd = ('cd %s && export DATAPATH=%s/RSFDATA/ && '
           '%s den=den_final.rsf ccc=ccc.rsf sou=source.rsf '
           'rec=receivers.rsf wfl=wfl_dummy_%s.rsf dabc=y snap=n '
           'verb=n jdata=1 nb=30 nbell=%d ssou=y rhomin=0.01 %s '
           '< %s > %s.rsf'
           % (RUN, RUN, BIN, stem, NBELL, extra, wav, stem))
    log('[%s/%s] STARTING (nt=%d, visco=%s, vacmode=%d)'
        % (EVENT, stem, nt, cfg['visco'], cfg['vacmode']))
    t0 = time.time()
    proc = subprocess.Popen(['bash', '-lc', cmd],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    stop_ev = threading.Event()
    out = dict(nt=nt)
    th = threading.Thread(target=monitor,
                          args=(proc, dat, per_row, stem, stop_ev, out))
    th.start()
    _, err = proc.communicate()
    stop_ev.set()
    th.join()
    el = time.time() - t0
    if proc.returncode != 0:
        log('[%s/%s] FAILED (rc=%d): %s' % (EVENT, stem,
                                            proc.returncode,
                                            (err or '')[-1500:]))
        sys.exit(1)
    log('[%s/%s] DONE in %.0f s (%.2f h) | RSS max %.1f GB'
        % (EVENT, stem, el, el / 3600.0, out.get('rss_max', 0.0)))

    d = np.fromfile(binf_of(dat), dtype='<f4').reshape(nt, 3, NR)
    fin = bool(np.isfinite(d).all())
    pico = float(np.abs(d).max())
    tarde = float(np.abs(d[int(0.9 * nt):]).max())
    ok = fin and (pico > 0) and (tarde <= 2.0 * pico)
    log('[%s/%s] stability: finite=%s peak=%.3e late/peak=%.2f '
        '-> %s' % (EVENT, stem, fin, pico, tarde / (pico + 1e-30),
                   'ok' if ok else 'SUSPICIOUS'))
    if not ok and abort_on_fail:
        sys.exit('instability in %s/%s' % (EVENT, stem))
    return dat


def gate_short():
    """elast_vm0 nt=GATE_NT vs the first samples of rec_model."""
    outj = os.path.join(RP.VISCO_GATES, 'gate_%s_short.json' % EVENT)
    if os.path.exists(outj) and json.load(open(outj)).get('passa'):
        log('[%s/gate] already PASSED — skipping' % EVENT)
        return
    wav = trunca_wav('wav_gate', GATE_NT)
    roda('elast_vm0', nt=GATE_NT, wav=wav, dat_name='dat_gate',
         abort_on_fail=False)
    from solver2d_tools import metricas
    ours = read_rsf(os.path.join(RUN, 'dat_gate.rsf'))
    ref = read_rsf(RECMODEL)[:GATE_NT]
    fs = 1.0 / DT
    gmax = float(np.abs(ref).max())
    cc, rr, usados = [], [], 0
    for i in range(NR):
        for comp in range(3):
            a = ref[:, comp, i]
            if np.abs(a).max() < 1e-9 * gmax:
                continue
            c, r = metricas(a, ours[:, comp, i], fs)
            cc.append(float(c))
            rr.append(float(r))
            usados += 1
    ok = min(cc) >= 0.999 and 0.99 <= min(rr) and max(rr) <= 1.01
    log('[%s] SHORT GATE vs rec_model (nt=%d, %d traces): '
        'corr_min=%.5f ppv=[%.4f,%.4f] -> %s'
        % (EVENT, GATE_NT, usados, min(cc), min(rr), max(rr),
           'PASS' if ok else 'FAIL'))
    with open(outj, 'w') as f:
        json.dump(dict(evento=EVENT, gate_nt=GATE_NT, tracos=usados,
                       corr_min=float(min(cc)), ppv_min=float(min(rr)),
                       ppv_max=float(max(rr)), passa=bool(ok)),
                  f, indent=2)
    if not ok:
        sys.exit('short gate %s FAILED — queue aborted' % EVENT)


def probe():
    nt = 51
    wav = trunca_wav('wav_probe', nt)

    def limpa():
        hdr = os.path.join(RUN, 'dat_probe.rsf')
        b = binf_of(hdr)
        for p in (b, hdr):
            if p and os.path.exists(p):
                os.remove(p)

    limpa()
    log('PROBE %s: visco_vm1 nt=51' % EVENT)
    roda('visco_vm1', nt=nt, wav=wav, dat_name='dat_probe',
         abort_on_fail=False)
    limpa()
    log('PROBE done — GO if RSS <= 18 GB')


def main():
    global EVENT, RUN, RECMODEL, LOG, NR, NBELL
    ap = argparse.ArgumentParser()
    ap.add_argument('--event', required=True)
    ap.add_argument('--config', default=None,
                    help='coarse config (resolution factorial)')
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--runs', default='gate,visco_vm1')
    ap.add_argument('--run-name', default=None,
                    help='name of the run directory in RESULTS/runs/ (for '
                         'example <event>__fold_sem_B); omitted = <event> '
                         'or <event>__<config>')
    a = ap.parse_args()
    EVENT = a.event if not a.config else '%s__%s' % (a.event,
                                                     a.config)
    if a.run_name:
        EVENT = a.run_name
    RUN = os.path.join(RP.VISCO_RUNS, EVENT)
    par3 = json.load(open(os.path.join(RUN, 'par3d.json')))
    NR = len(par3['receptores'])
    NBELL = int(par3.get('nbell', 5))
    RECMODEL = par3.get('recmodel') or os.path.join(
        LOTE, par3['run_artigo'], 'rec_model.rsf')
    if not os.path.isabs(RECMODEL):
        # shipped par3d.json files carry repo-relative paths
        RECMODEL = os.path.join(RP.ROOT, RECMODEL)
    LOG = os.path.join(RUN, 'log_run.txt')
    os.makedirs(RP.VISCO_GATES, exist_ok=True)
    if a.probe:
        probe()
        return
    fila = [r.strip() for r in a.runs.split(',') if r.strip()]
    log('QUEUE %s: %s (NR=%d)' % (EVENT, ' -> '.join(fila), NR))
    for tag in fila:
        if tag == 'gate':
            gate_short()
        else:
            roda(tag)
    log('QUEUE %s COMPLETE.' % EVENT)


if __name__ == '__main__':
    main()
