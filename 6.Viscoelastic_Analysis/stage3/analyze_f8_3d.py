#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
analyze_f8_3d.py — Stage 3: analysis of the 2023_F8 3D twins
============================================================================

Four questions (Stage 3 plan):
 A) Does the 3D visco/elastic ratio (per station and PPV(s) on the
    dense line) match the SAME ratio from the 2.5D twins? (end-to-end
    test of the 2.5D shortcut; source plateau reported separately,
    dense line 25-80 m)
 B) Does the 3D visco improve the link with the FIELD? (corr V and
    spectral centroid per station, frozen chain — no absolute
    amplitude, as in the paper)
 C) Does the t* of the 3D twins (SR and CFS-match, group window)
    reproduce the 2.5D t*(s) and the t*_ray?
 D) vm1 vs vm0 at full scale: how much does the frozen-vacuum
    suppress the surface (closes the flag from the project notes
    (not distributed) with numbers)?

Outputs: RESULTS/stage3/data/analyze_f8_3d.json
        RESULTS/stage3/figs/analyze_f8_3d.png
Usage (container): 0.Environment/run_madagascar.sh
  "python3 6.Viscoelastic_Analysis/stage3/analyze_f8_3d.py"
============================================================================
"""
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VE = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROJ = os.path.abspath(os.path.join(VE, '..'))
sys.path.insert(0, os.path.join(VE, 'stage2'))
sys.path.insert(0, VE)
sys.path.insert(0, os.path.join(PROJ, '5.Elastic_Analysis'))
from qshift import tstar_sr, tstar_cfs_match                 # noqa: E402
from q_sr_vs_cfs import janela_grupo, env                    # noqa: E402
from stage0_futterman_loao import band_filter, centroid      # noqa: E402
from stf_transfer import load_field, corr_frozen             # noqa: E402

E3 = os.path.join(VE, 'RESULTS', 'stage3')
RUN = os.path.join(E3, 'runs', '2023_F8')
SEC2 = os.path.join(VE, 'RESULTS', 'stage2')
EVJSON = os.path.join(PROJ, '1.Data', 'RESULTS', 'events.json')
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


def main():
    os.makedirs(os.path.join(E3, 'figs'), exist_ok=True)
    par3 = json.load(open(os.path.join(RUN, 'par3d.json')))
    recs = par3['receptores']
    fs = 1.0 / DT
    dats = {t: read_rsf(os.path.join(RUN, 'dat_%s.rsf' % t))
            for t in TAGS}                       # (nt, 3=[z,x,y], 132)

    def vel(tag, comp, i):
        return np.gradient(dats[tag][:, comp, i], DT)

    def vee(tag, i):                             # V = -vz, band 2-40
        return band_filter(-vel(tag, 0, i), fs)

    dens = [(i, m) for i, m in enumerate(recs) if m['tipo'] == 'densa']
    s_all = np.array([m['along_m'] for _, m in dens])

    # ================= A) visco/elastic ratio =========================
    ppv = {t: np.array([np.abs(vee(t, i)).max() for i, _ in dens])
           for t in TAGS}
    raz3 = {vm: ppv['visco_' + vm] / ppv['elast_' + vm]
            for vm in ('vm0', 'vm1')}
    mpl = (s_all >= 25) & (s_all <= 80)
    plato3 = {vm: float(np.median(raz3[vm][mpl])) for vm in raz3}

    # 2.5D: vm1 ready in the stage2 JSON; vm0 recomputed from the dats
    a25 = json.load(open(os.path.join(
        SEC2, 'data', 'analyze_section25d.json')))['linha_densa']
    s25 = np.array(a25['s_m'])
    raz25_vm1 = np.array(a25['razao_visco_elast'])
    par2 = json.load(open(os.path.join(SEC2, 'section_F8', 'par.json')))
    d2e = read_rsf(os.path.join(SEC2, 'section_F8', 'dat_elast.rsf'))
    d2v = read_rsf(os.path.join(SEC2, 'section_F8', 'dat_visco.rsf'))
    s25v0, raz25_vm0 = [], []
    for i, m in enumerate(par2['receptores']):
        if m['tipo'] != 'densa' or abs(m['along_m']) < 20:
            continue
        ve = band_filter(-np.gradient(d2e[:, 0, i], DT), fs)
        vv = band_filter(-np.gradient(d2v[:, 0, i], DT), fs)
        s25v0.append(m['along_m'])
        raz25_vm0.append(float(np.abs(vv).max() / np.abs(ve).max()))
    s25v0 = np.array(s25v0)
    raz25_vm0 = np.array(raz25_vm0)

    # dex 3D vs 2.5D at common s (>=25 m), with and without plateau removed
    comp_raz = {}
    for vm, s2, r2 in (('vm1', s25, raz25_vm1),
                       ('vm0', s25v0, raz25_vm0)):
        m3 = s_all >= 25
        r2i = np.interp(s_all[m3], s2, r2)
        m2pl = (s2 >= 25) & (s2 <= 80)
        plato2 = float(np.median(r2[m2pl]))
        dex_raw = np.log10(raz3[vm][m3] / r2i)
        dex_nrm = np.log10((raz3[vm][m3] / plato3[vm]) / (r2i / plato2))
        comp_raz[vm] = dict(
            plato_3d=round(plato3[vm], 3), plato_25d=round(plato2, 3),
            dex_raw_med=round(float(np.median(dex_raw)), 3),
            dex_raw_med_abs=round(float(np.median(np.abs(dex_raw))), 3),
            dex_norm_med=round(float(np.median(dex_nrm)), 3),
            dex_norm_med_abs=round(float(np.median(
                np.abs(dex_nrm))), 3))
        print('A) v/e ratio %s: plateau 3D %.3f vs 2.5D %.3f | raw dex '
              'med %+0.3f (|.| %.3f) | dex w/o plateau med %+0.3f (|.| %.3f)'
              % (vm, plato3[vm], plato2, comp_raz[vm]['dex_raw_med'],
                 comp_raz[vm]['dex_raw_med_abs'],
                 comp_raz[vm]['dex_norm_med'],
                 comp_raz[vm]['dex_norm_med_abs']))

    # ================= B) vs field (stations) ==========================
    # paper's frozen chain: load_field + on_field (mirror of
    # syn_V_on_field) + corr_frozen; sanity: elast_vm0 corr should
    # reproduce metrics_batch (elast_vm0 == rec_model, gate 1.00000)
    campo = load_field(par3['evento'], json.load(open(EVJSON)))
    import csv
    corr_art = {}
    for r in csv.DictReader(open(os.path.join(
            PROJ, '5.Elastic_Analysis', 'RESULTS',
            'data', 'metrics_batch.csv'))):
        if (r['evkey'] == par3['evento'] and r['comp'] == 'V'
                and r['config'] == '1m'):
            corr_art[r['serial']] = float(r['corr'])
    sel = json.load(open(os.path.join(
        SEC2, 'data', 'section_selection.json')))['escolha']
    nomes = [e['nome'] for e in sel['estacoes']]
    t3 = np.arange(dats['elast_vm0'].shape[0]) * DT
    est_rows, dsan = [], []
    for i, nome in enumerate(nomes):
        fd = campo.get(nome)
        row = dict(estacao=nome, dist3d_m=recs[i].get('dist3d_m'),
                   corr_artigo=corr_art.get(nome))
        for vm in ('vm0', 'vm1'):
            row['razao_ppv_' + vm] = round(float(
                np.abs(vee('visco_' + vm, i)).max() /
                np.abs(vee('elast_' + vm, i)).max()), 3)
        if fd is not None:
            for tag, key in (('elast_vm0', 'elast'),
                             ('visco_vm0', 'visco'),
                             ('elast_vm1', 'elast_v1'),
                             ('visco_vm1', 'visco_v1')):
                xf, xs, fs2 = on_field(vee(tag, i), t3, fd)
                row['corr_' + key] = round(corr_frozen(xf, xs, fs2), 3)
                row['fc_' + key] = round(centroid(xs, fs2), 2)
            row['fc_field'] = round(centroid(xf, fs2), 2)
            if row['corr_artigo'] is not None:
                dsan.append(abs(row['corr_elast'] - row['corr_artigo']))
        est_rows.append(row)
        print('B) %s: v/e ratio vm0=%.3f vm1=%.3f | field corr: paper'
              '=%s elast=%s visco=%s | vm1: %s/%s | fc %s/%s/%s'
              % (nome, row['razao_ppv_vm0'], row['razao_ppv_vm1'],
                 row.get('corr_artigo'), row.get('corr_elast'),
                 row.get('corr_visco'), row.get('corr_elast_v1'),
                 row.get('corr_visco_v1'), row.get('fc_elast'),
                 row.get('fc_visco'), row.get('fc_field')))
    print('B) sanity |corr elast_vm0 - metrics_batch| med = %.3f'
          % float(np.median(dsan)))

    # ================= C) t* of the 3D twins ===========================
    q25 = json.load(open(os.path.join(SEC2, 'data',
                                      'q_sr_vs_cfs.json')))['gemeos']
    s_q = np.array(q25['refs']['s_m'])
    tst3 = {'s_m': [], 'sr_vm1': [], 'cfs_vm1': [], 'sr_vm0': []}
    for i, m in dens:
        if m['along_m'] < 25:
            continue
        tst3['s_m'].append(m['along_m'])
        for vm in ('vm1', 'vm0'):
            ve = -vel('elast_' + vm, 0, i)
            vv = -vel('visco_' + vm, 0, i)
            w = janela_grupo(ve, DT)
            z = tstar_sr(ve * w, vv * w, fs, window=False)
            tst3['sr_' + vm].append(
                round(1e3 * z, 2) if z is not None else None)
            if vm == 'vm1':
                z = tstar_cfs_match(ve * w, vv * w, fs, window=False)
                tst3['cfs_vm1'].append(
                    round(1e3 * z, 2) if z is not None else None)
    sq3 = np.array(tst3['s_m'])
    nn = lambda v: np.array([np.nan if x is None else x for x in v])

    def med_dex(a, sa, b, sb, smin=100.0):
        bi = np.interp(sa, sb, b)
        m = (sa >= smin) & np.isfinite(a) & (a > 0) & (bi > 0)
        return round(float(np.median(np.log10(a[m] / bi[m]))), 3)

    ray = np.array(q25['refs']['tstar_ray_ms'], float)
    sr25 = nn(q25['curvas']['vm1']['sr'])
    m25 = np.isfinite(sr25)
    cmp_t = dict(
        dex_sr3d_vs_ray=med_dex(nn(tst3['sr_vm1']), sq3, ray, s_q),
        dex_sr3d_vs_sr25d=med_dex(nn(tst3['sr_vm1']), sq3,
                                  sr25[m25], s_q[m25]),
        dex_cfs3d_vs_ray=med_dex(nn(tst3['cfs_vm1']), sq3, ray, s_q))
    print('C) t* 3D twins vm1 (s>=100): dex vs ray %+0.3f | vs SR '
          '2.5D %+0.3f | CFS vs ray %+0.3f'
          % (cmp_t['dex_sr3d_vs_ray'], cmp_t['dex_sr3d_vs_sr25d'],
             cmp_t['dex_cfs3d_vs_ray']))

    # ================= D) vm0/vm1 suppression ===========================
    sup = dict(s_m=s_all.tolist())
    for comp, nomec in ((0, 'vz'), (1, 'vx'), (2, 'vy')):
        r = []
        for i, _ in dens:
            a = np.abs(band_filter(vel('elast_vm0', comp, i), fs)).max()
            b = np.abs(band_filter(vel('elast_vm1', comp, i), fs)).max()
            r.append(round(float(a / b), 3))
        sup['elast_' + nomec] = r
    supz = np.array(sup['elast_vz'])
    mfar = s_all >= 100
    sup_med = dict(
        vz_med_far=round(float(np.median(supz[mfar])), 3),
        vz_min=round(float(supz.min()), 3),
        vx_med_far=round(float(np.median(
            np.array(sup['elast_vx'])[mfar])), 3),
        vy_med_far=round(float(np.median(
            np.array(sup['elast_vy'])[mfar])), 3))
    print('D) vm0/vm1 suppression (elast, s>=100): vz med %.3f '
          '(min %.3f) | vx %.3f | vy %.3f'
          % (sup_med['vz_med_far'], sup_med['vz_min'],
             sup_med['vx_med_far'], sup_med['vy_med_far']))

    res = dict(
        _comment=('Gêmeos 3D do F8 (grade do artigo, 132 rec). '
                  'A: razão v/e 3D vs 2.5D; B: estações vs campo '
                  '(cadeia congelada, sem amplitude absoluta); '
                  'C: t* SR/CFS janela de grupo; D: vm0/vm1.'),
        linha_densa=dict(s_m=s_all.tolist(),
                         **{'ppv_' + t: ppv[t].tolist() for t in TAGS}),
        razao_comparacao=comp_raz, estacoes=est_rows,
        tstar=dict(tst3, comparacao=cmp_t), supressao=dict(
            sup, medianas=sup_med))
    pj = os.path.join(E3, 'data', 'analyze_f8_3d.json')
    with open(pj, 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print('✓ %s' % pj)

    # ================= figure ==========================================
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))
    a1, a2, a3, a4 = ax.ravel()

    a1.semilogx(s_all, raz3['vm1'], 'r-', lw=1.2, label='3D vm1')
    a1.semilogx(s25, raz25_vm1, 'r--', lw=1.0, alpha=0.7,
                label='2.5D vm1')
    a1.semilogx(s_all, raz3['vm0'], 'b-', lw=1.2, label='3D vm0')
    a1.semilogx(s25v0, raz25_vm0, 'b--', lw=1.0, alpha=0.7,
                label='2.5D vm0')
    a1.set_xlabel('s (m)')
    a1.set_ylabel('PPV visco/elast (V)')
    a1.set_title('A: differential ratio — 3D vs 2.5D')
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)

    a2.plot(s_q, ray, 'k-', lw=1.6, label='t*_ray (in-section)')
    a2.plot(sq3, nn(tst3['sr_vm1']), '.', color='r', ms=4, alpha=0.5,
            label='SR 3D vm1')
    a2.plot(s_q, sr25, '.', color='orange', ms=4, alpha=0.5,
            label='SR 2.5D vm1')
    a2.plot(sq3, nn(tst3['cfs_vm1']), '.', color='b', ms=4, alpha=0.4,
            label='CFS 3D vm1')
    a2.set_xlabel('s (m)')
    a2.set_ylabel('t* (ms)')
    a2.set_ylim(-8, 45)
    a2.set_title('C: t* of the twins (group window)')
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)

    for k, cor in (('elast_vz', 'k'), ('elast_vx', 'tab:blue'),
                   ('elast_vy', 'tab:green')):
        a3.plot(s_all, sup[k], '-', color=cor, lw=1.0,
                label=k.replace('elast_', ''))
    a3.axhline(1.0, color='0.6', lw=0.8)
    a3.set_xlabel('s (m)')
    a3.set_ylabel('PPV vm0 / PPV vm1 (elast)')
    a3.set_title('D: frozen-vacuum suppression (full scale)')
    a3.legend(fontsize=8)
    a3.grid(alpha=0.3)

    x = np.arange(len(est_rows))
    ce = [r.get('corr_elast', np.nan) for r in est_rows]
    cv = [r.get('corr_visco', np.nan) for r in est_rows]
    c1 = [r.get('corr_visco_v1', np.nan) for r in est_rows]
    a4.bar(x - 0.22, ce, 0.2, color='0.5', label='elast vm0 (paper)')
    a4.bar(x, cv, 0.2, color='tab:orange', label='visco vm0')
    a4.bar(x + 0.22, c1, 0.2, color='tab:red', label='visco vm1')
    a4.set_xticks(x)
    a4.set_xticklabels([r['estacao'] for r in est_rows], fontsize=7,
                       rotation=30)
    a4.set_ylabel('corr V vs field (frozen chain)')
    a4.set_title('B: link with the field')
    a4.legend(fontsize=8)
    a4.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    pf = os.path.join(E3, 'figs', 'analyze_f8_3d.png')
    fig.savefig(pf, dpi=150)
    print('✓ %s' % pf)


if __name__ == '__main__':
    main()
