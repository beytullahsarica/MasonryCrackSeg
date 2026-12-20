import argparse
import csv
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
BASELINES = ('hrsegnet_b16', 'unet_mnv4', 'unet_effvit', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
             'dinov2_s')
SAME_BACKBONE = {'a0': 'jac_a0_plain', 'upernet': 'upernet_cnxt'}
NETS = ('a0', 'upernet')
FILES = ('test_results.json', 'test_results_on-Dais2021.json', 'test_results_on-UKMasonry2026.json',
         'test_per_image_on-UKMasonry2026.csv')

ap = argparse.ArgumentParser()
ap.add_argument('--stage', required=True, choices=['s7', 's15', 's16'])
a = ap.parse_args()
OUT = os.path.join(RES, f'wall_rule_{a.stage}')


def run_dir(name, seed):
    d = f'mc_grouped_{name}_base_s{seed}'
    if seed == 0 and not name.startswith('wall_'):
        return os.path.join(RES, 'reeval_s0', d)
    return os.path.join(RES, d)


def file_path(name, seed, f):
    if 'UKMasonry2026' in f:
        return os.path.join(run_dir(name, seed), f)
    return os.path.join(RES, f'mc_grouped_{name}_base_s{seed}', f)


def f1(c):
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


def load(name, seed):
    d, r = run_dir(name, seed), {}
    for k, f in zip(('mc', 'dais', 'uk'), FILES):
        with open(file_path(name, seed, f)) as fh:
            r[k] = json.load(fh)
    with open(file_path(name, seed, FILES[3]), newline='') as fh:
        rows = list(csv.DictReader(fh))
    num = np.array([int(re.search(r'\d{3}', q['image']).group()) for q in rows])
    cnt = np.array([[float(q[c]) for c in ('tp', 'pred_px', 'gt_px')] for q in rows])
    assert len(set(num)) == len(num) == 100, f'{d}: expected 100 different UK photos'
    assert abs(f1(cnt.sum(0)) - r['uk']['f1']) < 1e-3, f'{d}: per-image counts do not give the pooled F1'
    order = np.argsort(num)
    num, cnt = num[order], cnt[order]
    sel = num >= 36
    assert list(num[sel]) == list(range(36, 101)), f'{d}: photos 036-100 are not complete'
    return r, cnt[sel].reshape(13, 5, 3).sum(1)


def needed():
    seeds = (0, 1, 2)
    runs = [(b, s) for b in BASELINES + (('jac_a0_plain',) if a.stage == 's15' else ()) for s in seeds]
    if a.stage == 's7':
        runs += [(f'wall_{n}_{g}', 0) for n in NETS for g in ('G0', 'G1', 'G2')]
    elif a.stage == 's15':
        runs += [(f'wall_{n}_{g}', s) for n in NETS for g in ('G0', 'G1') for s in seeds]
    else:
        runs += [('wall_segformer_G1', s) for s in seeds]
    return runs


RUNS = needed()
missing = [file_path(n, s, f) for n, s in RUNS for f in FILES if not os.path.isfile(file_path(n, s, f))]
if missing:
    sys.exit(f'NOT ALL RUNS ARE FINISHED: {len(missing)} files missing, e.g. {missing[0]}')
R = {k: load(*k) for k in RUNS}
labels = R[RUNS[0]][1][:, 2]
assert all(np.array_equal(v[1][:, 2], labels) for v in R.values()), 'different UK labels between runs'
idx = np.random.default_rng(0).integers(0, 13, (10000, 13))


def seeds_of(name):
    return sorted(s for n, s in RUNS if n == name)


def mean(name, key=None, metric='f1'):
    v = [f1(R[name, s][1].sum(0)) if key is None else R[name, s][0][key][metric] for s in seeds_of(name)]
    return float(np.mean(v))


def pooled_blocks(name):
    return sum(R[name, s][1] for s in seeds_of(name))


def diff(hi, lo):
    h, l = pooled_blocks(hi), pooled_blocks(lo)
    boot = f1(h[idx].sum(1)) - f1(l[idx].sum(1))
    return mean(hi) - mean(lo), *(float(q) for q in np.percentile(boot, (2.5, 97.5)))


os.makedirs(OUT, exist_ok=True)
names = sorted({n for n, _ in RUNS})
table = [dict(run=n, seeds=len(seeds_of(n)), uk_036_100_f1=mean(n), uk_036_100_f1_sd=float(np.std(
    [f1(R[n, s][1].sum(0)) for s in seeds_of(n)], ddof=1)) if len(seeds_of(n)) > 1 else float('nan'),
    dais_f1=mean(n, 'dais'), mc_f1=mean(n, 'mc')) for n in names]
with open(os.path.join(OUT, 'scores.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows({k: round(q, 4) if isinstance(q, float) else q for k, q in t.items()} for t in table)
best_base = max(BASELINES, key=mean)
L = [f'DECISION RULE {a.stage}', '',
     f'{"run":34s} {"seeds":>5s} {"UK036-100 F1":>12s} {"SD":>7s} {"Dais F1":>8s} {"MC F1":>7s}']
L += [f'{t["run"]:34s} {t["seeds"]:5d} {t["uk_036_100_f1"]:12.4f} {t["uk_036_100_f1_sd"]:7.4f} {t["dais_f1"]:8.4f} '
      f'{t["mc_f1"]:7.4f}' for t in table]
L += ['', f'best of the 9 baselines (seed mean, UK 036-100): {best_base} {mean(best_base):.4f}', '']

if a.stage == 's7':
    d21 = {n: diff(f'wall_{n}_G2', f'wall_{n}_G1') for n in NETS}
    d20 = {n: diff(f'wall_{n}_G2', f'wall_{n}_G0') for n in NETS}
    d10 = {n: diff(f'wall_{n}_G1', f'wall_{n}_G0') for n in NETS}
    for n in NETS:
        for nm, d in (('G2 - G1', d21[n]), ('G2 - G0', d20[n]), ('G1 - G0', d10[n])):
            L.append(f'UK 036-100 F1, {n:8s} {nm}: {d[0]:+.4f}  95 % CI [{d[1]:+.4f}, {d[2]:+.4f}]')
    dais = {n: mean(f'wall_{n}_G2', 'dais') - mean(f'wall_{n}_G0', 'dais') for n in NETS}
    mc = {n: mean(f'wall_{n}_G2', 'mc') - mean(f'wall_{n}_G0', 'mc') for n in NETS}
    cond = {'1a UK G2 - G1 >= +0.03, both networks': all(d21[n][0] >= 0.03 for n in NETS),
            '1b UK G2 - G1: CI above 0 for at least one network': any(d21[n][1] > 0 for n in NETS),
            '2  UK G2 - G0 >= +0.03, both networks': all(d20[n][0] >= 0.03 for n in NETS),
            '3  UK G2 >= best baseline (3-seed mean), both networks': all(mean(f'wall_{n}_G2') >= mean(best_base) for n in NETS),
            '4a Dais F1 G2 - G0 >= -0.02, both networks': all(dais[n] >= -0.02 for n in NETS),
            '4b MC F1 G2 - G0 >= -0.01, both networks': all(mc[n] >= -0.01 for n in NETS)}
    L += ['', 'G2 - G0: ' + ' | '.join(f'{n}: Dais F1 {dais[n]:+.4f}, MC F1 {mc[n]:+.4f}' for n in NETS)]
elif a.stage == 's16':
    hi, lo = 'wall_segformer_G1', 'segformer_b2'
    d = diff(hi, lo)
    L.append(f'UK 036-100 F1, segformer G1 - {lo}: {d[0]:+.4f}  95 % CI [{d[1]:+.4f}, {d[2]:+.4f}]')
    dais, mc = mean(hi, 'dais') - mean(lo, 'dais'), mean(hi, 'mc') - mean(lo, 'mc')
    cond = {'1 UK G1 - segformer_b2 >= +0.04': d[0] >= 0.04,
            '2 UK G1 - segformer_b2: CI above 0': d[1] > 0,
            '3a Dais F1 G1 - segformer_b2 >= -0.02': dais >= -0.02,
            '3b MC F1 G1 - segformer_b2 >= -0.01': mc >= -0.01}
    L += ['', f'G1 - segformer_b2: Dais F1 {dais:+.4f}, MC F1 {mc:+.4f}']
else:
    dgb = {n: diff(f'wall_{n}_G1', SAME_BACKBONE[n]) for n in NETS}
    for n in NETS:
        for nm, d in (('G1 - baseline', dgb[n]), ('G1 - G0', diff(f'wall_{n}_G1', f'wall_{n}_G0')),
                      ('G0 - baseline', diff(f'wall_{n}_G0', SAME_BACKBONE[n]))):
            L.append(f'UK 036-100 F1, {n:8s} {nm.replace("baseline", SAME_BACKBONE[n])}: {d[0]:+.4f}  '
                     f'95 % CI [{d[1]:+.4f}, {d[2]:+.4f}]')
    dais = {n: mean(f'wall_{n}_G1', 'dais') - mean(SAME_BACKBONE[n], 'dais') for n in NETS}
    mc = {n: mean(f'wall_{n}_G1', 'mc') - mean(SAME_BACKBONE[n], 'mc') for n in NETS}
    cond = {'1 UK G1 - same-backbone baseline >= +0.04, both networks': all(dgb[n][0] >= 0.04 for n in NETS),
            '2 UK G1 - baseline: CI above 0, both networks': all(dgb[n][1] > 0 for n in NETS),
            '3 UK G1 >= best of the 9 baselines (3-seed mean), both networks': all(mean(f'wall_{n}_G1') >= mean(best_base)
                                                                                for n in NETS),
            '4a Dais F1 G1 - baseline >= -0.02, both networks': all(dais[n] >= -0.02 for n in NETS),
            '4b MC F1 G1 - baseline >= -0.01, both networks': all(mc[n] >= -0.01 for n in NETS)}
    L += ['', 'G1 - baseline: ' + ' | '.join(f'{n}: Dais F1 {dais[n]:+.4f}, MC F1 {mc[n]:+.4f}' for n in NETS)]
L += [''] + [f'{"PASS" if ok else "FAIL"}  {k}' for k, ok in cond.items()]
L += ['', f'RESULT: {"PASSED (all conditions)" if all(cond.values()) else "FAILED"}']
with open(os.path.join(OUT, 'rule.txt'), 'w') as fh:
    fh.write('\n'.join(L) + '\n')
print('\n'.join(L))
