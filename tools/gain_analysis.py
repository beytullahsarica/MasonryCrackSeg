import csv
import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'analysis_gain')
SEEDS = (0, 1, 2)
BASELINES = ('hrsegnet_b16', 'unet_mnv4', 'unet_effvit', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
             'dinov2_s', 'cracksam_vitb', 'jac_a0_plain')
WALL = ('wall_a0_G0', 'wall_a0_G1', 'wall_upernet_G0', 'wall_upernet_G1', 'wall_segformer_G0', 'wall_segformer_G1')
PAIRS = (('wall_a0_G1', 'jac_a0_plain'), ('wall_upernet_G1', 'upernet_cnxt'), ('wall_segformer_G1', 'segformer_b2'),
         ('wall_a0_G0', 'jac_a0_plain'), ('wall_upernet_G0', 'upernet_cnxt'), ('wall_segformer_G0', 'segformer_b2'))
UK = 'test_per_image_on-UKMasonry2026.csv'


def uk_file(name, seed):
    d = f'mc_grouped_{name}_base_s{seed}'
    if seed == 0 and not name.startswith('wall_') and os.path.isfile(os.path.join(RES, 'reeval_s0', d, UK)):
        return os.path.join(RES, 'reeval_s0', d, UK)
    return os.path.join(RES, d, UK)


def counts(name, seed):
    f = uk_file(name, seed)
    if not os.path.isfile(f):
        return None
    with open(f, newline='') as fh:
        rows = list(csv.DictReader(fh))
    if not rows or 'tp' not in rows[0]:
        return None
    num = np.array([int(re.search(r'\d{3}', r['image']).group()) for r in rows])
    c = np.array([[float(r[k]) for k in ('tp', 'pred_px', 'gt_px')] for r in rows])
    o = np.argsort(num)
    num, c = num[o], c[o]
    sel = num >= 36
    assert list(num[sel]) == list(range(36, 101)), f'{f}: photos 036-100 not complete'
    return c[sel]


def prf(c):
    tp, pr, gt = c[..., 0], c[..., 1], c[..., 2]
    return tp / np.maximum(pr, 1), tp / np.maximum(gt, 1), 2 * tp / np.maximum(pr + gt, 1)


def sign_test(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


os.makedirs(OUT, exist_ok=True)
C, skipped = {}, []
for m in BASELINES + WALL:
    got = [counts(m, s) for s in SEEDS]
    if any(g is None for g in got):
        skipped.append(f'{m} (seeds done: {sum(g is not None for g in got)}/3)')
        continue
    C[m] = np.stack(got)
lab = {m: v[0, :, 2] for m, v in C.items()}
assert all(np.array_equal(x, next(iter(lab.values()))) for x in lab.values()), 'different UK labels between runs'

L = ['GAIN ANALYSIS, UK photos 036-100, seeds 0-2 (seed means of pooled pixel counts)', '']
rows = []
for m, v in C.items():
    tot = v.sum(1)
    p, r, f = prf(tot)
    fp, fn = tot[:, 1] - tot[:, 0], tot[:, 2] - tot[:, 0]
    rows.append(dict(model=m, precision=p.mean(), recall=r.mean(), f1=f.mean(), f1_sd=f.std(ddof=1),
                     fp_px=fp.mean(), fn_px=fn.mean(), pred_px=tot[:, 1].mean()))
rows.sort(key=lambda d: -d['f1'])
with open(os.path.join(OUT, 'models.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: (round(x, 4) if isinstance(x, float) and abs(x) < 100 else (round(x) if isinstance(x, float) else x))
                 for k, x in d.items()} for d in rows)
L += [f'{"model":20s} {"P":>6s} {"R":>6s} {"F1":>6s} {"SD":>6s} {"FP px (M)":>10s} {"FN px (M)":>10s}']
L += [f'{d["model"]:20s} {d["precision"]:6.3f} {d["recall"]:6.3f} {d["f1"]:6.3f} {d["f1_sd"]:6.3f} {d["fp_px"] / 1e6:10.2f} '
      f'{d["fn_px"] / 1e6:10.2f}' for d in rows]

prow = []
for hi, lo in PAIRS:
    if hi not in C or lo not in C:
        continue
    a, b = C[hi], C[lo]
    fa, fb = prf(a)[2].mean(0), prf(b)[2].mean(0)
    fpa, fpb = (a[..., 1] - a[..., 0]).mean(0), (b[..., 1] - b[..., 0]).mean(0)
    fna, fnb = (a[..., 2] - a[..., 0]).mean(0), (b[..., 2] - b[..., 0]).mean(0)
    d = fa - fb
    win, loss = int((d > 1e-3).sum()), int((d < -1e-3).sum())
    pa, pb = prf(a.sum(1)), prf(b.sum(1))
    prow.append(dict(model=hi, baseline=lo, f1_gain=pa[2].mean() - pb[2].mean(), precision_gain=pa[0].mean() - pb[0].mean(),
                     recall_gain=pa[1].mean() - pb[1].mean(), fp_px_change_pct=100 * (fpa.sum() / fpb.sum() - 1),
                     fn_px_change_pct=100 * (fna.sum() / fnb.sum() - 1), photos_fewer_fp=int((fpa < fpb).sum()),
                     photos_win=win, photos_loss=loss, photos_tie=65 - win - loss, sign_test_p=sign_test(win, loss)))
    with open(os.path.join(OUT, f'per_photo_{hi}_vs_{lo}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['photo', f'f1_{lo}', f'f1_{hi}', 'f1_gain', f'fp_px_{lo}', f'fp_px_{hi}', f'fn_px_{lo}', f'fn_px_{hi}', 'gt_px'])
        for i in range(65):
            w.writerow([f'{36 + i:03d}', round(fb[i], 4), round(fa[i], 4), round(d[i], 4), round(fpb[i]), round(fpa[i]),
                        round(fnb[i]), round(fna[i]), int(a[0, i, 2])])
    o = np.argsort(-d)
    L += ['', f'{hi} vs {lo}: F1 {prow[-1]["f1_gain"]:+.3f}, precision {prow[-1]["precision_gain"]:+.3f}, '
              f'recall {prow[-1]["recall_gain"]:+.3f}; false-alarm pixels {prow[-1]["fp_px_change_pct"]:+.1f} %, '
              f'missed pixels {prow[-1]["fn_px_change_pct"]:+.1f} %',
          f'  photos: {win} better, {loss} worse, {65 - win - loss} tied (two-sided sign test p = {prow[-1]["sign_test_p"]:.2g}); '
          f'fewer false-alarm pixels on {prow[-1]["photos_fewer_fp"]} of 65',
          '  largest gains: ' + ', '.join(f'{36 + i:03d} ({fb[i]:.2f}->{fa[i]:.2f})' for i in o[:6]),
          '  largest losses: ' + ', '.join(f'{36 + i:03d} ({fb[i]:.2f}->{fa[i]:.2f})' for i in o[::-1][:3])]
if prow:
    with open(os.path.join(OUT, 'pairs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0]))
        w.writeheader()
        w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in prow)

crow = []
for m in BASELINES + WALL:
    f = os.path.join(RES, f'mc_grouped_{m}_base_s0', 'complexity.json')
    if os.path.isfile(f):
        with open(f) as fh:
            j = json.load(fh)
        crow.append(dict(model=m, params_m=round(j['params_m'], 3), gflops_512=round(j['gflops'], 2), fps_v100=round(j['fps'], 1)))
if crow:
    with open(os.path.join(OUT, 'complexity.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0]))
        w.writeheader()
        w.writerows(crow)
    L += ['', f'{"model":20s} {"params M":>9s} {"GFLOPs":>8s} {"FPS":>6s}  (512 px input, V100, seed-0 run)']
    L += [f'{c["model"]:20s} {c["params_m"]:9.3f} {c["gflops_512"]:8.2f} {c["fps_v100"]:6.1f}' for c in crow]
L += ['', 'skipped (not all seeds finished): ' + ('; '.join(skipped) if skipped else 'none')]
with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
    fh.write('\n'.join(L) + '\n')
print('\n'.join(L))
