import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'published_protocol')
SEEDS = (0, 1, 2)
N_BOOT = 10000
RUNS = [('offuk', m) for m in ('jac_a0_plain', 'wall_a0_G1', 'upernet_cnxt', 'wall_upernet_G1')] + \
       [('grouped', m) for m in ('jac_a0_plain', 'wall_a0_G1', 'upernet_cnxt', 'wall_upernet_G1', 'segformer_b2',
                                 'wall_segformer_G1', 'cracksam_vitb')]
PAIRS = [('wall_a0_G1', 'jac_a0_plain'), ('wall_upernet_G1', 'upernet_cnxt'), ('wall_segformer_G1', 'segformer_b2')]
PUBLISHED = [('YOLOv8x-seg, R1000 (zhang2026geometry)', 0.079), ('YOLOv8x-seg, R1000 + BCG (zhang2026geometry)', 0.117)]


def read_size():
    with open(os.path.join(ROOT, 'datasets_prepared', 'UKMasonry2026', 'manifest.csv'), newline='') as fh:
        return {r['id']: int(r['w']) * int(r['h']) for r in csv.DictReader(fh)}


def per_photo(split, model, seed, size):
    d, f = f'mc_{split}_{model}_base_s{seed}', 'test_per_image_on-UKMasonry2026.csv'
    p = os.path.join(RES, d, f)
    re_ = os.path.join(RES, 'reeval_s0', d, f)
    if os.path.isfile(re_):
        p = re_
    if not os.path.isfile(p):
        return None
    out = {}
    with open(p, newline='') as fh:
        for r in csv.DictReader(fh):
            i = os.path.splitext(r['image'])[0]
            tp, pr, gt = float(r['tp']), float(r['pred_px']), float(r['gt_px'])
            u = pr + gt - tp
            out[i] = dict(iou=tp / u if u else 1.0, precision=tp / pr if pr else 0.0, recall=tp / gt if gt else 1.0,
                          fp=(pr - tp) / (size[i] - gt), empty=pr == 0,
                          iou_csv=float(r['iou']) if r.get('iou') not in (None, '') else None)
    return out


def main():
    size = read_size()
    os.makedirs(OUT, exist_ok=True)
    data, rows, L = {}, [], []
    for split, m in RUNS:
        runs = [per_photo(split, m, s, size) for s in SEEDS]
        if any(r is None for r in runs):
            print(f'skip {split}/{m}: not all seeds finished')
            continue
        ids = sorted(runs[0])
        if len(ids) != 100 or any(sorted(r) != ids for r in runs):
            sys.exit(f'{split}/{m}: expected the same 100 UK photos in every seed')
        bad = max(abs(r[i]['iou'] - r[i]['iou_csv']) for r in runs for i in ids if r[i]['iou_csv'] is not None)
        if bad > 1e-4:
            sys.exit(f'{split}/{m}: IoU from counts differs from the CSV by {bad:.2e}')
        per = {k: np.array([[r[i][k] for i in ids] for r in runs]) for k in ('iou', 'precision', 'recall', 'fp')}
        data[split, m] = (ids, per['iou'].mean(0))
        sub = np.array([int(i[-3:]) >= 36 for i in ids])
        row = dict(split=split, model=m, photos=len(ids),
                   **{k: per[k].mean(1).mean() for k in per},
                   iou_sd=per['iou'].mean(1).std(ddof=1), fp_pct=100 * per['fp'].mean(1).mean(),
                   iou_036_100=per['iou'][:, sub].mean(1).mean(),
                   empty_photos=sum(r[i]['empty'] for r in runs for i in ids) / len(SEEDS))
        del row['fp']
        rows.append(row)
    with open(os.path.join(OUT, 'models.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    rng = np.random.default_rng(0)
    prs = []
    for split in ('offuk', 'grouped'):
        for g1, b in PAIRS:
            if (split, g1) not in data or (split, b) not in data:
                continue
            d = data[split, g1][1] - data[split, b][1]
            boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            prs.append(dict(split=split, model=g1, base=b, iou_gain=d.mean(), ci_lo=lo, ci_hi=hi,
                            photos_better=int((d > 0).sum()), photos_worse=int((d < 0).sum())))
    if prs:
        with open(os.path.join(OUT, 'pairs.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(prs[0]))
            w.writeheader()
            w.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()} for r in prs)

    L += ['PUBLISHED PROTOCOL (zhang2026geometry): all 100 UK photos, per-photo metrics, mean with equal photo weight, '
          'mean over 3 seeds', '',
          f'{"split":8s} {"model":20s} {"IoU":>6s} {"SD":>6s} {"P":>6s} {"R":>6s} {"FP %":>6s} {"IoU 036-100":>12s} '
          f'{"no-pred photos":>15s}']
    for r in rows:
        L.append(f'{r["split"]:8s} {r["model"]:20s} {r["iou"]:6.3f} {r["iou_sd"]:6.3f} {r["precision"]:6.3f} '
                 f'{r["recall"]:6.3f} {r["fp_pct"]:6.2f} {r["iou_036_100"]:12.3f} {r["empty_photos"]:15.1f}')
    L += ['', 'published (their own models and thresholds):'] + [f'  {n}: IoU {v:.3f}' for n, v in PUBLISHED]
    L += ['', 'paired difference of per-photo IoU (averaged over seeds), photo bootstrap 10,000:']
    L += [f'  {p["split"]:8s} {p["model"]} - {p["base"]}: {p["iou_gain"]:+.3f} [{p["ci_lo"]:+.3f}, {p["ci_hi"]:+.3f}], '
          f'better on {p["photos_better"]}, worse on {p["photos_worse"]} of 100' for p in prs]
    L += ['', 'offuk = trained on the published MCrack1300 split (same as the paper); grouped = our leak-free split '
          '(cross-check only). UK photos 001-030 were seen by us during development (tuning); IoU 036-100 excludes them.']
    with open(os.path.join(OUT, 'summary.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
