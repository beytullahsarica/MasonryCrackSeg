import argparse
import csv
import os
import sys

import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, 'datasets_prepared', 'MCrack1300')


def read_mask(path):
    return np.asarray(Image.open(path).convert('L')) > 127


def disk_dilate(m, r):
    return ndi.distance_transform_edt(~m) <= r if m.any() else m


def disk_close(m, r):
    if not m.any() or r <= 0:
        return m
    p = int(np.ceil(r)) + 2
    mp = np.pad(m, p, mode='edge')
    dil = ndi.distance_transform_edt(~mp) <= r
    clo = dil if dil.all() else ndi.distance_transform_edt(dil) > r
    return clo[p:-p, p:-p]


def wall_mask(B, J, C, r, close_mult):
    solid = B | J | C
    closed = disk_close(solid, close_mult * r)
    filled = ndi.binary_fill_holes(closed)
    return disk_dilate(filled, r), int(filled.sum() - closed.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'results/wall_check'))
    ap.add_argument('--close_mult', type=float, default=3.0)
    ap.add_argument('--n_show', type=int, default=24)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(DS, 'manifest.csv')) as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'train']
    stats, kept = [], {}
    for r in rows:
        rid = r['id']
        bp = os.path.join(DS, 'brick', rid + '.png')
        if not os.path.isfile(bp) or int(r['n_brick_polys'] or 0) == 0:
            stats.append(dict(id=rid, has_bricks=0))
            continue
        B, J, C = read_mask(bp), read_mask(os.path.join(DS, 'joint', rid + '.png')), read_mask(os.path.join(DS, 'crack', rid + '.png'))
        rad = float(r['joint_r']) if r['joint_r'] not in ('', 'nan') else 8.0
        W, holes = wall_mask(B, J, C, rad, a.close_mult)
        lab, n = ndi.label(~W)
        biggest = float(np.bincount(lab.ravel())[1:].max() / W.size) if n else 0.0
        crack_off_wall = int((C & ~W).sum())
        s = dict(id=rid, has_bricks=1, r=round(rad, 2), wall_share=round(float(W.mean()), 4),
                 nonwall_share=round(float(1 - W.mean()), 4), holes_filled_px=holes, nonwall_regions=int(n),
                 largest_nonwall_share=round(biggest, 4), crack_px=int(C.sum()), crack_off_wall_px=crack_off_wall)
        stats.append(s)
        kept[rid] = (r['file'], W)

    keys = ['id', 'has_bricks', 'r', 'wall_share', 'nonwall_share', 'holes_filled_px', 'nonwall_regions',
            'largest_nonwall_share', 'crack_px', 'crack_off_wall_px']
    with open(os.path.join(a.out, 'wall_stats.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in stats:
            w.writerow({k: s.get(k, '') for k in keys})

    good = [s for s in stats if s.get('has_bricks')]
    nw = np.array([s['nonwall_share'] for s in good])
    off = sum(s['crack_off_wall_px'] for s in good)
    tot = sum(s['crack_px'] for s in good)
    lines = [f'training images: {len(stats)}, with brick labels: {len(good)} (others: wall unknown -> ignored in the wall loss)',
             f'close_mult {a.close_mult} (closing radius = close_mult x joint radius r), dilation r',
             f'non-wall share: mean {nw.mean():.3f}, median {np.median(nw):.3f}, 90th pct {np.percentile(nw, 90):.3f}, max {nw.max():.3f}',
             f'images with non-wall share > 0.2: {(nw > 0.2).sum()}, > 0.5: {(nw > 0.5).sum()}, exactly 0: {(nw == 0).sum()}',
             f'crack pixels OUTSIDE the wall (a gate would delete them): {off} of {tot} ({100 * off / max(tot, 1):.2f} %)',
             'CHECK BY EYE: sheet_suspect_*.png = largest non-wall share. Red on real brickwork = bricks not outlined -> these',
             'regions must become "ignore", not "non-wall", before training.']
    open(os.path.join(a.out, 'wall_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    rng = np.random.default_rng(a.seed)
    ids = list(kept)
    rand = [ids[i] for i in rng.choice(len(ids), min(a.n_show, len(ids)), replace=False)]
    suspect = [s['id'] for s in sorted(good, key=lambda s: -s['nonwall_share'])[:a.n_show]]
    for tag, sel in (('random', rand), ('suspect', suspect)):
        for k in range(0, len(sel), 6):
            part = sel[k:k + 6]
            fig, ax = plt.subplots(len(part), 2, figsize=(8, 4 * len(part)))
            ax = np.atleast_2d(ax)
            for i, rid in enumerate(part):
                f, W = kept[rid]
                img = np.asarray(Image.open(os.path.join(DS, 'images', f)).convert('RGB')).astype(np.float32) / 255
                ov = img.copy()
                ov[W] = 0.6 * ov[W] + 0.4 * np.array([0, 1, 0])
                ov[~W] = 0.5 * ov[~W] + 0.5 * np.array([1, 0, 0])
                ns = next(s['nonwall_share'] for s in good if s['id'] == rid)
                ax[i, 0].imshow(img)
                ax[i, 0].set_title(rid, fontsize=9)
                ax[i, 1].imshow(ov)
                ax[i, 1].set_title(f'non-wall {ns:.2f}', fontsize=9)
                for j in range(2):
                    ax[i, j].axis('off')
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, f'sheet_{tag}_{k // 6 + 1}.png'), dpi=80, bbox_inches='tight', pad_inches=0.15)
            plt.close(fig)
    print(f'sheets -> {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
