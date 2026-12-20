import csv
import glob
import os
from collections import Counter
from multiprocessing import Pool

import matplotlib
import numpy as np
from PIL import Image, ImageDraw
from prepare_data import UnionFind, highpass

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'datasets_raw/Zhou2025/extracted/dataset/dataset/train')
OUT = os.path.join(ROOT, 'results/zhou_audit')
T = 64
THRS = (0.6, 0.7, 0.8, 0.9)
BANDS = ((0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7))


def unit(a):
    t = highpass(a).ravel()
    t = t - t.mean()
    return (t / max(float(np.linalg.norm(t)), 1e-6)).astype(np.float32)


def thumb(path):
    im = Image.open(path)
    im.draft('RGB', (T * 4, T * 4))
    return np.asarray(im.convert('L').resize((T, T), Image.BILINEAR), dtype=np.float32)


def polys(path):
    out = []
    with open(path) as f:
        for line in f:
            v = [float(x) for x in line.split()[1:]]
            if len(v) >= 6:
                out.append(np.array(v[:len(v) // 2 * 2]).reshape(-1, 2))
    return out


def one(path):
    name = os.path.splitext(os.path.basename(path))[0]
    im = Image.open(path)
    w, h = im.size
    exif = im.getexif().get(274, 1)
    P = polys(os.path.join(SRC, 'labels', name + '.txt'))
    m = Image.new('L', (w, h), 0)
    for p in P:
        ImageDraw.Draw(m).polygon([tuple(q) for q in p * [w, h]], fill=1)
    rgb = np.asarray(im.convert('RGB').resize((512, max(1, round(512 * h / w))), Image.BILINEAR), dtype=np.float32)
    g = rgb.mean(2)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    row = dict(id=name, w=w, h=h, exif=exif, n_polys=len(P), crack_share=round(float(np.asarray(m).mean()), 6),
               colour=round(float((rgb.max(2) - rgb.min(2)).mean()), 2), sharpness=round(float(lap.var()), 2),
               outside=int(sum(((p < -0.001) | (p > 1.001)).any() for p in P)))
    return row, thumb(path)


def show(ax, path, title, lab=False):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    im.thumbnail((700, 700))
    ax.imshow(im)
    if lab:
        for p in polys(os.path.join(SRC, 'labels', os.path.splitext(os.path.basename(path))[0] + '.txt')):
            q = np.vstack([p, p[:1]]) * im.size
            ax.plot(q[:, 0], q[:, 1], color='cyan', lw=1)
        ax.set_xlim(0, im.size[0])
        ax.set_ylim(im.size[1], 0)
    ax.set_title(title, fontsize=8)


def grid(rows, cols, path, size=3.2):
    n = int(np.ceil(len(rows) / cols))
    fig, ax = plt.subplots(n, cols, figsize=(size * cols, size * 0.8 * n), squeeze=False)
    for q in ax.ravel():
        q.axis('off')
    for q, r in zip(ax.ravel(), rows):
        show(q, *r)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(SRC, 'images', '*.jpg')), key=lambda p: int(os.path.basename(p)[:-4]))
    others = [(d, p) for d in ('MCrack1300', 'Dais2021', 'UKMasonry2026')
              for p in sorted(glob.glob(os.path.join(ROOT, 'datasets_prepared', d, 'images', '*')))]
    with Pool(10) as pool:
        res = pool.map(one, files, chunksize=16)
        oth = pool.map(thumb, [p for _, p in others], chunksize=16)
    rows, th = [r for r, _ in res], [t for _, t in res]
    n = len(rows)
    print(f'[ZHOU] {n} images, {len(others)} images of our other datasets')
    A = np.stack([unit(t) for t in th])
    S, C = np.full((n, n), -1, np.float32), np.full((n, len(oth)), -1, np.float32)
    B = np.stack([unit(t) for t in oth])
    for flip in (0, 1):
        for k in range(4):
            V = np.stack([unit(np.rot90(t[:, ::-1] if flip else t, k)) for t in th])
            S, C = np.maximum(S, V @ A.T), np.maximum(C, V @ B.T)
    S = np.maximum(S, S.T)
    np.fill_diagonal(S, -1)
    for thr in THRS:
        uf = UnionFind(n)
        for i, j in zip(*np.nonzero(np.triu(S >= thr))):
            uf.union(int(i), int(j))
        c = Counter(uf.find(i) for i in range(n))
        print(f'[ZHOU] NCC >= {thr}: {len(c)} groups, largest {max(c.values())}, images with a partner '
              f'{sum(v for v in c.values() if v > 1)}')
        if thr == 0.7:
            for i, r in enumerate(rows):
                r['group_070'] = rows[uf.find(i)]['id']
    for i, r in enumerate(rows):
        j, k = int(S[i].argmax()), int(C[i].argmax())
        r.update(best_inside=rows[j]['id'], ncc_inside=round(float(S[i, j]), 3), ncc_other=round(float(C[i, k]), 3),
                 best_other=others[k][0] + '/' + os.path.basename(others[k][1]))
    with open(os.path.join(OUT, 'images.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    col, shp, cs = (np.array([r[k] for r in rows]) for k in ('colour', 'sharpness', 'crack_share'))
    print(f'[ZHOU] grey images (colour < 3): {(col < 3).sum()} | exif rotated: {sum(r["exif"] != 1 for r in rows)} | '
          f'polygons leaving the image: {sum(r["outside"] for r in rows)}')
    print('[ZHOU] sharpness percentiles 5/25/50/75/95:', np.percentile(shp, (5, 25, 50, 75, 95)).round(1))
    print('[ZHOU] crack share percentiles 5/25/50/75/95:', np.percentile(cs, (5, 25, 50, 75, 95)).round(4),
          f'| no crack: {(cs == 0).sum()}')
    print('[ZHOU] best match in our datasets, NCC >= 0.6 / 0.7 / 0.8:', [int((C.max(1) >= t).sum()) for t in (.6, .7, .8)])
    pick = rng.permutation(n)[:72]
    for s in range(3):
        grid([(files[i], f'{rows[i]["id"]}  {rows[i]["w"]}x{rows[i]["h"]}', True) for i in pick[24 * s:24 * s + 24]], 6,
             os.path.join(OUT, f'sheet_random_{s + 1}.png'))
    for lo, hi in BANDS:
        ij = np.argwhere(np.triu((S >= lo) & (S < hi)))
        print(f'[ZHOU] pairs with NCC {lo}-{min(hi, 1)}: {len(ij)}')
        if len(ij):
            ij = ij[rng.permutation(len(ij))[:12]]
            grid([(files[q], f'{rows[q]["id"]}  NCC {S[i, j]:.2f}', False) for i, j in ij for q in (i, j)], 6,
                 os.path.join(OUT, f'sheet_pairs_{lo}.png'))
    top = np.argsort(-C.max(1))[:12]
    grid([x for i in top for x in ((files[i], f'Zhou {rows[i]["id"]}  NCC {C[i].max():.2f}', False),
                                   (others[int(C[i].argmax())][1], rows[i]['best_other'], False))], 6,
         os.path.join(OUT, 'sheet_cross.png'))
    print('ALL OK')


if __name__ == '__main__':
    main()
