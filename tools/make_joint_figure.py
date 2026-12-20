import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.masonry_datasets import MasonryDataset, build_eval_transform, load_split
from utils import paper_style as ps

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

IN_J, OFF_J = ps.OI['vermilion'], ps.OI['skyblue']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/joint_figure')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--id', default='', help='MCrack1300 id; empty = automatic choice')
    a = ap.parse_args()
    os.chdir(ROOT)
    ps.setup()
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    sp = load_split(a.split_file)
    ds = MasonryDataset('datasets_prepared', [('MCrack1300', i) for i in sp['datasets']['MCrack1300']['test']],
                        build_eval_transform())
    ids = [rid for _, rid in ds.items]
    if a.id:
        k = ids.index(a.id)
    else:
        score = []
        for k in range(len(ds)):
            _, (crack, brick, joint, valid) = ds._load(k)
            c, j, b = crack > 0.5, joint > 0.5, brick > 0.5
            typical = valid.any() and c.mean() <= 0.04 and (j & ~c).mean() >= 0.05 and b.mean() >= 0.4
            score.append((min((c & j).sum(), (c & ~j).sum()) if typical else -1, k))
        score.sort(reverse=True)
        assert score[0][0] > 0, "no test image meets the typical-wall rule; relax it or pass --id"
        print('[joint] best candidates (min crack px in / out of joint band):',
              ', '.join(f'{ids[k]} ({s})' for s, k in score[:5]))
        k = score[0][1]
    img, (crack, brick, joint, valid) = ds._load(k)
    c, b, j = crack > 0.5, brick > 0.5, joint > 0.5
    assert valid.any(), f'{ids[k]}: no brick labels'
    mortar = j & ~c
    print(f'[joint] image {ids[k]} {img.shape[1]}x{img.shape[0]}: brick {b.mean():.3f}, mortar {mortar.mean():.3f}, '
          f'crack px {c.sum()}, of which in joint band {(c & j).sum() / max(c.sum(), 1):.2f}')
    dim = (img.astype(np.float32) / 255) * 0.55 + 0.45 * 0.5
    cr = cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    panels = [('photo', img),
              ('bricks', ps.overlay(img, b, ps.OI['blue'], 0.45)),
              ('mortar', ps.overlay(dim, mortar, ps.OI['yellow'], 0.85)),
              ('crack', ps.overlay(ps.overlay(ps.overlay(dim, mortar, ps.OI['yellow'], 0.35), cr & j, IN_J, 0.95),
                                   cr & ~j, OFF_J, 0.95))]
    for name, im in panels:
        ps.save_panel(im, out, f'joint_{name}', width=ps.WIDTH['double'] / 4)

    titles = ['Photograph', 'Bricks $B$', 'Mortar $M$', 'Crack: in joint band / outside']
    w = ps.WIDTH['double']
    h = (w - 3 * 0.03) / 4 * img.shape[0] / img.shape[1]
    H = h + 0.16 + 0.2
    fig, axs = plt.subplots(1, 4, figsize=(w, H), gridspec_kw=dict(wspace=0.03))
    fig.subplots_adjust(left=0, right=1, top=1 - 0.16 / H, bottom=0.2 / H)
    for i, ((_, im), t) in enumerate(zip(panels, titles)):
        axs[i].imshow(im, interpolation='none')
        axs[i].set_xticks([])
        axs[i].set_yticks([])
        for s in axs[i].spines.values():
            s.set_linewidth(0.3)
        axs[i].set_title(t, fontsize=7, pad=2)
        ps.panel_label(axs[i], i)
    fig.legend(handles=[Patch(color=ps.OI['blue'], label='brick'), Patch(color=ps.OI['yellow'], label='mortar'),
                        Patch(color=IN_J, label='crack in joint band'), Patch(color=OFF_J, label='crack outside')],
               loc='lower center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    ps.save(fig, out, 'joint_combined')
    print('[joint] written:', ', '.join(sorted(f for f in os.listdir(out) if f.endswith('.pdf'))))


if __name__ == '__main__':
    main()
