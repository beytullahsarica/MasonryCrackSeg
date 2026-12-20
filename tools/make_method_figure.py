import argparse
import os
import re
import sys

import albumentations as A
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import data.wall_aug as W
from data import build_test_dataset
from data.masonry_datasets import MasonryDataset, build_eval_transform, load_split
from utils import paper_style as ps
from explain import to_rgb
from explain_wall import load, predict_maps, down

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

LIGHT = lambda c, f=0.75: tuple(1 - f * (1 - v) for v in c)


def targets(img, msk):
    o = ps.overlay(img, msk[..., 0] > 0.5, ps.CRACK, 0.9)
    return ps.overlay(o, msk[..., 4] < 0.5, ps.NONWALL, 0.55)


WALL_GREY = (0.88, 0.88, 0.88)


def label_maps(msk):
    crack = np.ones(msk.shape[:2] + (3,), np.float32)
    crack[msk[..., 0] > 0.5] = ps.CRACK
    wall = np.empty(msk.shape[:2] + (3,), np.float32)
    wall[:] = WALL_GREY
    wall[msk[..., 4] < 0.5] = ps.NONWALL
    return crack, wall


def pick_crops(a):
    sp = load_split(os.path.join(ROOT, a.split_file))
    ds = MasonryDataset(os.path.join(ROOT, 'datasets_prepared'),
                        [('MCrack1300', i) for i in sp['datasets']['MCrack1300']['train']], build_eval_transform())
    crop = A.Compose([A.RandomResizedCrop(size=(a.size, a.size), scale=(0.5, 1.0), ratio=(0.75, 1.333))])
    ade = W.ADESource(os.path.join(ROOT, a.ade_zip))
    np.random.seed(a.seed)
    for t in range(1000):
        img, masks = ds._load(np.random.randint(len(ds)))
        o = crop(image=img, masks=masks)
        img = o['image']
        msk = np.stack(o['masks'] + [np.ones_like(o['masks'][0])], -1).astype(np.float32)
        if (msk[..., 0] > 0.5).mean() < 0.01:
            continue
        W.P_BAR = 0.0
        i1, m1 = W.paste_nonwall(img, msk, ade)
        W.P_BAR = 1.0
        i2, m2 = W.paste_nonwall(img, msk, ade)
        s1, s2 = (m1[..., 4] < 0.5).mean(), (m2[..., 4] < 0.5).mean()
        c1, c2 = (m1[..., 0] > 0.5).mean(), (m2[..., 0] > 0.5).mean()
        col = i2[m2[..., 4] < 0.5].reshape(-1, 3).mean(0) if s2 > 0 else np.zeros(3)
        typical = col.max() - col.min() < 30
        if 0.15 < s1 < 0.45 and 0.03 < s2 < 0.30 and c1 > 0.005 and c2 > 0.005 and typical:
            print(f'[method] crop after {t + 1} tries: non-wall ADE {s1:.2f}, pipe {s2:.2f}; crack share '
                  f'{(msk[..., 0] > 0.5).mean():.3f} -> {c1:.3f} / {c2:.3f}')
            assert not (m1[..., 0][m1[..., 4] < 0.5] > 0.5).any() and not (m2[..., 0][m2[..., 4] < 0.5] > 0.5).any(), \
                'crack label left on a pasted region'
            crack_t, wall_t = label_maps(m1)
            return [('a_crop', ps.overlay(img, msk[..., 0] > 0.5, ps.CRACK, 0.9)), ('a_ade', i1),
                    ('a_ade_target', targets(i1, m1)), ('a_pipe', i2), ('a_pipe_target', targets(i2, m2)),
                    ('a_crack_target', crack_t), ('a_wall_target', wall_t)]
    raise RuntimeError('no suitable crop found in 1000 tries')


def uk_panels(a):
    ds = build_test_dataset('UKMasonry2026', [], os.path.join(ROOT, 'datasets_prepared'), os.path.join(ROOT, a.split_file))
    idx = [i for i, f in enumerate(ds.img_list) if re.search(r'(\d{3})', os.path.basename(f)).group(1) == a.photo]
    assert len(idx) == 1, f'photo {a.photo}: {len(idx)} matches'
    exp = os.path.join(ROOT, 'results', f'mc_grouped_wall_a0_G1_base_s{a.model_seed}')
    model, thr, tile, ov = load(exp, 'cuda')
    x, _ = ds[idx[0]]
    with torch.no_grad():
        p = predict_maps(model, x[None].cuda(), tile, ov)[0]
    crack, nonwall = p[0] > thr, p[1] < 0.5
    print(f'[method] UK {a.photo}: thr {thr:.2f}, crack share {crack.float().mean():.4f}, '
          f'non-wall share {nonwall.float().mean():.3f}')
    s = int(np.ceil(max(crack.shape) / 1600))
    img = to_rgb(x)
    img = cv2.resize(img, (int(np.ceil(img.shape[1] / s)), int(np.ceil(img.shape[0] / s))), interpolation=cv2.INTER_AREA)
    c = (down(crack, s) > 0)[:img.shape[0], :img.shape[1]]
    nw = (down(~nonwall, s) < 0.5)[:img.shape[0], :img.shape[1]]
    return [('c_photo', img), ('c_crack', ps.overlay(img, c, ps.CRACK, 0.9)), ('c_wall', ps.overlay(img, nw, ps.NONWALL, 0.45))]


NET_FC = LIGHT(ps.OI['skyblue'], 0.35)
CONV_FC = LIGHT(ps.OI['yellow'], 0.55)
BAND_FC = (0.965, 0.965, 0.965)
INK = '0.15'


def overview(out, P, C):
    Wm, Hm = 190.0, 118.0
    fig = plt.figure(figsize=(Wm * ps.MM, Hm * ps.MM))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, Wm)
    bg.set_ylim(0, Hm)
    bg.axis('off')

    def small(im, w):
        return cv2.resize(im, (w, max(1, round(im.shape[0] * w / im.shape[1]))), interpolation=cv2.INTER_AREA) \
            if im.shape[1] > w else im

    def img(im, x, y, w, h, title=None, px=420):
        ax = fig.add_axes([x / Wm, y / Hm, w / Wm, h / Hm])
        ax.imshow(small(im, px), interpolation='bilinear', aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
            s.set_color('0.35')
        if title:
            bg.text(x + w / 2, y + h + 0.9, title, ha='center', va='bottom', fontsize=6.5, color=INK)

    def arrow(x0, y0, x1, y1):
        bg.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', lw=0.8, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0))

    def band(y0, y1, title):
        bg.add_patch(FancyBboxPatch((1.0, y0), Wm - 2.0, y1 - y0, boxstyle='round,pad=0,rounding_size=2.5',
                                    fc=BAND_FC, ec='0.65', lw=0.5))
        bg.text(3.5, y1 - 1.8, title, ha='left', va='top', fontsize=7.5, fontweight='bold', color=INK)

    def network(x, yc, w, hbig, hsmall, names=True):
        we = (w - 1.5) / 2
        enc = [(x, yc - hbig / 2), (x + we, yc - hsmall / 2), (x + we, yc + hsmall / 2), (x, yc + hbig / 2)]
        x2 = x + we + 1.5
        dec = [(x2, yc - hsmall / 2), (x + w, yc - hbig / 2), (x + w, yc + hbig / 2), (x2, yc + hsmall / 2)]
        for poly in (enc, dec):
            bg.add_patch(Polygon(poly, closed=True, fc=NET_FC, ec='0.3', lw=0.6, joinstyle='round'))
        if names:
            bg.text(x + we / 2, yc, 'Encoder', ha='center', va='center', fontsize=6.5, color=INK)
            bg.text(x2 + we / 2, yc, 'Decoder', ha='center', va='center', fontsize=6.5, color=INK)
        return dec

    band(52.0, 117.0, '(a) Training: non-wall pastes and a wall output')
    img(P['a_crop'], 5, 63, 34, 34, 'MCrack1300 crop, crack label')
    img(P['a_ade'], 52, 83, 22, 22, 'real non-wall region (ADE20K)')
    img(P['a_pipe'], 52, 56.5, 22, 22, 'synthetic pipe')
    arrow(40.0, 83.5, 51.3, 92.0)
    arrow(40.0, 76.5, 51.3, 68.0)
    bg.text(45.2, 80.0, 'paste\n$p$ = 0.5', ha='center', va='center', fontsize=6, color=INK, linespacing=1.1)
    bg.plot([74.6, 76.0, 76.0, 74.6], [94.0, 94.0, 67.5, 67.5], color=INK, lw=0.6)
    arrow(76.0, 80.5, 81.3, 80.5)
    network(81.5, 80.5, 38.5, 30.0, 13.0)
    bg.text(100.75, 60.5, 'any segmentation network\n(DINOv2, UPerNet, SegFormer)', ha='center', va='center',
            fontsize=6, color='0.35', linespacing=1.15)
    bg.add_patch(FancyBboxPatch((124.0, 71.5), 9.0, 18.0, boxstyle='round,pad=0,rounding_size=1.2', fc=CONV_FC,
                                ec='0.3', lw=0.6))
    bg.text(128.5, 80.5, 'last\nconv\n2 ch', ha='center', va='center', fontsize=6, color=INK, linespacing=1.1)
    arrow(120.0, 80.5, 123.8, 80.5)
    arrow(133.3, 84.5, 147.5, 95.0)
    arrow(133.3, 76.5, 147.5, 66.5)
    bg.text(139.0, 92.5, '$c$', ha='center', va='center', fontsize=7.5, color=INK)
    bg.text(139.0, 68.5, '$w$', ha='center', va='center', fontsize=7.5, color=INK)
    img(P['a_crack_target'], 148, 85, 20, 20, 'crack target')
    img(P['a_wall_target'], 148, 56.5, 20, 20, 'wall target')
    bg.text(170.0, 95.0, 'crack loss\n$\\mathcal{L}(c)$', ha='left', va='center', fontsize=6.5, color=INK,
            linespacing=1.2)
    bg.text(170.0, 66.5, 'wall loss\nBCE + Dice\n$\\lambda_w = 0.5$', ha='left', va='center', fontsize=6.5, color=INK,
            linespacing=1.2)
    bg.text(158.0, 54.0, 'free target: 1 on MCrack1300, 0 on pasted pixels', ha='center', va='center', fontsize=5.5,
            color='0.35')

    band(1.5, 50.0, '(b) Test time: the same network, no extra cost')
    r = C['c_photo'].shape[0] / C['c_photo'].shape[1]
    h = min(33.0, 44.0 * r)
    w = h / r
    y0 = 7.5
    img(C['c_photo'], 5, y0, w, h, 'unseen photograph (UK)', px=900)
    yc = y0 + h / 2
    arrow(5 + w + 0.8, yc, 56.0, yc)
    dec = network(56.5, yc, 26.0, 18.0, 8.0, names=False)
    bg.text(69.5, yc + 11.5, 'trained network', ha='center', va='center', fontsize=6, color='0.35')
    arrow(83.3, yc, 88.0, yc)
    img(C['c_crack'], 88.5, y0, w, h, 'crack map $\\sigma(c)$', px=900)
    xw = 88.5 + w + 6.0
    img(C['c_wall'], xw, y0, w, h, 'wall map $\\sigma(w)$, optional', px=900)
    xs = dec[0][0] + 0.6 * (dec[1][0] - dec[0][0])
    ys = dec[0][1] + 0.6 * (dec[1][1] - dec[0][1])
    bg.plot([xs, xs, xw + w / 2], [ys, 3.9, 3.9], color=INK, lw=0.8)
    arrow(xw + w / 2, 3.9, xw + w / 2, y0 - 0.1)
    ps.save(fig, out, 'method_combined')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/method_figure')
    ap.add_argument('--ade_zip', default='datasets_raw/ADE20K/ADEChallengeData2016.zip')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0, help='seed of the crop / paste draw')
    ap.add_argument('--photo', default='090', help='UK photograph for panel (c)')
    ap.add_argument('--model_seed', type=int, default=0)
    a = ap.parse_args()
    os.chdir(ROOT)
    ps.setup()
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    pa = pick_crops(a)
    pc = uk_panels(a)
    for name, im in pa:
        ps.save_panel(im, out, f'method_{name}', width=ps.WIDTH['double'] / 5)
    for name, im in pc:
        ps.save_panel(im, out, f'method_{name}', width=ps.WIDTH['double'] / 3)
    overview(out, dict(pa), dict(pc))
    print('[method] written:', ', '.join(sorted(f for f in os.listdir(out) if f.endswith('.pdf'))))


if __name__ == '__main__':
    main()
