import csv
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import paper_style as ps

import matplotlib.pyplot as plt

RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'extra_figures')
NAME = {'hrsegnet_b16': 'HrSegNet-B16', 'unet_mnv4': 'U-Net (MobileNetV4-M)', 'unet_effvit': 'U-Net (EfficientViT-B1)',
        'deepcrack': 'DeepCrack', 'unet_r34': 'U-Net (ResNet-34)', 'dlv3p_r50': 'DeepLabV3+ (ResNet-50)',
        'upernet_cnxt': 'UPerNet (ConvNeXt-T)', 'segformer_b2': 'SegFormer-B2', 'dinov2_s': 'DINOv2-S + light head',
        'cracksam_vitb': 'CrackSAM-LoRA (ViT-B)', 'jac_a0_plain': 'DINOv2-S, our implementation',
        'wall_a0_G1': 'DINOv2-S + WAT', 'wall_upernet_G1': 'UPerNet + WAT',
        'wall_segformer_G1': 'SegFormer-B2 + WAT'}
WAT = ('wall_a0_G1', 'wall_upernet_G1', 'wall_segformer_G1')
PAIRS = (('a0', 'jac_a0_plain', 'DINOv2-S'), ('upernet', 'upernet_cnxt', 'UPerNet (ConvNeXt-T)'),
         ('segformer', 'segformer_b2', 'SegFormer-B2'))
GREY = (0.62, 0.62, 0.62)
BETTER, WORSE = ps.OI['blue'], ps.OI['orange']


def read(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def fig_offwall():
    X = os.path.join(RES, 'xai_wall_hand3')
    summ = {r['model']: r for r in read(os.path.join(X, 'hand_summary.csv'))}
    rows = read(os.path.join(X, 'hand_per_photo.csv'))
    first = next(iter(summ))
    r0 = [q for q in rows if q['model'] == first and q['seed'] == '0']
    area = 100 * sum(float(q['offwall_px']) for q in r0) / sum(float(q['px']) for q in r0)
    missing = set(summ) - set(NAME)
    assert not missing, f'no display name for {missing}'
    order = sorted(summ, key=lambda m: (m in WAT, -float(summ[m]['fa_offwall_share'])))
    order = [m for m in order if m not in WAT] + [m for m in WAT if m in summ]
    vals = [100 * float(summ[m]['fa_offwall_share']) for m in order]
    fig, ax = plt.subplots(figsize=(ps.WIDTH['single'], 0.62 * ps.WIDTH['single']))
    y = np.arange(len(order))[::-1].astype(float)
    y[len(order) - len(WAT):] -= 0.6
    cols = [BETTER if m in WAT else GREY for m in order]
    ax.barh(y, vals, height=0.72, color=cols, edgecolor='none')
    for yi, v in zip(y, vals):
        ax.text(v + 0.8, yi, f'{v:.0f}', va='center', ha='left', fontsize=6)
    ax.axvline(area, color=ps.OI['vermilion'], lw=0.8, ls='--')
    ax.text(area + 0.8, y[0] + 0.9, f'off-wall area ({area:.0f}%)', color=ps.OI['vermilion'], fontsize=6,
            ha='left', va='center')
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[m] for m in order], fontsize=6)
    for t, m in zip(ax.get_yticklabels(), order):
        if m in WAT:
            t.set_fontweight('bold')
    ax.set_xlim(0, 100)
    ax.set_ylim(y.min() - 0.7, y.max() + 1.5)
    ax.set_xlabel('False-alarm pixels outside the wall (%)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ps.save(fig, OUT, 'offwall')
    print(f'[offwall] area {area:.1f}%; ' + ', '.join(f'{m} {v:.1f}' for m, v in zip(order, vals)))


def fig_perphoto():
    G = os.path.join(RES, 'analysis_gain')
    pairs = {r[next(iter(r))]: r for r in read(os.path.join(G, 'pairs.csv'))}
    fig, axs = plt.subplots(1, 3, figsize=(ps.WIDTH['double'], 0.36 * ps.WIDTH['double']))
    for ax, (net, base, title) in zip(axs, PAIRS):
        g1 = f'wall_{net}_G1'
        rows = read(os.path.join(G, f'per_photo_{g1}_vs_{base}.csv'))
        x = np.array([float(r[f'f1_{base}']) for r in rows])
        yv = np.array([float(r[f'f1_{g1}']) for r in rows])
        d = yv - x
        win, loss = int((d > 0).sum()), int((d < 0).sum())
        ref = pairs.get(g1)
        if ref is not None and (int(ref['photos_win']), int(ref['photos_loss'])) != (win, loss):
            sys.exit(f'PERPHOTO CHECK FAILED {g1}: win/loss {win}/{loss} vs pairs.csv '
                     f'{ref["photos_win"]}/{ref["photos_loss"]}')
        hi = 0.95
        if max(x.max(), yv.max()) > hi:
            sys.exit(f'PERPHOTO: F1 above the axis range {hi} for {g1}; raise hi')
        ax.plot([0, hi], [0, hi], color='0.5', lw=0.6, ls='--', zorder=1)
        ax.scatter(x[d > 0], yv[d > 0], s=9, color=BETTER, edgecolor='white', lw=0.3, zorder=3,
                   label='WAT better')
        ax.scatter(x[d <= 0], yv[d <= 0], s=9, color=WORSE, edgecolor='white', lw=0.3, zorder=3,
                   label='plain better or equal')
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=7)
        ax.set_xlabel('F1, plain network')
        ax.text(0.97, 0.03, f'WAT better on\n{win} of {len(rows)} photographs', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=6.5, linespacing=1.2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        print(f'[perphoto] {g1}: {win} better, {loss} worse of {len(rows)}; mean gain {d.mean():+.4f}')
    axs[0].set_ylabel('F1 with WAT')
    axs[0].legend(loc='upper left', fontsize=6, frameon=False, handletextpad=0.2)
    fig.tight_layout(w_pad=1.5)
    ps.save(fig, OUT, 'perphoto')


def compress():
    F = os.path.join(RES, 'xai_wall', 'figures')
    for name in ('fig_xai_wall_photos_combined', 'fig_xai_wall_cam_a0_combined', 'fig_xai_wall_cam_upernet_combined'):
        src = os.path.join(F, name + '.png')
        im = Image.open(src).convert('RGB')
        if im.width > 2400:
            im = im.resize((2400, round(im.height * 2400 / im.width)), Image.LANCZOS)
        dst = os.path.join(OUT, name + '.jpg')
        im.save(dst, quality=92, optimize=True, dpi=(300, 300))
        print(f'[jpeg] {name}: {os.path.getsize(src) / 1e6:.1f} MB png -> {os.path.getsize(dst) / 1e6:.2f} MB jpg '
              f'({im.width} x {im.height})')


def main():
    os.chdir(ROOT)
    ps.setup()
    os.makedirs(OUT, exist_ok=True)
    fig_offwall()
    fig_perphoto()
    compress()
    print('[extra] written:', ', '.join(sorted(os.listdir(OUT))))


if __name__ == '__main__':
    main()
