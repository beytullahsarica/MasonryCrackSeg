import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import build_test_dataset
from models import get_model
from models.wallgate import WallGateNet
from utils.inference import _predict_full, _ramp
from explain import LogitModel, RegionTarget, target_layer, deletion, to_rgb
from utils import paper_style as ps

RES = os.path.join(ROOT, 'results')
NETS = ('a0', 'upernet')
HAND_NETS = NETS + ('segformer',)
SAME = {'a0': 'jac_a0_plain', 'upernet': 'upernet_cnxt'}
NET_NAME = {'a0': 'DINOv2-S', 'upernet': 'UPerNet'}
BASELINES = ('hrsegnet_b16', 'unet_mnv4', 'unet_effvit', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
             'dinov2_s', 'jac_a0_plain', 'cracksam_vitb')
N_BOOT = 10000


def run_dir(name, seed):
    return os.path.join(RES, f'mc_grouped_{name}_base_s{seed}')


def csv_path(name, seed):
    f = 'test_per_image_on-UKMasonry2026.csv'
    re_ = os.path.join(RES, 'reeval_s0', f'mc_grouped_{name}_base_s{seed}', f)
    return re_ if seed == 0 and os.path.isfile(re_) else os.path.join(run_dir(name, seed), f)


def load(exp, device):
    with open(os.path.join(exp, 'config.json')) as f:
        a = json.load(f)['args']
    with open(os.path.join(exp, 'test_results.json')) as f:
        thr = float(json.load(f)['threshold_from_val'])
    mopts = {k: bool(int(v)) for k, v in (kv.split('=') for kv in a.get('model_opts', '').split(',') if kv)}
    model = get_model(a['model'], backbone=a['backbone'], pretrained=False, **mopts)
    if a.get('wall', 'none') in ('head', 'gate'):
        model = WallGateNet(model, a['wall'])
    ck = torch.load(os.path.join(exp, 'best_model.pth'), map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    return model.to(device).eval(), thr, int(a.get('tile', 1024)), float(a.get('overlap', 0.25))


def read_counts(path):
    out = {}
    with open(path, newline='') as fh:
        for q in csv.DictReader(fh):
            out[int(re.search(r'\d{3}', q['image']).group())] = tuple(int(float(q[c])) for c in ('tp', 'pred_px', 'gt_px'))
    return out


class Maps(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        if isinstance(self.m, WallGateNet):
            c, w = self.m._split(x)
            return torch.cat([torch.sigmoid(self.m.answer_logit(c, w)), torch.sigmoid(w)], 1)
        p = self.m(x)
        return torch.cat([p, torch.ones_like(p)], 1)


@torch.no_grad()
def predict_maps(model, x, tile, overlap):
    model = Maps(model).eval()
    h, w = x.shape[-2:]
    if not tile or (h <= tile and w <= tile):
        return _predict_full(model, x).float()
    ov = int(tile * overlap)
    step = tile - ov
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    th, tw = min(tile, h), min(tile, w)
    wgt = (_ramp(th, min(ov, th // 2), x.device)[:, None] * _ramp(tw, min(ov, tw // 2), x.device)[None, :])[None, None]
    out, norm = None, torch.zeros((1, 1, h, w), device=x.device)
    for y0 in ys:
        for x0 in xs:
            p = _predict_full(model, x[..., y0:y0 + th, x0:x0 + tw]).float()
            if out is None:
                out = torch.zeros((x.shape[0], p.shape[1], h, w), device=x.device)
            out[..., y0:y0 + th, x0:x0 + tw] += p * wgt
            norm[..., y0:y0 + th, x0:x0 + tw] += wgt
    return out / norm


CHECK_MAX = {'pred_rel': 0.0, 'where': ''}


def check(ref, num, pred, gt, label):
    tp, pp, gp = int((pred & gt).sum()), int(pred.sum()), int(gt.sum())
    r = ref[num]
    if gp != r[2] or abs(tp - r[0]) > max(50, 0.01 * r[1]) or abs(pp - r[1]) > max(50, 0.05 * r[1]):
        sys.exit(f'CHECK FAILED {label} photo {num:03d}: tp/pred/gt {tp}/{pp}/{gp} vs test run {r}')
    rel = abs(pp - r[1]) / max(r[1], 1)
    if abs(pp - r[1]) > 50 and rel > CHECK_MAX['pred_rel']:
        CHECK_MAX.update(pred_rel=rel, where=f'{label} photo {num:03d} ({pp} vs {r[1]} px)')
    return max(abs(tp - r[0]), abs(pp - r[1]))


def n(m):
    return int(m.sum())


def blocks_of(rows, keys):
    b = np.zeros((13, len(keys)))
    for r in rows:
        b[(r['photo'] - 36) // 5] += [r[k] for k in keys]
    return b


def ratio_ci(rows, num, den):
    b = blocks_of(rows, (num, den))
    idx = np.random.default_rng(0).integers(0, 13, (N_BOOT, 13))
    boot = b[idx, 0].sum(1) / np.maximum(b[idx, 1].sum(1), 1)
    return b[:, 0].sum() / max(b[:, 1].sum(), 1), *np.percentile(boot, (2.5, 97.5))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def auroc_from_hist(pos, neg):
    tp = np.cumsum(pos[::-1])[::-1]
    fp = np.cumsum(neg[::-1])[::-1]
    tpr, fpr = np.r_[tp / max(pos.sum(), 1), 0], np.r_[fp / max(neg.sum(), 1), 0]
    return float(np.sum((fpr[:-1] - fpr[1:]) * (tpr[:-1] + tpr[1:]) / 2))


def down(m, s):
    t = m.float()[None, None]
    return (F.max_pool2d(t, s, s, ceil_mode=True) if s > 1 else t)[0, 0].cpu().numpy()


def err_overlay(img, pred, gt):
    o = ps.overlay(img, pred & gt, ps.TP, 0.75)
    o = ps.overlay(o, pred & ~gt, ps.FP, 0.75)
    return ps.overlay(o, ~pred & gt, ps.FN, 0.75)


def combine(rows, out_dir, name, col_titles, row_titles):
    import matplotlib.pyplot as plt
    import cv2
    shrink = lambda im: cv2.resize(im, (800, max(1, round(im.shape[0] * 800 / im.shape[1]))), interpolation=cv2.INTER_AREA) \
        if im.shape[1] > 800 else im
    imgs = [[shrink(plt.imread(p)) for p in r] for r in rows]
    nr, nc = len(imgs), len(imgs[0])
    w = ps.WIDTH['double']
    cw = w / nc
    heights = [cw * max(im.shape[0] / im.shape[1] for im in r) for r in imgs]
    fig, axs = plt.subplots(nr, nc, figsize=(w, sum(heights) + 0.25), squeeze=False,
                            gridspec_kw=dict(height_ratios=heights, wspace=0.03, hspace=0.06))
    k = 0
    for i, r in enumerate(imgs):
        for j, im in enumerate(r):
            ax = axs[i][j]
            ax.imshow(im, interpolation='none')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.3)
            ps.panel_label(ax, k)
            k += 1
            if i == 0:
                ax.set_title(col_titles[j], fontsize=7)
            if j == 0:
                ax.set_ylabel(row_titles[i], fontsize=7)
    ps.save(fig, out_dir, f'{name}_combined')


def hand_mask(hand_dir, stem, shape):
    import cv2
    from PIL import Image
    png, js = os.path.join(hand_dir, stem + '.png'), os.path.join(hand_dir, stem + '.json')
    if not (os.path.isfile(png) or os.path.isfile(js)) and stem.startswith('uk_'):
        png, js = os.path.join(hand_dir, stem[3:] + '.png'), os.path.join(hand_dir, stem[3:] + '.json')
    if os.path.isfile(png):
        m = np.asarray(Image.open(png).convert('L')) > 127
    elif os.path.isfile(js):
        with open(js) as fh:
            d = json.load(fh)
        m = np.zeros((int(d['imageHeight']), int(d['imageWidth'])), np.uint8)
        for s in d['shapes']:
            if re.fullmatch(r'wall\d*', s['label'].strip().lower()) and len(s['points']) >= 3:
                cv2.fillPoly(m, [np.round(np.array(s['points'])).astype(np.int32)], 1)
        m = m > 0
    else:
        return None
    if m.shape != tuple(shape):
        print(f'  [hand] {stem}: mask {m.shape} resized to the photo {tuple(shape)}')
        m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def part_wall(a, ds, photos, device):
    rows, maxdiff = [], 0
    for net in NETS:
        for s in a.seeds:
            base, g1 = SAME[net], f'wall_{net}_G1'
            mb, tb, tile_b, ov_b = load(run_dir(base, s), device)
            mg, tg, tile_g, ov_g = load(run_dir(g1, s), device)
            rb, rg = read_counts(csv_path(base, s)), read_counts(csv_path(g1, s))
            print(f'[wall] {net} seed {s}: thr base {tb:.2f}, G1 {tg:.2f}')
            for i, num in photos:
                x, tgt = ds[i]
                x, gt = x[None].to(device), tgt[0].to(device) > 0.5
                pb, pg = predict_maps(mb, x, tile_b, ov_b)[0], predict_maps(mg, x, tile_g, ov_g)[0]
                B, G, NW = pb[0] > tb, pg[0] > tg, pg[1] < 0.5
                maxdiff = max(maxdiff, check(rb, num, B, gt, f'{base} s{s}'), check(rg, num, G, gt, f'{g1} s{s}'))
                fab, fag = B & ~gt, G & ~gt
                rem, add = fab & ~G, fag & ~B
                rows.append(dict(net=net, seed=s, photo=num, px=gt.numel(), nonwall_px=n(NW), gt_px=n(gt),
                                 gt_nonwall=n(gt & NW), fa_base=n(fab), fa_base_nonwall=n(fab & NW), fa_g1=n(fag),
                                 fa_g1_nonwall=n(fag & NW), removed=n(rem), removed_nonwall=n(rem & NW), added=n(add),
                                 added_nonwall=n(add & NW), tp_base=n(B & gt), tp_g1=n(G & gt)))
            del mb, mg
            torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'wall_per_photo.csv'), rows)
    summ, L = [], ['WALL-MAP EXPLANATION, UK photos 036-100, pooled over seeds ' + ','.join(map(str, a.seeds)),
                   f'check vs test runs: max pixel difference {maxdiff}', '']
    for net in NETS:
        r = [q for q in rows if q['net'] == net]
        d = dict(net=net, photos=len({q['photo'] for q in r}), seeds=len({q['seed'] for q in r}))
        for k, num, den in (('nonwall_area_share', 'nonwall_px', 'px'),
                            ('fa_base_on_nonwall', 'fa_base_nonwall', 'fa_base'),
                            ('removed_share_of_fa_base', 'removed', 'fa_base'),
                            ('removed_on_nonwall', 'removed_nonwall', 'removed'),
                            ('fa_g1_on_nonwall', 'fa_g1_nonwall', 'fa_g1'),
                            ('added_on_nonwall', 'added_nonwall', 'added'),
                            ('crack_on_nonwall', 'gt_nonwall', 'gt_px')):
            v, lo, hi = ratio_ci(r, num, den)
            d[k], d[k + '_lo'], d[k + '_hi'] = round(float(v), 4), round(float(lo), 4), round(float(hi), 4)
        d['removed_enrichment'] = round(d['removed_on_nonwall'] / max(d['nonwall_area_share'], 1e-9), 2)
        summ.append(d)
        L += [f'{NET_NAME[net]} (baseline {SAME[net]} vs G1), {d["photos"]} photos x {d["seeds"]} seeds:',
              f'  predicted non-wall area             {d["nonwall_area_share"]:.1%}',
              f'  baseline false alarms on non-wall   {d["fa_base_on_nonwall"]:.1%} [{d["fa_base_on_nonwall_lo"]:.1%}, '
              f'{d["fa_base_on_nonwall_hi"]:.1%}]',
              f'  baseline false alarms removed by G1 {d["removed_share_of_fa_base"]:.1%}',
              f'  removed false alarms on non-wall    {d["removed_on_nonwall"]:.1%} [{d["removed_on_nonwall_lo"]:.1%}, '
              f'{d["removed_on_nonwall_hi"]:.1%}]  (x{d["removed_enrichment"]} the non-wall area share)',
              f'  G1 false alarms left on non-wall    {d["fa_g1_on_nonwall"]:.1%}',
              f'  new G1 false alarms on non-wall     {d["added_on_nonwall"]:.1%}',
              f'  labelled crack pixels on non-wall   {d["crack_on_nonwall"]:.1%}  (wall map hiding cracks)', '']
    write_csv(os.path.join(a.out, 'wall_summary.csv'), summ)
    return L


def part_cam(a, ds, photos, device):
    from pytorch_grad_cam import HiResCAM
    figdir = os.path.join(a.out, 'figures')
    rows, fig_rows = [], {net: {} for net in NETS}
    rng = np.random.default_rng(0)
    for net in NETS:
        base, g1 = SAME[net], f'wall_{net}_G1'
        mb, tb, tile_b, ov_b = load(run_dir(base, 0), device)
        mg, tg, tile_g, ov_g = load(run_dir(g1, 0), device)
        x0 = ds[photos[0][0]][0][None, :, :a.cam_tile, :a.cam_tile].to(device)
        lb, lg = LogitModel(mb).eval(), LogitModel(mg).eval()
        layer_b = target_layer(mb, x0)[1]
        layer_g = target_layer(mg.base, x0)[1]
        cam_b, cam_g = HiResCAM(model=lb, target_layers=[layer_b]), HiResCAM(model=lg, target_layers=[layer_g])
        print(f'[cam] {net}: layers {type(layer_b).__name__} / {type(layer_g).__name__}, window {a.cam_tile}')
        for i, num in photos:
            x, tgt = ds[i]
            x, gt = x[None].to(device), tgt[0].to(device) > 0.5
            pb, pg = predict_maps(mb, x, tile_b, ov_b)[0], predict_maps(mg, x, tile_g, ov_g)[0]
            B, G, NW = pb[0] > tb, pg[0] > tg, pg[1] < 0.5
            rem = B & ~gt & ~G
            T = a.cam_tile
            h, w = rem.shape
            if h < T or w < T or n(rem) < a.min_px:
                continue
            dens = F.avg_pool2d(rem.float()[None, None], T, T // 4)[0, 0]
            k = int(dens.flatten().argmax())
            y0, x0_ = (k // dens.shape[1]) * (T // 4), (k % dens.shape[1]) * (T // 4)
            sl = (slice(y0, y0 + T), slice(x0_, x0_ + T))
            R = rem[sl]
            if n(R) < a.min_px:
                continue
            xt = x[..., sl[0], sl[1]]
            area_r, area_nw = float(R.float().mean()), float(NW[sl].float().mean())
            row = dict(net=net, photo=num, y0=y0, x0=x0_, target_px=n(R), nonwall_area=round(area_nw, 4),
                       p_base=float(pb[0][sl][R].mean()), p_g1=float(pg[0][sl][R].mean()))
            cams = {}
            for lab, cam, lm in (('base', cam_b, lb), ('g1', cam_g, lg)):
                c = cam(input_tensor=xt, targets=[RegionTarget(R.float())])[0]
                cams[lab] = c
                tot = c.sum() + 1e-12
                sr, snw = float(c[R.cpu().numpy()].sum() / tot), float(c[NW[sl].cpu().numpy()].sum() / tot)
                row[f'{lab}_share_target'], row[f'{lab}_ratio_target'] = sr, sr / max(area_r, 1e-9)
                row[f'{lab}_share_nonwall'] = snw
                row[f'{lab}_ratio_nonwall'] = snw / area_nw if area_nw > 0 else float('nan')
                if lab == 'base':
                    blur = torch.zeros_like(xt)
                    _, row['base_deletion_auc'] = deletion(lm, xt, c, R, blur)
                    _, row['random_deletion_auc'] = deletion(lm, xt, rng.random(c.shape).astype(np.float32), R, blur)
            rows.append(row)
            if f'{num:03d}' in a.fig_ids:
                fig_rows[net][num] = save_cam_panels(figdir, net, num, xt, gt[sl], B[sl], G[sl], NW[sl], cams)
                fig_rows[net][num] += save_photo_panels(figdir, net, num, x, gt, B, G, NW) if net == NETS[0] else []
            if num % 10 == 0:
                print(f'  photo {num:03d}')
        del cam_b, cam_g, lb, lg, mb, mg
        torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'cam_per_photo.csv'), rows)
    summ, L = [], ['HiResCAM ON THE FALSE ALARMS THAT G1 REMOVED, UK photos 036-100, seed 0', '']
    for net in NETS:
        r = [q for q in rows if q['net'] == net]
        if not r:
            continue
        mean = lambda k: float(np.nanmean([q[k] for q in r]))
        d = dict(net=net, photos=len(r), **{k: round(mean(k), 4) for k in (
            'p_base', 'p_g1', 'base_share_target', 'base_ratio_target', 'base_share_nonwall', 'base_ratio_nonwall',
            'g1_share_target', 'g1_ratio_target', 'g1_share_nonwall', 'g1_ratio_nonwall', 'nonwall_area',
            'base_deletion_auc', 'random_deletion_auc')})
        hb, rb = np.array([q['base_deletion_auc'] for q in r]), np.array([q['random_deletion_auc'] for q in r])
        win, loss = int((hb < rb).sum()), int((hb > rb).sum())
        k_ = min(win, loss)
        d.update(base_deletion_auc_median=round(float(np.median(hb)), 4), random_deletion_auc_median=round(float(np.median(rb)), 4),
                 photos_cam_better=win, photos_cam_worse=loss,
                 sign_test_p=min(1.0, 2 * sum(math.comb(win + loss, i) for i in range(k_ + 1)) / 2 ** max(win + loss, 1)))
        summ.append(d)
        L += [f'{NET_NAME[net]}: {d["photos"]} photos with >= {a.min_px} removed false-alarm pixels in a {a.cam_tile}-px window',
              f'  mean crack prob. on the target: baseline {d["p_base"]:.3f} -> G1 {d["p_g1"]:.3f}',
              f'  baseline CAM: {d["base_share_target"]:.1%} on the target (x{d["base_ratio_target"]:.1f} its area), '
              f'{d["base_share_nonwall"]:.1%} on non-wall (x{d["base_ratio_nonwall"]:.2f}; non-wall area {d["nonwall_area"]:.1%})',
              f'  G1 CAM:       {d["g1_share_target"]:.1%} on the target (x{d["g1_ratio_target"]:.1f}), '
              f'{d["g1_share_nonwall"]:.1%} on non-wall (x{d["g1_ratio_nonwall"]:.2f})',
              f'  faithfulness (baseline): deletion AUC HiResCAM {d["base_deletion_auc"]:.3f} vs random '
              f'{d["random_deletion_auc"]:.3f} (lower = more faithful; mean of ratios)',
              f'  faithfulness, robust: median {d["base_deletion_auc_median"]:.3f} vs random {d["random_deletion_auc_median"]:.3f}; '
              f'HiResCAM better on {d["photos_cam_better"]} of {d["photos"]} photos, worse on {d["photos_cam_worse"]} '
              f'(two-sided sign test p = {d["sign_test_p"]:.2g})', '']
    write_csv(os.path.join(a.out, 'cam_summary.csv'), summ)
    order = lambda d: sorted(d, key=lambda n: a.fig_ids.index(f"{n:03d}"))
    for net in NETS:
        ids = [num for num in order(fig_rows[net]) if fig_rows[net][num]]
        if ids:
            combine([fig_rows[net][num][:5] for num in ids], figdir, f'xai_wall_cam_{net}',
                     ['Window', 'Baseline errors', 'Baseline HiResCAM', 'Wall-aware errors', 'Wall-aware HiResCAM'],
                     [f'Photo {num:03d}' for num in ids])
    ids = [num for num in order(fig_rows[NETS[0]]) if len(fig_rows[NETS[0]][num]) > 5]
    if ids:
        combine([fig_rows[NETS[0]][num][5:] for num in ids], figdir, 'xai_wall_photos',
                ['Photograph', 'Baseline errors', 'Wall-aware errors', 'Wall map'], [f'Photo {num:03d}' for num in ids])
    return L


def save_cam_panels(figdir, net, num, xt, gt, B, G, NW, cams):
    import matplotlib.cm as cm
    img = to_rgb(xt[0])
    g, b, w_, nw = gt.cpu().numpy(), B.cpu().numpy(), G.cpu().numpy(), NW.cpu().numpy()
    heat = lambda c: np.clip(0.5 * img / 255.0 + 0.5 * cm.inferno(c)[..., :3], 0, 1)
    panels = (('window', img), ('base_err', err_overlay(img, b, g)), ('base_cam', heat(cams['base'])),
              ('g1_err', err_overlay(img, w_, g)), ('g1_cam', heat(cams['g1'])), ('g1_wall', ps.overlay(img, nw, ps.NONWALL, 0.45)))
    out = []
    for k, im in panels:
        name = f'xai_wall_cam_{net}_{num:03d}_{k}'
        ps.save_panel(im, figdir, name)
        out.append(os.path.join(figdir, f'fig_{name}.png'))
    return out[:5]


def save_photo_panels(figdir, net, num, x, gt, B, G, NW):
    s = int(np.ceil(max(gt.shape) / 1600))
    import cv2
    img = to_rgb(x[0])
    img = cv2.resize(img, (int(np.ceil(img.shape[1] / s)), int(np.ceil(img.shape[0] / s))), interpolation=cv2.INTER_AREA)
    g, b, w_ = down(gt, s) > 0, down(B, s) > 0, down(G, s) > 0
    nw = down(~NW, s) < 0.5
    g, b, w_, nw = (m[:img.shape[0], :img.shape[1]] for m in (g, b, w_, nw))
    out = []
    for k, im in (('photo', img), ('base_err', err_overlay(img, b, g)), ('g1_err', err_overlay(img, w_, g)),
                  ('g1_wall', ps.overlay(img, nw, ps.NONWALL, 0.45))):
        name = f'xai_wall_photo_{net}_{num:03d}_{k}'
        ps.save_panel(im, figdir, name)
        out.append(os.path.join(figdir, f'fig_{name}.png'))
    return out


def part_hand(a, ds, photos, device):
    with open(a.hand_list) as fh:
        line = [q for q in fh if q.startswith('PHOTOS:')]
    if len(line) != 1:
        sys.exit(f'{a.hand_list}: needs exactly one line starting with PHOTOS:')
    wanted = {int(t) for t in re.findall(r'\d{3}', line[0])}
    masks = {}
    for i, num in photos:
        if num in wanted:
            stem = os.path.splitext(ds.img_list[i])[0]
            m = hand_mask(a.hand_dir, stem, ds[i][1].shape[-2:])
            if m is not None and m.any():
                masks[num] = (i, torch.as_tensor(m))
                print(f'  [hand] {num:03d}: wall share {m.mean():.3f}')
    print(f'[hand] {len(masks)} of {len(wanted)} listed photos have a wall mask')
    missing = sorted(wanted - set(masks))
    if missing:
        sys.exit(f'HAND CHECK FAILED: no wall mask (or an empty one) in {a.hand_dir} for photos '
                 + ' '.join(f'{q:03d}' for q in missing))
    models = [m for m in BASELINES + tuple(f'wall_{n}_G1' for n in HAND_NETS)
              if all(os.path.isfile(os.path.join(run_dir(m, s), 'best_model.pth')) for s in a.seeds)]
    rows, hist = [], {}
    for name in models:
        for s in a.seeds:
            mdl, thr, tile, ov = load(run_dir(name, s), device)
            ref = read_counts(csv_path(name, s))
            for num, (i, hm) in sorted(masks.items()):
                x, tgt = ds[i]
                x, gt, W = x[None].to(device), tgt[0].to(device) > 0.5, hm.to(device)
                p = predict_maps(mdl, x, tile, ov)[0]
                P = p[0] > thr
                check(ref, num, P, gt, f'{name} s{s}')
                fa = P & ~gt
                r = dict(model=name, seed=s, photo=num, px=gt.numel(), offwall_px=n(~W), gt_px=n(gt), gt_offwall=n(gt & ~W),
                         fa=n(fa), fa_offwall=n(fa & ~W), tp=n(P & gt), pred=n(P))
                if name.startswith('wall_'):
                    NW = p[1] < 0.5
                    r.update(nw_tp=n(NW & ~W), nw_fp=n(NW & W), nw_fn=n(~NW & ~W))
                    hb = hist.setdefault(name, [np.zeros(100), np.zeros(100)])
                    hb[0] += torch.histc(p[1][W], 100, 0, 1).cpu().numpy()
                    hb[1] += torch.histc(p[1][~W], 100, 0, 1).cpu().numpy()
                rows.append(r)
            del mdl
            torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'hand_per_photo.csv'), rows)
    L = [f'HAND-DRAWN WALL MASKS: {len(masks)} photos ({", ".join(f"{k:03d}" for k in sorted(masks))}), seeds '
         + ','.join(map(str, a.seeds)), '']
    r0 = [q for q in rows if q['model'] == models[0] and q['seed'] == a.seeds[0]]
    L.append(f'off-wall area {sum(q["offwall_px"] for q in r0) / sum(q["px"] for q in r0):.1%}; labelled crack pixels off the '
             f'wall {sum(q["gt_offwall"] for q in r0) / max(sum(q["gt_px"] for q in r0), 1):.1%}')
    summ = []
    for name in models:
        r = [q for q in rows if q['model'] == name]
        d = dict(model=name, photos=len(masks), seeds=len(a.seeds),
                 fa_offwall_share=round(sum(q['fa_offwall'] for q in r) / max(sum(q['fa'] for q in r), 1), 4),
                 fa_px_per_photo=round(sum(q['fa'] for q in r) / len(r), 1))
        if name in hist:
            tp, fp, fn = (sum(q[k] for q in r) for k in ('nw_tp', 'nw_fp', 'nw_fn'))
            d['wallmap_nonwall_iou'] = round(tp / max(tp + fp + fn, 1), 4)
            d['wallmap_auroc'] = round(auroc_from_hist(*hist[name]), 4)
        summ.append(d)
        L.append(f'  {name:22s} false alarms off the wall {d["fa_offwall_share"]:.1%} ({d["fa_px_per_photo"]:.0f} FA px / photo)'
                 + (f'; wall map: non-wall IoU {d["wallmap_nonwall_iou"]:.3f}, AUROC {d["wallmap_auroc"]:.3f}'
                    if 'wallmap_auroc' in d else ''))
    base = [d['fa_offwall_share'] for d in summ if not d['model'].startswith('wall_')]
    if base:
        L += ['', f'baselines: false alarms off the wall {min(base):.1%} - {max(base):.1%} (median {np.median(base):.1%})']
    L += ['', f'check vs test runs: largest difference in predicted pixels {CHECK_MAX["pred_rel"]:.2%} '
              f'(over 50 px; {CHECK_MAX["where"] or "none"})']
    write_csv(os.path.join(a.out, 'hand_summary.csv'), summ)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['wall', 'cam', 'hand'], choices=['wall', 'cam', 'hand'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--first', type=int, default=36, help='first UK photo (036-100 = main test)')
    ap.add_argument('--limit', type=int, default=0, help='first N photos only (debug)')
    ap.add_argument('--cam_tile', type=int, default=768, help='CAM window (native px); 1024 may not fit DINOv2 gradients')
    ap.add_argument('--min_px', type=int, default=30)
    ap.add_argument('--fig_ids', nargs='*', default=['090', '045', '076', '051', '050'])
    ap.add_argument('--hand_dir', default='wall_outlines')
    ap.add_argument('--hand_list', default='wall_outlines/PHOTOS.txt')
    ap.add_argument('--data_root', default='datasets_prepared')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--out', default='results/xai_wall')
    a = ap.parse_args()
    os.chdir(ROOT)
    ps.setup()
    os.makedirs(a.out, exist_ok=True)
    device = 'cuda'
    ds = build_test_dataset('UKMasonry2026', [], a.data_root, a.split_file)
    photos = sorted(((i, int(re.search(r'(\d{3})', f).group(1))) for i, f in enumerate(ds.img_list)), key=lambda t: t[1])
    photos = [p for p in photos if p[1] >= a.first]
    if a.limit:
        photos = photos[:a.limit]
    print(f'[xai_wall] parts {a.parts}, {len(photos)} photos ({photos[0][1]:03d}-{photos[-1][1]:03d}), seeds {a.seeds}')
    for part in a.parts:
        L = {'wall': part_wall, 'cam': part_cam, 'hand': part_hand}[part](a, ds, photos, device)
        with open(os.path.join(a.out, f'summary_{part}.txt'), 'w') as fh:
            fh.write('\n'.join(L) + '\n')
        print('\n'.join(L))


if __name__ == '__main__':
    main()
