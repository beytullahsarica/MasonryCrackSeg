import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import build_test_dataset
from models import get_model

MEAN = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
TARGETS = ('joint_fp', 'joint_tp', 'brick_tp')
FRACS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


class LogitModel(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        self.m.eval()
        self.m.training = True
        try:
            out = self.m(x)
        finally:
            self.m.training = False
        return out['main'] if isinstance(out, dict) else torch.logit(out.clamp(1e-6, 1 - 1e-6))


CONTEXT_PREFIX = {'SMPWrapper': 'model.encoder', 'DeepCrackZou': 'encoder', 'HrSegNet': 'sem', 'DinoHead': 'fuse'}


def target_layer(model, x, stride=16):
    if hasattr(model, 'xai_layer'):
        return model.xai_layer()
    kind = type(model).__name__
    if kind not in CONTEXT_PREFIX:
        raise ValueError(f'no XAI layer rule for {kind}')
    pre = CONTEXT_PREFIX[kind]
    want_h = -(-x.shape[-2] // (14 if kind == 'DinoHead' else stride))
    seen, hooks = [], []
    for n, m in model.named_modules():
        if n == pre or n.startswith(pre + '.'):
            hooks.append(m.register_forward_hook(
                lambda mod, i, o, n=n: seen.append((n, mod)) if torch.is_tensor(o) and o.dim() == 4
                and abs(o.shape[-2] - want_h) <= 1 and not isinstance(mod, (nn.ReLU, nn.Identity, nn.Dropout))
                and "Norm" not in type(mod).__name__
                else None))
    with torch.no_grad():
        model.eval()(x)
    for h in hooks:
        h.remove()
    if not seen:
        raise ValueError(f'{kind}: no 4-D output at 1/{stride} under {pre}')
    return seen[-1]


def load_run(exp_dir, device):
    with open(os.path.join(exp_dir, 'config.json')) as f:
        a = json.load(f)['args']
    with open(os.path.join(exp_dir, 'test_results.json')) as f:
        thr = float(json.load(f)['threshold_from_val'])
    mopts = {k: bool(int(v)) for k, v in (kv.split('=') for kv in a.get('model_opts', '').split(',') if kv)}
    model = get_model(a['model'], backbone=a['backbone'], pretrained=False, **mopts)
    ck = torch.load(os.path.join(exp_dir, 'best_model.pth'), map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    return model.to(device).eval(), thr, a


class RegionTarget:
    def __init__(self, mask):
        self.mask = mask

    def __call__(self, out):
        return (out[0] * self.mask.to(out.device)).sum()


def dilate(m, r):
    if r <= 0:
        return m
    k = 2 * r + 1
    return F.max_pool2d(m[None, None].float(), k, 1, r)[0, 0] > 0


def regions(prob, tgt, thr, gap=8):
    from scipy import ndimage
    P = prob > thr
    C, B, J = tgt[0] > 0.5, tgt[1] > 0.5, tgt[2] > 0.5
    lab, n = ndimage.label(P.cpu().numpy(), structure=np.ones((3, 3)))
    iso = torch.zeros_like(P)
    if n:
        touch = np.unique(lab[dilate(C, gap).cpu().numpy() & (lab > 0)])
        keep = np.ones(n + 1, bool)
        keep[0] = False
        keep[touch] = False
        iso = torch.as_tensor(keep[lab], device=P.device)
    return dict(joint_fp=iso & J, joint_tp=P & C & J, brick_tp=P & C & ~J,
                _J=J, _B=B & ~J, _C=C, _P=P)


def energy(cam, R):
    tot = cam.sum() + 1e-12
    out = {}
    for k, m in (('joint', R['_J']), ('brick', R['_B']), ('crack', R['_C'])):
        mm = m.cpu().numpy()
        share = float(cam[mm].sum() / tot)
        area = float(mm.mean())
        out[f'share_{k}'] = share
        out[f'ratio_{k}'] = share / area if area > 0 else float('nan')
    return out


@torch.no_grad()
def deletion(lm, x, cam, region, blur):
    order = torch.as_tensor(cam, device=x.device).flatten().argsort(descending=True)
    n = order.numel()
    scores = []
    for f in FRACS:
        xi = x.clone()
        k = int(round(f * n))
        if k:
            m = torch.zeros(n, device=x.device, dtype=torch.bool)
            m[order[:k]] = True
            m = m.view(1, 1, *x.shape[-2:])
            xi = torch.where(m, blur, xi)
        p = torch.sigmoid(lm(xi))[0, 0]
        scores.append(float(p[region].mean()))
    s0 = max(scores[0], 1e-6)
    rel = [s / s0 for s in scores]
    auc = float(sum((rel[j] + rel[j + 1]) / 2 * (FRACS[j + 1] - FRACS[j]) for j in range(len(FRACS) - 1)) / FRACS[-1])
    return rel, auc


def to_rgb(x):
    im = (x.cpu().numpy() * STD + MEAN).clip(0, 1).transpose(1, 2, 0)
    return (im * 255).astype(np.uint8)


def overlay_layout(img, R):
    o = img.astype(np.float32).copy()
    for m, c, a in ((R['_J'], (255, 220, 0), 0.35), (R['_C'], (255, 0, 0), 0.7)):
        mm = m.cpu().numpy()
        o[mm] = (1 - a) * o[mm] + a * np.array(c)
    return o.astype(np.uint8)


def overlay_pred(img, R):
    o = img.astype(np.float32).copy()
    P, C = R['_P'].cpu().numpy(), R['_C'].cpu().numpy()
    for m, c in ((P & C, (0, 217, 0)), (P & ~C, (255, 0, 0)), (~P & C, (0, 102, 255))):
        o[m] = 0.3 * o[m] + 0.7 * np.array(c)
    return o.astype(np.uint8)


def overlay_cam(img, cam, region):
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    o = 0.5 * img.astype(np.float32) + 0.5 * heat
    rm = region.cpu().numpy()
    if rm.any():
        e = dilate(region, 1).cpu().numpy() & ~rm
        o[e] = 255
    return o.clip(0, 255).astype(np.uint8)


def save_png(arr, path):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, dpi=(300, 300))


LEGEND_ITEMS = [((0.0, 0.85, 0.0), 'true positive'), ((1.0, 0.0, 0.0), 'false positive'),
                ((0.0, 0.4, 1.0), 'false negative'), ((1.0, 1.0, 1.0), 'CAM target region (outline)')]


def _draw_legend(ax, plt):
    ax.axis('off')
    for k, (c, t) in enumerate(LEGEND_ITEMS):
        y = 0.88 - k * 0.15
        ax.add_patch(plt.Rectangle((0.04, y - 0.045), 0.1, 0.09, facecolor=c, edgecolor='k', lw=0.5,
                                   transform=ax.transAxes))
        ax.text(0.19, y, t, transform=ax.transAxes, va='center', fontsize=7)
    cb = ax.inset_axes([0.04, 0.12, 0.88, 0.07])
    cb.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap='jet')
    cb.set_xticks([0, 255])
    cb.set_xticklabels(['low', 'high'], fontsize=6)
    cb.set_yticks([])
    cb.set_title('CAM relevance', fontsize=7, pad=2)


def combine(panel_rows, row_labels, col_labels, out_base, plt, titles=None, legend_cell=None):
    nr, nc = len(panel_rows), max(len(r) for r in panel_rows)
    if titles is None:
        titles = [list(col_labels)] + [[] for _ in range(nr - 1)]
    imgs = [[plt.imread(p) if p and not p.startswith("TEXT:") and os.path.isfile(p) else None for p in row]
            for row in panel_rows]
    W = 1.9
    aspect = []
    for row in imgs:
        a_ = [im.shape[0] / im.shape[1] for im in row if im is not None]
        aspect.append(a_[0] if a_ else 1.0)
    TH, GAP, LW = 0.26, 0.06, (0.32 if any(row_labels) else 0.0)
    has_t = [any(t for t in titles[i]) if i < len(titles) else False for i in range(nr)]
    heights = [W * aspect[i] + (TH if has_t[i] else GAP) for i in range(nr)]
    FW, FH = LW + nc * W + (nc - 1) * GAP, sum(heights)
    fig = plt.figure(figsize=(FW, FH))
    y = FH
    for i in range(nr):
        y -= TH if has_t[i] else GAP
        h = W * aspect[i]
        y -= h
        for j in range(nc):
            x = LW + j * (W + GAP)
            ax = fig.add_axes([x / FW, y / FH, W / FW, h / FH])
            ax.axis('off')
            im = imgs[i][j] if j < len(imgs[i]) else None
            if im is not None:
                ax.imshow(im)
            elif legend_cell == (i, j):
                _draw_legend(ax, plt)
            elif j < len(panel_rows[i]) and (panel_rows[i][j] or "").startswith("TEXT:"):
                ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="0.93", edgecolor="0.7", lw=0.6,
                                           transform=ax.transAxes))
                ax.text(0.5, 0.5, panel_rows[i][j][5:], transform=ax.transAxes, ha="center", va="center",
                        fontsize=7, color="0.3", wrap=True)
            if has_t[i] and j < len(titles[i]) and titles[i][j]:
                ax.set_title(titles[i][j], fontsize=8, pad=3)
        if row_labels[i]:
            fig.text((LW - 0.06) / FW, (y + h / 2) / FH, row_labels[i], rotation=90, va='center', ha='right',
                     fontsize=8)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out_base}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exps', nargs='+', default=[], help='result folders (glob patterns allowed)')
    ap.add_argument('--recombine', action='store_true',
                    help='only rebuild the combined figures from saved panels (<out>/figure_manifest.json; CPU)')
    ap.add_argument('--labels', nargs='*', default=None, help='short model names for figures (same order)')
    ap.add_argument('--test_set', default='MCrack1300')
    ap.add_argument('--data_root', default='datasets_prepared')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--methods', nargs='+', default=['gradcam', 'gradcampp', 'hirescam'])
    ap.add_argument('--fig_method', default='gradcampp')
    ap.add_argument('--stride', type=int, default=16, help='CAM layer resolution 1/stride (context layer)')
    ap.add_argument('--min_px', type=int, default=30, help='minimum target region size (pixels)')
    ap.add_argument('--faith_n', type=int, default=60, help='images per model for the deletion test')
    ap.add_argument('--n_fig', type=int, default=6, help='images in the qualitative figures')
    ap.add_argument('--fig_ids', nargs='*', default=None)
    ap.add_argument('--limit', type=int, default=0, help='first N test images only (smoke)')
    ap.add_argument('--out', default='results/xai')
    a = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
    if a.recombine:
        with open(os.path.join(a.out, 'figure_manifest.json')) as f:
            for s in json.load(f):
                combine(s['rows'], s['row_labels'], s['col_labels'], s['out_base'], plt, titles=s['titles'],
                        legend_cell=tuple(s['legend_cell']))
                print(f"[XAI] rebuilt {s['out_base']}.png")
        print('ALL OK')
        return
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, HiResCAM
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
    CAMS = {'gradcam': GradCAM, 'gradcampp': GradCAMPlusPlus, 'hirescam': HiResCAM}

    exps = list(dict.fromkeys(d for p in a.exps for d in sorted(glob.glob(p))
                              if os.path.isfile(os.path.join(d, 'best_model.pth'))))
    if not exps:
        sys.exit('FAILED: no finished runs found')
    labels = a.labels if a.labels and len(a.labels) == len(exps) else [os.path.basename(e) for e in exps]
    os.makedirs(a.out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = build_test_dataset(a.test_set, [], a.data_root, a.split_file)
    n_img = min(len(ds), a.limit) if a.limit else len(ds)
    names = [os.path.splitext(f)[0] for f in ds.img_list[:n_img]]
    rng = np.random.default_rng(0)
    print(f'[XAI] {len(exps)} models x {n_img} images, methods {a.methods}')

    per_image, faith, area_fp = [], [], {}
    for exp, lab in zip(exps, labels):
        model, thr, cfg = load_run(exp, device)
        lm = LogitModel(model).eval()
        x0 = ds[0][0][None].to(device)
        lname, layer = target_layer(model, x0, a.stride)
        cams = {m: CAMS[m](model=lm, target_layers=[layer]) for m in a.methods}
        print(f"[XAI] {lab}: thr {thr:.2f}, CAM layer {lname} ({type(layer).__name__})")
        for i in range(n_img):
            x, tgt = ds[i]
            if tgt[3].max() < 0.5:
                continue
            x = x[None].to(device)
            with torch.no_grad():
                prob = torch.sigmoid(lm(x))[0, 0].float()
            R = regions(prob, tgt.to(device), thr)
            area_fp[names[i]] = area_fp.get(names[i], 0) + int(R['joint_fp'].sum())
            blur = None
            for t in TARGETS:
                reg = R[t]
                if int(reg.sum()) < a.min_px:
                    continue
                for m in a.methods:
                    cam = cams[m](input_tensor=x, targets=[RegionTarget(reg.float())])[0]
                    row = dict(model=lab, image=names[i], method=m, target=t, n_px=int(reg.sum()), **energy(cam, R))
                    if i < a.faith_n:
                        if blur is None:
                            blur = torch.zeros_like(x)
                        rel, auc = deletion(lm, x, cam, reg, blur)
                        row['deletion_auc'] = auc
                        faith.append(dict(model=lab, method=m, target=t, image=names[i], auc=auc, rel=rel))
                        if m == a.methods[0]:
                            rel_r, auc_r = deletion(lm, x, rng.random(cam.shape).astype(np.float32), reg, blur)
                            faith.append(dict(model=lab, method='random', target=t, image=names[i], auc=auc_r,
                                              rel=rel_r))
                    per_image.append(row)
            if i % 50 == 0:
                print(f'  {i}/{n_img}')
        del cams, lm, model
        torch.cuda.empty_cache()

    keys = sorted({k for r in per_image for k in r})
    with open(os.path.join(a.out, 'xai_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_image)
    agg = []
    for lab in labels:
        for m in a.methods:
            for t in TARGETS:
                rs = [r for r in per_image if r['model'] == lab and r['method'] == m and r['target'] == t]
                if not rs:
                    continue
                d = dict(model=lab, method=m, target=t, n_images=len(rs))
                for k in ('share_joint', 'share_brick', 'share_crack', 'ratio_joint', 'ratio_brick', 'ratio_crack'):
                    v = np.array([r[k] for r in rs], dtype=float)
                    d[k] = float(np.nanmean(v))
                agg.append(d)
    with open(os.path.join(a.out, 'xai_attribution.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()) if agg else ['model'])
        w.writeheader()
        w.writerows(agg)
    fagg = []
    for lab in labels:
        for m in list(a.methods) + ['random']:
            for t in TARGETS:
                rs = [r for r in faith if r['model'] == lab and r['method'] == m and r['target'] == t]
                if rs:
                    curve = np.mean([r['rel'] for r in rs], axis=0)
                    fagg.append(dict(model=lab, method=m, target=t, n_images=len(rs),
                                     deletion_auc=float(np.mean([r['auc'] for r in rs])),
                                     **{f'rel@{fr}': float(c) for fr, c in zip(FRACS, curve)}))
    with open(os.path.join(a.out, 'xai_faithfulness.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fagg[0].keys()) if fagg else ['model'])
        w.writeheader()
        w.writerows(fagg)

    fm = a.fig_method if a.fig_method in a.methods else a.methods[0]
    bar_files = []
    for t in TARGETS:
        rows = [r for r in agg if r['method'] == fm and r['target'] == t]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        xs = np.arange(len(rows))
        for k, (key, c) in enumerate((('ratio_joint', '#d4a017'), ('ratio_brick', '#8c564b'), ('ratio_crack', '#d62728'))):
            ax.bar(xs + (k - 1) * 0.26, [r[key] for r in rows], 0.26, color=c, label=key.split('_')[1])
        ax.axhline(1.0, color='k', lw=0.6, ls='--')
        ax.set_xticks(xs)
        ax.set_xticklabels([r['model'] for r in rows], rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('CAM pointing ratio')
        ax.set_title({'joint_fp': 'Joint false positives', 'joint_tp': 'Cracks inside joints',
                      'brick_tp': 'Cracks through bricks'}[t], fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        base = os.path.join(a.out, f'fig_xai_attribution_{t}')
        for ext in ('png', 'pdf'):
            fig.savefig(f'{base}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
        bar_files.append(f'{base}.png')
    if bar_files:
        combine([bar_files], [''], [], os.path.join(a.out, 'fig_xai_attribution_combined'), plt)

    if a.fig_ids:
        fig_ids = a.fig_ids
    else:
        tp_area = {}
        for r in per_image:
            if r['target'] == 'joint_tp' and r['method'] == a.methods[0]:
                tp_area[r['image']] = tp_area.get(r['image'], 0) + r['n_px']
        k = max(1, a.n_fig // 2)
        fig_ids = [n for n, _ in sorted(area_fp.items(), key=lambda z: -z[1])[:k]]
        fig_ids += [n for n, _ in sorted(tp_area.items(), key=lambda z: -z[1]) if n not in fig_ids][:a.n_fig - k]
    idx = {n: i for i, n in enumerate(names)}
    fig_ids = [n for n in fig_ids if n in idx]
    panels = {n: {'_img': None, '_gt': None} for n in fig_ids}
    pdir = os.path.join(a.out, 'panels')
    os.makedirs(pdir, exist_ok=True)
    for exp, lab in zip(exps, labels):
        model, thr, _ = load_run(exp, device)
        lm = LogitModel(model).eval()
        cam_m = CAMS[fm](model=lm, target_layers=[target_layer(model, ds[0][0][None].to(device), a.stride)[1]])
        for n in fig_ids:
            x, tgt = ds[idx[n]]
            img = to_rgb(x)
            x = x[None].to(device)
            with torch.no_grad():
                prob = torch.sigmoid(lm(x))[0, 0].float()
            R = regions(prob, tgt.to(device), thr)
            if panels[n]['_img'] is None:
                panels[n]['_img'] = os.path.join(pdir, n, 'input.png')
                panels[n]['_gt'] = os.path.join(pdir, n, 'gt_layout.png')
                save_png(img, panels[n]['_img'])
                save_png(overlay_layout(img, R), panels[n]['_gt'])
            p = os.path.join(pdir, n, f'{lab}_pred.png')
            save_png(overlay_pred(img, R), p)
            panels[n][(lab, 'pred')] = p
            for t in ('joint_fp', 'joint_tp'):
                if int(R[t].sum()) >= a.min_px:
                    cam = cam_m(input_tensor=x, targets=[RegionTarget(R[t].float())])[0]
                    p = os.path.join(pdir, n, f'{lab}_{fm}_{t}.png')
                    save_png(overlay_cam(img, cam, R[t]), p)
                    panels[n][(lab, t)] = p
                else:
                    what = "joint false positive" if t == "joint_fp" else "crack pixel found in a joint"
                    panels[n][(lab, t)] = f"TEXT:no {what}\n(< {a.min_px} px)"
        del cam_m, lm, model
        torch.cuda.empty_cache()
    nice = {'gradcam': 'Grad-CAM', 'gradcampp': 'Grad-CAM++', 'hirescam': 'HiResCAM'}.get(fm, fm)
    cols = ['Prediction', f'{nice}: joint FP', f'{nice}: crack in joint']
    manifest = []
    for n in fig_ids:
        rows = [[panels[n]['_img'], panels[n]['_gt'], None]]
        rlab = ['']
        tt = [['Input', 'GT: crack red, joint yellow', '']]
        for lab in labels:
            rows.append([panels[n].get((lab, 'pred')), panels[n].get((lab, 'joint_fp')),
                         panels[n].get((lab, 'joint_tp'))])
            rlab.append(lab)
            tt.append(cols if len(tt) == 1 else ['', '', ''])
        spec = dict(rows=rows, row_labels=rlab, col_labels=cols, titles=tt, legend_cell=[0, 2],
                    out_base=os.path.join(a.out, f'fig_xai_{n}_combined'))
        manifest.append(spec)
        combine(rows, rlab, cols, spec['out_base'], plt, titles=tt, legend_cell=(0, 2))
    with open(os.path.join(a.out, 'figure_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    lf, lax = plt.subplots(figsize=(1.9, 1.9))
    _draw_legend(lax, plt)
    for ext in ('png', 'pdf'):
        lf.savefig(os.path.join(pdir, f'legend.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(lf)
    with open(os.path.join(a.out, 'xai_summary.json'), 'w') as f:
        json.dump(dict(models=labels, exps=exps, methods=a.methods, fig_method=fm, fig_ids=fig_ids,
                       n_images=n_img, fracs=FRACS), f, indent=2)
    print(f'[XAI] done -> {a.out} ({len(per_image)} maps, figures for {fig_ids})')
    print('ALL OK')


if __name__ == '__main__':
    main()
