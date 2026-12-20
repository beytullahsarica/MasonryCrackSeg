import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.masonry_datasets import MEAN, STD, MasonryDataset, build_eval_transform, load_split
from losses.jac_loss import layout_target
from models.jacnet import JACNet
from explain import dilate, load_run, regions
from utils.inference import _ramp, pad_to_multiple
from utils.metrics import SweepMeter

BASELINES = ['hrsegnet_b16', 'unet_mnv4', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
             'unet_effvit', 'dinov2_s']
LAYOUT_MODELS = ['jac_a1_layout', 'jac_a1b_layout_loss', 'jac_a2_jrr', 'jac_a3_jrr_loss', 'jac_a4_full']
UK_MODELS = ['jac_a4_full', 'jac_a3_jrr_loss', 'jac_a1_layout', 'jac_a0_plain', 'unet_r34', 'segformer_b2',
             'upernet_cnxt', 'dinov2_s']
GRID = (1.0, 0.5, 0.25)
QUANT = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18)
WALL_R = (0.1, 0.2)


def exp_dir(a, name):
    return os.path.join(a.results, f'mc_grouped_{name}_base_s0')


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def dataset(a, name, part):
    sp = load_split(a.split_file)
    ds = MasonryDataset(a.data_root, [(name, i) for i in sp['datasets'][name][part]], build_eval_transform())
    idx = list(range(len(ds)))
    if a.limit:
        idx = sorted({int(i) for i in np.linspace(0, len(ds) - 1, a.limit)})
    sub = torch.utils.data.Subset(ds, idx)
    ids = [ds.items[i][1] for i in idx]
    return ids, torch.utils.data.DataLoader(sub, batch_size=1, num_workers=a.num_workers)


def manifest(a, name):
    with open(os.path.join(a.data_root, name, 'manifest.csv')) as f:
        return {r['id']: r for r in csv.DictReader(f)}


def maps(model, x):
    with torch.autocast('cuda', dtype=torch.float16):
        if getattr(model, 'use_layout', False):
            logit, lay, _ = model.forward_all(x)
            return torch.cat([torch.sigmoid(logit.float()), torch.softmax(lay.float(), 1)], 1)
        return model(x).float()


@torch.no_grad()
def predict_maps(model, x, tile=1024, overlap=0.25):
    h, w = x.shape[-2:]

    def full(t):
        tp, (th, tw) = pad_to_multiple(t, 32)
        return maps(model, tp)[..., :th, :tw]
    if h <= tile and w <= tile:
        return full(x)
    ov = int(tile * overlap)
    th, tw = min(tile, h), min(tile, w)

    def starts(n, t):
        s = list(range(0, max(n - tile, 0) + 1, tile - ov)) or [0]
        return s + [n - t] if s[-1] + t < n else s
    wgt = (_ramp(th, min(ov, th // 2), x.device)[:, None] * _ramp(tw, min(ov, tw // 2), x.device)[None])[None, None]
    out, norm = None, torch.zeros((1, 1, h, w), device=x.device)
    for y0 in starts(h, th):
        for x0 in starts(w, tw):
            p = full(x[..., y0:y0 + th, x0:x0 + tw])
            if out is None:
                out = torch.zeros((1, p.shape[1], h, w), device=x.device)
            out[..., y0:y0 + th, x0:x0 + tw] += p * wgt
            norm[..., y0:y0 + th, x0:x0 + tw] += wgt
    return out / norm


def train_brick_side(a):
    man, ids = manifest(a, 'MCrack1300'), load_split(a.split_file)['datasets']['MCrack1300']['train']
    v = np.array([float(man[i]['brick_side'] or 'nan') for i in ids])
    return float(np.median(v[v > 0]))


def part_layout(a, device):
    print('\n' + '=' * 30 + ' LAYOUT (MCrack1300 val) ' + '=' * 30)
    ids, loader = dataset(a, 'MCrack1300', 'val')
    man, rows, sizes = manifest(a, 'MCrack1300'), [], []
    for name in LAYOUT_MODELS:
        model, _, _ = load_run(exp_dir(a, name), device)
        modes = ['pred', 'gt', 'constant'] if model.use_jrr else ['pred']
        meters = {m: SweepMeter(device=device) for m in modes}
        conf = torch.zeros(3, 3, dtype=torch.float64)
        cj = torch.zeros(3, dtype=torch.float64)
        state, est, ref = {}, [], []

        def hook(_, args):
            x, pj, pb = args
            if state['mode'] == 'constant':
                return x, torch.full_like(pj, 1 / 3), torch.full_like(pb, 1 / 3)
            if state['mode'] == 'gt':
                g = F.interpolate(state['gt'], size=pj.shape[-2:], mode='area').to(pj.dtype)
                return x, g[:, 1:2], g[:, 0:1]
            return None
        h = model.jrr.register_forward_pre_hook(hook) if model.use_jrr else None
        for rid, (x, t) in zip(ids, loader):
            x, t = x.to(device), t.to(device)
            if t[:, 3].max() < 0.5:
                continue
            lab = layout_target(t)
            onehot = F.one_hot(lab, 3).permute(0, 3, 1, 2).float()
            H, W = x.shape[-2:]
            assert H % 32 == 0 and W % 32 == 0, 'val images must need no padding to /32'
            ph, pw = (-H) % model.patch, (-W) % model.patch
            state['gt'] = F.pad(onehot, (0, pw, 0, ph), mode='replicate')
            for m in modes:
                state['mode'] = m
                with torch.no_grad():
                    out = maps(model, x)
                meters[m].update(out[:, :1], t[:, :1])
                if m == 'pred':
                    pr = out[:, 1:].argmax(1)
                    conf += torch.bincount((lab * 3 + pr).flatten(), minlength=9).view(3, 3).double().cpu()
                    k = (t[:, 0] > 0.5) & (t[:, 2] > 0.5)
                    cj += torch.bincount(pr[k], minlength=3).double().cpu()
                    s, r = JACNet.brick_scale(out[:, 1:]), float(man[rid]['brick_side'] or 'nan')
                    if s and r > 0:
                        est.append(s), ref.append(r)
                        sizes.append(dict(model=name, id=rid, estimated=s, from_polygons=r))
        if h:
            h.remove()
        tp = conf.diag()
        iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
        ratio = np.array(est) / np.array(ref)
        row = dict(model=name, n_images=len(meters['pred'].per_image), iou_brick=float(iou[0]),
                   iou_joint=float(iou[1]), iou_other=float(iou[2]),
                   joint_precision=float(tp[1] / conf[:, 1].sum().clamp(min=1)),
                   joint_recall=float(tp[1] / conf[1].sum().clamp(min=1)),
                   crack_in_joint_seen_as_joint=float(cj[1] / cj.sum().clamp(min=1)),
                   brick_size_ratio_median=float(np.median(ratio)) if len(ratio) else float('nan'),
                   brick_size_within_25pct=float(np.mean(np.abs(ratio - 1) < 0.25)) if len(ratio) else float('nan'))
        for m in ('pred', 'gt', 'constant'):
            row[f'crack_ods_layout_{m}'] = meters[m].summary()['ods'] if m in meters else float('nan')
        rows.append(row)
        print(f'[LAYOUT] {name}: ' + ' '.join(f'{k}={v:.3f}' for k, v in row.items() if isinstance(v, float)))
        del model
        torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'layout_summary.csv'), rows)
    if sizes:
        write_csv(os.path.join(a.out, 'layout_brick_size.csv'), sizes)


def part_audit(a, device):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy import ndimage
    print('\n' + '=' * 30 + ' JOINT FALSE-POSITIVE AUDIT (MCrack1300 test) ' + '=' * 30)
    ids, loader = dataset(a, 'MCrack1300', 'test')
    probs, thrs = {}, {}
    for b in BASELINES:
        probs[b] = np.load(os.path.join(exp_dir(a, b), 'probs.npz'))
        with open(os.path.join(exp_dir(a, b), 'test_results.json')) as f:
            thrs[b] = float(json.load(f)['threshold_from_val'])
    cand, imgs = [], {}
    per_model = dict.fromkeys(BASELINES, 0)
    eight = np.ones((3, 3))
    mean, std = np.array(MEAN), np.array(STD)
    for rid, (x, t) in zip(ids, loader):
        tgt = t[0]
        if tgt[3].max() < 0.5:
            continue
        votes = np.zeros(tgt.shape[1:], np.float32)
        for b in BASELINES:
            p = torch.from_numpy(probs[b][rid].astype(np.float32) / 255)
            assert p.shape == tgt.shape[1:], f'{rid}: probs.npz is not at native size'
            votes += (p > thrs[b]).numpy()
            lab, n = ndimage.label(regions(p, tgt, thrs[b])['joint_fp'].numpy(), structure=eight)
            per_model[b] += int((np.bincount(lab.ravel(), minlength=1)[1:] >= a.min_px).sum())
        v = torch.from_numpy(votes)
        for stratum, level in (('consensus', 4.5), ('few', 0.5)):
            lab, n = ndimage.label(regions(v, tgt, level)['joint_fp'].numpy(), structure=eight)
            for k, sl in enumerate(ndimage.find_objects(lab), 1):
                m = lab == k
                if m.sum() < a.min_px or (stratum == 'few' and votes[m].max() > 4.5):
                    continue
                cand.append(dict(id=rid, stratum=stratum, area_px=int(m.sum()), max_votes=int(votes[m].max()),
                                 y0=sl[0].start, y1=sl[0].stop, x0=sl[1].start, x1=sl[1].stop, mask=m))
                imgs[rid] = np.clip(x[0].permute(1, 2, 0).numpy() * std + mean, 0, 1)
    rng = np.random.default_rng(0)
    chosen, total = [], {}
    for stratum, n_max in (('consensus', a.n_consensus), ('few', a.n_few)):
        c = [r for r in cand if r['stratum'] == stratum]
        total[stratum] = len(c)
        chosen += [c[i] for i in rng.permutation(len(c))[:n_max]]
    print(f'[AUDIT] isolated joint false positives >= {a.min_px} px per model: {per_model}')
    print(f'[AUDIT] regions found: {total}; in the sheets: {len(chosen)}')
    if not chosen:
        return
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    pdir = os.path.join(a.out, 'audit_panels')
    os.makedirs(pdir, exist_ok=True)
    key, blank, panels = [], [], []
    for n, r in enumerate(chosen, 1):
        img, m = imgs[r['id']], r.pop('mask')
        H, W = m.shape
        s = min(max(r['y1'] - r['y0'], r['x1'] - r['x0']) + 100, H, W)
        cy, cx = (r['y0'] + r['y1']) // 2, (r['x0'] + r['x1']) // 2
        y, xx = int(np.clip(cy - s // 2, 0, H - s)), int(np.clip(cx - s // 2, 0, W - s))
        raw = img[y:y + s, xx:xx + s]
        mt = torch.from_numpy(m)
        ring = (dilate(mt, 3) & ~dilate(mt, 1)).numpy()[y:y + s, xx:xx + s]
        mark = raw.copy()
        mark[ring] = (0, 1, 1)
        for what, im in (('raw', raw), ('marked', mark)):
            Image.fromarray((im * 255).astype(np.uint8)).resize((384, 384), Image.BICUBIC).save(
                os.path.join(pdir, f'{n:03d}_{what}.png'))
        panels.append((n, raw, mark))
        key.append(dict(number=n, **r))
        blank.append(dict(number=n, label='', note=''))
    write_csv(os.path.join(a.out, 'audit_key.csv'), key)
    lab_csv = os.path.join(a.out, 'audit_labels.csv')
    if not os.path.exists(lab_csv):
        write_csv(lab_csv, blank)
    per_page = 12
    for pg in range(0, len(panels), per_page):
        part = panels[pg:pg + per_page]
        fig, ax = plt.subplots(4, 6, figsize=(15, 10.8))
        for q in ax.ravel():
            q.axis('off')
        for k, (n, raw, mark) in enumerate(part):
            i, j = divmod(k, 3)
            ax[i, 2 * j].imshow(raw)
            ax[i, 2 * j].set_title(f'{n}', fontsize=14, fontweight='bold')
            ax[i, 2 * j + 1].imshow(mark)
            ax[i, 2 * j + 1].set_title(f'{n} (region outlined)', fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f'audit_sheet_{pg // per_page + 1}.png'), dpi=110)
        plt.close(fig)
    with open(os.path.join(a.out, 'audit_summary.json'), 'w') as f:
        json.dump(dict(per_model=per_model, regions_found=total, in_sheets=len(chosen)), f, indent=1)


def box_max(x, r):
    k = 2 * r + 1
    return F.max_pool2d(F.max_pool2d(x, (k, 1), 1, (r, 0)), (1, k), 1, (0, r))


def wide_other(lay, r):
    o = (lay.argmax(1, keepdim=True) == 2).float()
    eroded = 1 - box_max(1 - o, r)
    return box_max(eroded, r) > 0.5


def uk_part(rid):
    n = int(rid.rsplit('_', 1)[1])
    return 'dev' if n <= 30 else ('buffer' if n <= 35 else 'heldout')


def f1_of(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn'))
    return 2 * tp / max(2 * tp + fp + fn, 1)


def part_uk(a, device):
    print('\n' + '=' * 30 + ' UK: SCALE AND WALL MASK ' + '=' * 30)
    target = train_brick_side(a)
    print(f'[UK] target brick side (median of the MCrack1300 training images): {target:.1f} px')
    sp = load_split(a.split_file)
    parts = {}
    for i in sp['datasets']['UKMasonry2026']['test']:
        parts.setdefault(sp['group'][i], set()).add(uk_part(i))
    assert not any({'dev', 'heldout'} <= p for p in parts.values()), 'a UK photo group is in dev and held out'
    ids, loader = dataset(a, 'UKMasonry2026', 'test')
    runs = {m: load_run(exp_dir(a, m), device)[:2] for m in UK_MODELS}
    rows, scales = [], []
    for n, (rid, (x, t)) in enumerate(zip(ids, loader)):
        x, gt = x.to(device), t[:, :1].to(device) > 0.5
        H, W = x.shape[-2:]
        shared = None
        for name, (model, thr) in runs.items():
            def add(setting, scale, prob):
                P = F.interpolate(prob, size=(H, W), mode='bilinear', align_corners=False) > thr
                tp = int((P & gt).sum())
                rows.append(dict(id=rid, part=uk_part(rid), model=name, setting=setting, scale=scale, tp=tp,
                                 fp=int(P.sum()) - tp, fn=int(gt.sum()) - tp))

            def run(s):
                xs = x if s == 1 else F.interpolate(x, size=(round(H * s), round(W * s)), mode='bilinear',
                                                    align_corners=False, antialias=True)
                return predict_maps(model, xs)

            def settings(tag, s, out):
                add(tag, s, out[:, :1])
                if out.shape[1] == 4:
                    for r in WALL_R:
                        drop = wide_other(out[:, 1:], max(1, round(r * target)))
                        add(f'{tag}+wall{r}', s, out[:, :1] * ~drop)
            est = []
            for s in GRID:
                out = run(s)
                settings(f'x{s}', s, out)
                if out.shape[1] == 4:
                    st = 2 if s == 1 else 1
                    b = JACNet.brick_scale(out[:, 1:, ::st, ::st])
                    if b:
                        est.append((abs(np.log(b * st / target)), s, b * st))
                del out
            if getattr(model, 'use_layout', False):
                s_est = 1.0
                if est:
                    _, s, b = min(est)
                    s_est = float(np.clip(s * target / b, QUANT[-1], 1.0))
                s_q = min(QUANT, key=lambda q: abs(np.log(q / s_est)))
                scales.append(dict(id=rid, model=name, scale=s_est, scale_used=s_q,
                                   **{f'brick_px_at_{g}': next((b for _, s, b in est if s == g), '') for g in GRID}))
                if shared is None:
                    shared = s_q
            else:
                s_q = shared
            settings('brick', s_q, run(s_q))
        if n % 10 == 0:
            print(f'  {n}/{len(ids)}', flush=True)
        write_csv(os.path.join(a.out, 'uk_per_image.csv'), rows)
        write_csv(os.path.join(a.out, 'uk_scales.csv'), scales)
    uk_summary(a, rows)


def uk_summary(a, rows):
    out, rng = [], np.random.default_rng(0)
    for name in UK_MODELS:
        by = {}
        for r in rows:
            if r['model'] == name:
                by.setdefault(r['setting'], []).append(r)
        dev = {s: f1_of([r for r in v if r['part'] == 'dev']) for s, v in by.items()}
        best = max(dev, key=dev.get)
        print(f'[UK] {name} dev F1: ' + ' '.join(f'{s}={v:.3f}' for s, v in dev.items()))
        held = {s: {r['id']: r for r in by[s] if r['part'] == 'heldout'} for s in ('x1.0', best)}
        ids = sorted(held['x1.0'])
        if not ids:
            continue
        blocks = {}
        for i in ids:
            blocks.setdefault(int(i.rsplit('_', 1)[1]) // 5, []).append(i)
        blocks = list(blocks.values())
        diff = []
        for _ in range(2000):
            pick = [i for b in rng.integers(0, len(blocks), len(blocks)) for i in blocks[b]]
            diff.append(f1_of([held[best][i] for i in pick]) - f1_of([held['x1.0'][i] for i in pick]))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        row = dict(model=name, chosen_on_dev=best, dev_f1_native=dev['x1.0'], dev_f1_chosen=dev[best],
                   heldout_f1_native=f1_of(list(held['x1.0'].values())),
                   heldout_f1_chosen=f1_of(list(held[best].values())), gain_ci_low=lo, gain_ci_high=hi,
                   n_heldout=len(ids))
        out.append(row)
        print(f"[UK] {name}: chosen {best} | held-out F1 {row['heldout_f1_native']:.3f} -> "
              f"{row['heldout_f1_chosen']:.3f} (gain 95% CI {lo:+.3f} to {hi:+.3f}, {len(ids)} photos)")
    if out:
        write_csv(os.path.join(a.out, 'uk_summary.csv'), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['layout', 'audit', 'uk'], choices=['layout', 'audit', 'uk'])
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--data_root', default=os.path.join(ROOT, 'datasets_prepared'))
    ap.add_argument('--split_file', default=os.path.join(ROOT, 'splits/masonry_grouped_v1.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results/diagnose'))
    ap.add_argument('--min_px', type=int, default=30)
    ap.add_argument('--n_consensus', type=int, default=60)
    ap.add_argument('--n_few', type=int, default=36)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='smoke: this many images per part')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda')
    for p in a.parts:
        {'layout': part_layout, 'audit': part_audit, 'uk': part_uk}[p](a, device)
    print('[DIAGNOSE] done ->', a.out)


if __name__ == '__main__':
    main()
