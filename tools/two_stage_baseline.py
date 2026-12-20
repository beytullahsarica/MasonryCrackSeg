import argparse
import csv
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import build_test_dataset
from data.wall_aug import ADE_NONWALL
from explain_wall import load, predict_maps, check, read_counts, csv_path, run_dir, hand_mask, CHECK_MAX
from revision_analysis import two_level, blocks, ci, f1_of, write_csv
from transformers import SegformerForSemanticSegmentation

PARSER = 'weights/segformer-b5-finetuned-ade-640-640'
MASONRY = ('wall', 'building', 'house', 'column', 'skyscraper', 'fireplace')
PLAIN = {'DINOv2-S': 'jac_a0_plain', 'UPerNet': 'upernet_cnxt', 'SegFormer-B2': 'segformer_b2'}
WAT = {'DINOv2-S': 'wall_a0_G1', 'UPerNet': 'wall_upernet_G1', 'SegFormer-B2': 'wall_segformer_G1'}
RS = ('r0', 'r1pct', 'soft', 'soft_r1pct')


@torch.no_grad()
def class_probs(parser, groups, x):
    h, w = x.shape[-2:]
    s = 640 / min(h, w)
    xs = F.interpolate(x, size=(round(h * s), round(w * s)), mode='bilinear', align_corners=False)
    with torch.autocast('cuda', dtype=torch.float16):
        lg = parser(pixel_values=xs).logits.float()
    q = lg.softmax(1)
    pm = torch.cat([q[:, g].sum(1, keepdim=True) for g in groups], 1)
    return F.interpolate(pm, size=(h, w), mode='bilinear', align_corners=False)[0]


def dilate(m, r):
    if r <= 0:
        return m
    t = m[None, None].half()
    t = F.max_pool2d(t, (2 * r + 1, 1), 1, (r, 0))
    t = F.max_pool2d(t, (1, 2 * r + 1), 1, (0, r))
    return t[0, 0] > 0


def n(m):
    return int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--limit', type=int, default=0, help='first N photos only (debug)')
    ap.add_argument('--hand_dir', default='wall_outlines')
    ap.add_argument('--data_root', default='datasets_prepared')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--out', default='results/two_stage')
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    device = 'cuda'
    ds = build_test_dataset('UKMasonry2026', [], a.data_root, a.split_file)
    photos = sorted(((i, int(re.search(r'(\d{3})', f).group(1))) for i, f in enumerate(ds.img_list)), key=lambda t: t[1])
    photos = [p for p in photos if p[1] >= 36]
    if a.limit:
        photos = photos[:a.limit]

    parser = SegformerForSemanticSegmentation.from_pretrained(PARSER).to(device).eval()
    lab = parser.config.id2label
    ids = [int(k) for k, v in lab.items() if v in MASONRY]
    assert len(ids) == len(MASONRY), f'masonry classes not all found: {[lab[str(i)] if str(i) in lab else i for i in ids]}'
    print(f'[two_stage] parser {PARSER}: classes {[lab[i] if i in lab else lab[str(i)] for i in ids]}', flush=True)
    ids_nw = [k - 1 for k in sorted(ADE_NONWALL)]
    print(f'[two_stage] soft mask removes: {[(ADE_NONWALL[k + 1], lab[k]) for k in ids_nw]}', flush=True)

    masks, ptime, hand = {}, [], []
    for j, (i, num) in enumerate(photos):
        x, tgt = ds[i]
        x, gt = x[None].to(device), tgt[0].to(device) > 0.5
        torch.cuda.synchronize()
        t0 = time.time()
        pr = class_probs(parser, (ids, ids_nw), x)
        M, S = pr[0] > 0.5, pr[1] <= 0.5
        torch.cuda.synchronize()
        if j:
            ptime.append(time.time() - t0)
        r1 = max(1, round(0.01 * max(M.shape)))
        mm = {'r0': M, 'r1pct': dilate(M, r1), 'soft': S, 'soft_r1pct': dilate(S, r1)}
        masks[num] = {k: np.packbits(v.cpu().numpy().ravel()) for k, v in mm.items()}
        stem = os.path.splitext(ds.img_list[i])[0]
        H = hand_mask(a.hand_dir, stem, gt.shape) if os.path.isdir(a.hand_dir) else None
        if H is not None and H.any():
            W = torch.as_tensor(H, device=device)
            hand.append(dict(photo=num, nonwall_iou=n(~M & ~W) / max(n(~M | ~W), 1),
                             nonwall_iou_r1pct=n(~mm['r1pct'] & ~W) / max(n(~mm['r1pct'] | ~W), 1),
                             nonwall_iou_soft=n(~S & ~W) / max(n(~S | ~W), 1)))
        print(f'  [mask] {num:03d}: masonry {M.float().mean():.1%}, dilated {mm["r1pct"].float().mean():.1%} (r = {r1} px); '
              f'labelled crack px outside: {n(gt & ~M)}/{n(gt)}', flush=True)

    rows = []
    for net, name in PLAIN.items():
        for s in a.seeds:
            mdl, thr, tile, ov = load(run_dir(name, s), device)
            ref = read_counts(csv_path(name, s))
            for i, num in photos:
                x, tgt = ds[i]
                x, gt = x[None].to(device), tgt[0].to(device) > 0.5
                P = predict_maps(mdl, x, tile, ov)[0, 0] > thr
                check(ref, num, P, gt, f'{name} s{s}')
                r = dict(net=net, model=name, seed=s, photo=num, gt=n(gt), tp=n(P & gt), pred=n(P))
                for k in RS:
                    M = torch.as_tensor(np.unpackbits(masks[num][k])[:gt.numel()].reshape(gt.shape).astype(bool), device=device)
                    r.update({f'tp_{k}': n(P & gt & M), f'pred_{k}': n(P & M), f'gt_out_{k}': n(gt & ~M)})
                rows.append(r)
            del mdl
            torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'per_photo.csv'), rows)
    write_csv(os.path.join(a.out, 'hand.csv'), hand)

    L = [f'TWO-STAGE BASELINE (scene parser mask), UK photos {photos[0][1]:03d}-{photos[-1][1]:03d}, seeds {a.seeds}', '',
         f'parser: {np.median(ptime) if ptime else float("nan"):.2f} s / photo (median, V100, fp16)']
    if hand:
        L.append(f'hand outlines ({len(hand)} photos): parser non-masonry IoU {np.mean([h["nonwall_iou"] for h in hand]):.3f} '
                 f'(mean per photo), dilated {np.mean([h["nonwall_iou_r1pct"] for h in hand]):.3f}, '
                 f'soft {np.mean([h["nonwall_iou_soft"] for h in hand]):.3f}')
    r0 = [q for q in rows if q['model'] == PLAIN['DINOv2-S'] and q['seed'] == a.seeds[0]]
    for k in RS:
        L.append(f'labelled crack pixels outside the mask ({k}): {sum(q[f"gt_out_{k}"] for q in r0) / max(sum(q["gt"] for q in r0), 1):.1%}')
    L.append('')

    def counts(rr, k):
        tp, pr = ('tp', 'pred') if not k else (f'tp_{k}', f'pred_{k}')
        x = np.zeros((len(a.seeds), len(photos), 3))
        for q in rr:
            x[a.seeds.index(q['seed']), q['photo'] - photos[0][1]] = (q[tp], q[pr], q['gt'])
        return x

    def wat_counts(name):
        x = np.zeros((len(a.seeds), len(photos), 3))
        for si, s in enumerate(a.seeds):
            r = read_counts(csv_path(name, s))
            x[si] = [r[num] for _, num in photos]
        return x

    mrows, prow = [], []
    full = len(photos) == 65 and len(a.seeds) == 3
    for net, name in PLAIN.items():
        rr = [q for q in rows if q['model'] == name]
        V = {'plain': counts(rr, '')}
        V.update({f'masked_{k}': counts(rr, k) for k in RS})
        try:
            V['WAT'] = wat_counts(WAT[net])
        except (OSError, KeyError):
            pass
        for v, x in V.items():
            t = x.sum(1)
            p, rc, f = t[:, 0] / np.maximum(t[:, 1], 1), t[:, 0] / np.maximum(t[:, 2], 1), f1_of(t)
            mrows.append(dict(net=net, variant=v, precision=float(p.mean()), recall=float(rc.mean()), f1=float(f.mean()),
                              f1_sd=float(f.std(ddof=1)) if len(f) > 1 else 0.0))
            L.append(f'  {net:13s} {v:14s} P {p.mean():.3f}  R {rc.mean():.3f}  F1 {f.mean():.3f}')
        if full:
            for hi, lo in [(f'masked_{k}', 'plain') for k in RS] + [('WAT', f'masked_{k}') for k in RS]:
                if hi not in V or lo not in V:
                    continue
                Ba, Bb = blocks(V[hi], 36), blocks(V[lo], 36)
                g = float(f1_of(V[hi].sum(1)).mean() - f1_of(V[lo].sum(1)).mean())
                c = ci(two_level(Ba, Bb, f1_of, np.random.default_rng(0)))
                prow.append(dict(net=net, model=hi, reference=lo, f1_gain=g, ci_lo=c[0], ci_hi=c[1]))
                L.append(f'    {hi} vs {lo}: F1 {g:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]')
        L.append('')
    write_csv(os.path.join(a.out, 'models.csv'), mrows)
    write_csv(os.path.join(a.out, 'pairs.csv'), prow)
    L.append(f'check vs test runs: largest difference in predicted pixels {CHECK_MAX["pred_rel"]:.2%} ({CHECK_MAX["where"] or "none"})')
    with open(os.path.join(a.out, 'summary.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
