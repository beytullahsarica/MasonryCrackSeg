import argparse
import csv
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import build_test_dataset
from explain_wall import load, predict_maps, check, read_counts, csv_path, run_dir, CHECK_MAX
from utils import paper_style as ps
import matplotlib.pyplot as plt

N_BOOT = 10000
NBINS = 1000
STRUCT = np.ones((3, 3), bool)
PAIRS = (('wall_a0_G1', 'jac_a0_plain'), ('wall_upernet_G1', 'upernet_cnxt'), ('wall_segformer_G1', 'segformer_b2'),
         ('wall_a0_G1', 'dinov2_s'), ('wall_a0_G1', 'wall_a0_G0'), ('wall_upernet_G1', 'wall_upernet_G0'),
         ('wall_a0_G0', 'jac_a0_plain'), ('wall_upernet_G0', 'upernet_cnxt'),
         ('wall_segformer_G1', 'wall_segformer_G0'), ('wall_segformer_G0', 'segformer_b2'))
NETS = {'DINOv2-S': ('jac_a0_plain', 'wall_a0_G0', 'wall_a0_G1'), 'UPerNet': ('upernet_cnxt', 'wall_upernet_G0', 'wall_upernet_G1'),
        'SegFormer-B2': ('segformer_b2', 'wall_segformer_G0', 'wall_segformer_G1')}
LABEL = {'jac_a0_plain': 'plain', 'upernet_cnxt': 'plain', 'segformer_b2': 'plain', 'wall_a0_G0': 'pastes only',
         'wall_upernet_G0': 'pastes only', 'wall_segformer_G0': 'pastes only', 'wall_a0_G1': 'WAT', 'wall_upernet_G1': 'WAT', 'wall_segformer_G1': 'WAT'}


def models_of(pairs):
    out = []
    for p in pairs:
        for m in p:
            if m not in out:
                out.append(m)
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def blocks(x, first):
    s, n, k = x.shape
    b = np.zeros((s, 13, k))
    for j in range(n):
        b[:, (first + j - 36) // 5] += x[:, j]
    return b


def two_level(Ba, Bb, stat, rng):
    idx = rng.integers(0, Ba.shape[1], (N_BOOT, Ba.shape[1]))
    sa = rng.integers(0, Ba.shape[0], (N_BOOT, Ba.shape[0]))
    sb = rng.integers(0, Bb.shape[0], (N_BOOT, Bb.shape[0]))
    ta = Ba[sa[:, :, None], idx[:, None, :]].sum((1, 2))
    tb = Bb[sb[:, :, None], idx[:, None, :]].sum((1, 2))
    return stat(ta) - stat(tb)


def blocks_only(Ba, Bb, stat, rng):
    idx = rng.integers(0, Ba.shape[1], (N_BOOT, Ba.shape[1]))
    return stat(Ba.sum(0)[idx].sum(1)) - stat(Bb.sum(0)[idx].sum(1))


def f1_of(t):
    return 2 * t[..., 0] / np.maximum(t[..., 1] + t[..., 2], 1)


def ci(v):
    lo, hi = np.percentile(v, (2.5, 97.5))
    return float(lo), float(hi)


def part_seedci(a):
    seeds = (0, 1, 2)
    C = {}
    for m in models_of(PAIRS):
        try:
            got = []
            for s in seeds:
                r = read_counts(csv_path(m, s))
                got.append([r[p] for p in range(36, 101)])
            C[m] = np.array(got, float)
        except (OSError, KeyError) as e:
            print(f'[seedci] skip {m}: {e}')
    rows, L = [], ['SEED-INCLUSIVE INTERVALS, UK photos 036-100 (F1 from pooled pixel counts; 13 blocks of 5 photos; '
                   f'{N_BOOT} resamples)', '']
    for hi, lo in PAIRS:
        if hi not in C or lo not in C:
            L.append(f'  {hi} vs {lo}: missing runs, skipped')
            continue
        A, B = C[hi], C[lo]
        fa, fb = f1_of(A.sum(1)), f1_of(B.sum(1))
        gain = float(fa.mean() - fb.mean())
        per_seed = (fa[:, None] - fb[None, :]).ravel()
        rng = np.random.default_rng(0)
        Ba, Bb = blocks(A, 36), blocks(B, 36)
        c2 = ci(two_level(Ba, Bb, f1_of, rng))
        c1 = ci(blocks_only(Ba, Bb, f1_of, np.random.default_rng(0)))
        rows.append(dict(model=hi, reference=lo, f1=float(fa.mean()), f1_ref=float(fb.mean()), gain=gain,
                         ci2_lo=c2[0], ci2_hi=c2[1], ci_blocks_lo=c1[0], ci_blocks_hi=c1[1],
                         seedpair_min=float(per_seed.min()), seedpair_max=float(per_seed.max()),
                         seedpairs_positive=int((per_seed > 0).sum())))
        L.append(f'  {hi:18s} vs {lo:16s} gain {gain:+.3f}  two-level CI [{c2[0]:+.3f}, {c2[1]:+.3f}]  '
                 f'(blocks only [{c1[0]:+.3f}, {c1[1]:+.3f}])  9 seed pairs {per_seed.min():+.3f} .. {per_seed.max():+.3f}, '
                 f'{(per_seed > 0).sum()}/9 > 0')
    L += ['', 'decision rule re-check (WAT vs the same network: two-level CI above zero):']
    for r in rows:
        if r['model'].endswith('_G1') and r['reference'] in ('jac_a0_plain', 'upernet_cnxt', 'segformer_b2'):
            L.append(f'  {r["model"]}: lower bound {r["ci2_lo"]:+.3f} -> {"PASS" if r["ci2_lo"] > 0 else "FAIL"}')
    write_csv(os.path.join(a.out, 'seed_ci.csv'), rows)
    return L


def gt_cache(ds, photos, a, device):
    cache, widths = {}, []
    for i, num in photos:
        gt = ds[i][1][0].numpy() > 0.5
        lab, k = ndi.label(gt, STRUCT)
        size = np.bincount(lab.ravel(), minlength=k + 1)
        keep = size >= a.min_px
        keep[0] = False
        lab[~keep[lab]] = 0
        ids = np.flatnonzero(keep)
        w = 2 * np.asarray(ndi.maximum(ndi.distance_transform_edt(gt), lab, ids)) if len(ids) else np.zeros(0)
        flat = np.flatnonzero(lab.ravel())
        cache[num] = dict(i=i, flat=torch.as_tensor(flat, device=device), comp=torch.as_tensor(lab.ravel()[flat], device=device),
                          ids=ids, width=dict(zip(ids.tolist(), w.tolist())))
        widths += w.tolist()
        print(f'  [gt] {num:03d}: {len(ids)} labelled cracks', flush=True)
    return cache, float(np.median(widths)) if widths else 0.0


def dilate(m, r):
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def part_crack(a, ds, photos, device):
    cache, wmed = gt_cache(ds, photos, a, device)
    models = [m for m in models_of(PAIRS) if all(os.path.isfile(os.path.join(run_dir(m, s), 'best_model.pth')) for s in a.seeds)]
    print(f'[crack] models {models}; width split at {wmed:.1f} px', flush=True)
    rows, aprows, prrows, trows = [], [], [], []
    for name in models:
        for s in a.seeds:
            mdl, thr, tile, ov = load(run_dir(name, s), device)
            ref = read_counts(csv_path(name, s))
            hp, hn = (torch.zeros(NBINS, dtype=torch.float64, device=device) for _ in range(2))
            for j, (i, num) in enumerate(photos):
                x, tgt = ds[i]
                x, gt = x[None].to(device), tgt[0].to(device) > 0.5
                torch.cuda.synchronize()
                t0 = time.time()
                p = predict_maps(mdl, x, tile, ov)[0, 0]
                torch.cuda.synchronize()
                dt = time.time() - t0
                if j:
                    trows.append(dict(model=name, seed=s, photo=num, h=int(x.shape[-2]), w=int(x.shape[-1]), sec=dt))
                P = p > thr
                check(ref, num, P, gt, f'{name} s{s}')
                hp += torch.histc(p[gt], NBINS, 0, 1).double()
                hn += torch.histc(p[~gt], NBINS, 0, 1).double()
                c = cache[num]
                near = dilate(P, a.tol).reshape(-1)[c['flat']]
                hit = set(torch.unique(c['comp'][near]).tolist())
                wide = [q for q in c['ids'].tolist() if c['width'][q] > wmed]
                lp, k = ndi.label(P.cpu().numpy(), STRUCT)
                size = np.bincount(lp.ravel(), minlength=k + 1)
                valid = np.flatnonzero(size >= a.min_px)
                valid = valid[valid > 0]
                touch = np.unique(lp[dilate(gt, a.tol).cpu().numpy() & (lp > 0)])
                rows.append(dict(model=name, seed=s, photo=num, tp=int((P & gt).sum()), pred=int(P.sum()), gt=int(gt.sum()),
                                 cracks=len(c['ids']), found=len(hit), wide=len(wide), wide_found=len(hit & set(wide)),
                                 regions=len(valid), fa_regions=int(len(np.setdiff1d(valid, touch)))))
            pos, neg = hp.flip(0).cumsum(0).cpu().numpy(), hn.flip(0).cumsum(0).cpu().numpy()
            prec, rec = pos / np.maximum(pos + neg, 1), pos / max(pos[-1], 1)
            ap = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
            aprows.append(dict(model=name, seed=s, ap=ap))
            for t in range(0, NBINS, 10):
                prrows.append(dict(model=name, seed=s, threshold=1 - (t + 1) / NBINS, precision=float(prec[t]), recall=float(rec[t])))
            print(f'  [crack] {name} s{s}: AP {ap:.3f}', flush=True)
            del mdl
            torch.cuda.empty_cache()
    write_csv(os.path.join(a.out, 'crack_per_photo.csv'), rows)
    write_csv(os.path.join(a.out, 'ap.csv'), aprows)
    write_csv(os.path.join(a.out, 'pr_curves.csv'), prrows)
    write_csv(os.path.join(a.out, 'timing.csv'), trows)

    L = [f'CRACK-LEVEL RESULTS, UK photos {photos[0][1]:03d}-{photos[-1][1]:03d}, seeds {a.seeds}; crack = component >= '
         f'{a.min_px} px, found within {a.tol} px; wide = max width > {wmed:.1f} px (median)', '']
    n_ph = len(photos)
    summ = {}
    for name in models:
        r = [q for q in rows if q['model'] == name]
        ap = [q['ap'] for q in aprows if q['model'] == name]
        t = [q['sec'] for q in trows if q['model'] == name]
        tot = {k: sum(q[k] for q in r) for k in ('cracks', 'found', 'wide', 'wide_found', 'regions', 'fa_regions')}
        d = dict(model=name, cracks_per_photo=tot['cracks'] / len(r), found_share=tot['found'] / max(tot['cracks'], 1),
                 wide_found_share=tot['wide_found'] / max(tot['wide'], 1),
                 thin_found_share=(tot['found'] - tot['wide_found']) / max(tot['cracks'] - tot['wide'], 1),
                 fa_regions_per_photo=tot['fa_regions'] / len(r), regions_per_photo=tot['regions'] / len(r),
                 ap=float(np.mean(ap)), ap_sd=float(np.std(ap, ddof=1)) if len(ap) > 1 else 0.0,
                 sec_per_photo_median=float(np.median(t)) if t else float('nan'))
        summ[name] = d
        L.append(f'  {name:18s} cracks found {d["found_share"]:.1%} (wide {d["wide_found_share"]:.1%}, thin '
                 f'{d["thin_found_share"]:.1%}); false-alarm regions / photo {d["fa_regions_per_photo"]:.1f} of '
                 f'{d["regions_per_photo"]:.1f}; AP {d["ap"]:.3f} +- {d["ap_sd"]:.3f}; {d["sec_per_photo_median"]:.2f} s / photo')
    write_csv(os.path.join(a.out, 'crack_models.csv'), list(summ.values()))

    prow = []
    if n_ph == 65 and len(a.seeds) == 3:
        L += ['', 'pairs (two-level bootstrap, 95% CI):']
        def arr(m):
            x = np.zeros((3, 65, 6))
            for q in rows:
                if q['model'] == m:
                    x[a.seeds.index(q['seed']), q['photo'] - 36] = [q[k] for k in ('found', 'cracks', 'fa_regions', 'wide_found', 'wide', 'pred')]
            return blocks(x, 36)
        share = lambda t: t[..., 0] / np.maximum(t[..., 1], 1)
        fapp = lambda t: t[..., 2] / (65 * 3)
        for hi, lo in PAIRS:
            if hi not in summ or lo not in summ:
                continue
            Ba, Bb = arr(hi), arr(lo)
            rng = np.random.default_rng(0)
            c_f = ci(two_level(Ba, Bb, share, rng))
            c_r = ci(two_level(Ba, Bb, fapp, rng))
            d = dict(model=hi, reference=lo,
                     found_share_diff=summ[hi]['found_share'] - summ[lo]['found_share'], found_ci_lo=c_f[0], found_ci_hi=c_f[1],
                     fa_regions_diff=summ[hi]['fa_regions_per_photo'] - summ[lo]['fa_regions_per_photo'],
                     fa_ci_lo=c_r[0], fa_ci_hi=c_r[1],
                     fa_regions_change_pct=100 * (summ[hi]['fa_regions_per_photo'] / max(summ[lo]['fa_regions_per_photo'], 1e-9) - 1),
                     ap_diff=summ[hi]['ap'] - summ[lo]['ap'])
            prow.append(d)
            L.append(f'  {hi:18s} vs {lo:16s} cracks found {d["found_share_diff"]:+.3f} [{c_f[0]:+.3f}, {c_f[1]:+.3f}]; '
                     f'FA regions / photo {d["fa_regions_diff"]:+.1f} [{c_r[0]:+.1f}, {c_r[1]:+.1f}] '
                     f'({d["fa_regions_change_pct"]:+.0f}%); AP {d["ap_diff"]:+.3f}')
        write_csv(os.path.join(a.out, 'crack_pairs.csv'), prow)
    L += ['', f'check vs test runs: largest difference in predicted pixels {CHECK_MAX["pred_rel"]:.2%} '
              f'({CHECK_MAX["where"] or "none"})']
    if trows:
        L.append(f'photo size {np.median([q["h"] * q["w"] for q in trows]) / 1e6:.1f} MP (median)')
    pr_figures(a, prrows, summ)
    return L


def pr_figures(a, prrows, summ):
    ps.setup()
    figdir = os.path.join(a.out, 'figures')
    col = {'plain': ps.OI['black'], 'pastes only': ps.OI['orange'], 'WAT': ps.OI['blue']}

    def draw(ax, net):
        for m in NETS[net]:
            if m not in summ:
                continue
            for s in a.seeds:
                q = [r for r in prrows if r['model'] == m and r['seed'] == s]
                ax.plot([r['recall'] for r in q], [r['precision'] for r in q], color=col[LABEL[m]], lw=0.8, alpha=0.8,
                        label=f'{LABEL[m]} (AP {summ[m]["ap"]:.3f})' if s == a.seeds[0] else None)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(net)
        ax.legend(frameon=False, loc='upper right')

    for k, net in enumerate(NETS):
        fig, ax = plt.subplots(figsize=(ps.WIDTH['single'] * 0.75, ps.WIDTH['single'] * 0.7))
        draw(ax, net)
        ps.save(fig, figdir, f'pr_{net.split("-")[0].lower()}')
    fig, axs = plt.subplots(1, 3, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] * 0.33))
    for k, net in enumerate(NETS):
        draw(axs[k], net)
        ps.panel_label(axs[k], k)
    fig.tight_layout()
    ps.save(fig, figdir, 'pr_combined')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['seedci', 'crack'], choices=['seedci', 'crack'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--limit', type=int, default=0, help='first N photos only (debug)')
    ap.add_argument('--min_px', type=int, default=30)
    ap.add_argument('--tol', type=int, default=5)
    ap.add_argument('--data_root', default='datasets_prepared')
    ap.add_argument('--split_file', default='splits/masonry_grouped_v1.json')
    ap.add_argument('--out', default='results/revision_r1')
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    for part in a.parts:
        if part == 'seedci':
            L = part_seedci(a)
        else:
            ds = build_test_dataset('UKMasonry2026', [], a.data_root, a.split_file)
            photos = sorted(((i, int(re.search(r'(\d{3})', f).group(1))) for i, f in enumerate(ds.img_list)), key=lambda t: t[1])
            photos = [p for p in photos if p[1] >= 36]
            if a.limit:
                photos = photos[:a.limit]
            L = part_crack(a, ds, photos, 'cuda')
        with open(os.path.join(a.out, f'summary_{part}.txt'), 'w') as fh:
            fh.write('\n'.join(L) + '\n')
        print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
