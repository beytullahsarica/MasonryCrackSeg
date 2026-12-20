import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

SPLITS = ('train', 'val', 'test')
MC_CATS = {0: 'crack-brick', 1: 'brick', 2: 'broken_brick', 3: 'crack'}
MC_CRACK, MC_BRICK = {3}, {1, 2}
THUMB = 64
BANDS = [1.0001, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60]


def strip_ext_suffix(name):
    while re.search(r'_(jpg|jpeg|png)$', name, re.I):
        name = re.sub(r'_(jpg|jpeg|png)$', '', name, flags=re.I)
    return name


def mc_family_group(name):
    m = re.match(r'^(\d{4})[-_]\d+$', name)
    if m:
        return 'mc_campus', f'photo_mc_{m.group(1)}'
    m = re.match(r'^l(\d+)_\d+$', name)
    if m:
        return 'mc_campus_l', f'photo_mc_l{m.group(1)}'
    m = re.match(r'^([a-z])_(\d+)_\d+$', name)
    if m:
        return 'mc_dais_name', f'photo_dais_{m.group(1)}_{m.group(2)}'
    if re.match(r'^\d{5}$', name):
        return 'mc_num5', f'img_mc_{name}'
    if re.match(r'^\d{1,3}$', name):
        return 'mc_num1to3', f'img_mc_{name}'
    return 'mc_other', f'img_mc_{name}'


def read_mcrack(root):
    recs, seen = [], set()
    for rf_split in ('train', 'valid', 'test'):
        d = os.path.join(root, rf_split)
        with open(os.path.join(d, '_annotations.coco.json')) as f:
            coco = json.load(f)
        cats = {c['id']: c['name'] for c in coco['categories']}
        if cats != MC_CATS:
            sys.exit(f'[ERROR] MCrack1300/{rf_split}: categories {cats} != expected {MC_CATS}')
        by_img = {}
        for im in coco['images']:
            name = strip_ext_suffix(im['file_name'].split('.rf.')[0])
            rid = f'mc_{name}'
            if rid in seen:
                sys.exit(f'[ERROR] MCrack1300: duplicate image name {name}')
            seen.add(rid)
            fam, grp = mc_family_group(name)
            by_img[im['id']] = dict(id=rid, dataset='MCrack1300', src=os.path.join(d, im['file_name']),
                                    rel=f'{rf_split}/{im["file_name"]}', w=im['width'], h=im['height'],
                                    rf_split={'valid': 'val'}.get(rf_split, rf_split), family=fam, name_group=grp,
                                    crack_polys=[], brick_polys=[], brick_sides=[], broken_sides=[], bad_polys=0)
        for a in coco['annotations']:
            r = by_img[a['image_id']]
            if a['category_id'] not in MC_CRACK | MC_BRICK:
                sys.exit(f'[ERROR] MCrack1300/{rf_split}: annotation {a["id"]} has category {a["category_id"]}')
            seg = a['segmentation']
            if not isinstance(seg, list) or a.get('iscrowd', 0):
                sys.exit(f'[ERROR] MCrack1300/{rf_split}: annotation {a["id"]} is not a polygon (RLE / crowd)')
            polys = [p for p in seg if len(p) >= 6 and len(p) % 2 == 0]
            r['bad_polys'] += len(seg) - len(polys)
            (r['crack_polys'] if a['category_id'] in MC_CRACK else r['brick_polys']).extend(polys)
            if a['category_id'] in (1, 2):
                r['brick_sides' if a['category_id'] == 1 else 'broken_sides'].append(min(a['bbox'][2], a['bbox'][3]))
        recs += list(by_img.values())
    return recs


def read_dais(root):
    di, dm = os.path.join(root, 'crack_detection_224_images'), os.path.join(root, 'crack_detection_224_masks')
    recs = []
    for f in sorted(os.listdir(di)):
        stem = os.path.splitext(f)[0]
        m = re.match(r'^([a-z])_(\d+)_\d+$', stem)
        if not m:
            sys.exit(f'[ERROR] Dais2021: unexpected file name {f} (expected <letter>_<photo>_<patch>.png)')
        mask = os.path.join(dm, f)
        if not os.path.isfile(mask):
            sys.exit(f'[ERROR] Dais2021: no mask for {f}')
        recs.append(dict(id=f'dais_{stem}', dataset='Dais2021', src=os.path.join(di, f), mask=mask,
                         rel=f'crack_detection_224_images/{f}', family='dais',
                         name_group=f'photo_dais_{m.group(1)}_{m.group(2)}'))
    return recs


def read_uk(root):
    di, dm = os.path.join(root, 'masonry_crack_images'), os.path.join(root, 'masonry_crack_masks')
    recs = []
    for f in sorted(os.listdir(di)):
        stem = os.path.splitext(f)[0]
        mask = os.path.join(dm, f'{stem}_mask.png')
        if not os.path.isfile(mask):
            sys.exit(f'[ERROR] UKMasonry2026: no mask for {f}')
        recs.append(dict(id=f'uk_{stem}', dataset='UKMasonry2026', src=os.path.join(di, f), mask=mask,
                         rel=f'masonry_crack_images/{f}', family='uk', name_group=f'img_uk_{stem}'))
    return recs


READERS = {'MCrack1300': read_mcrack, 'Dais2021': read_dais, 'UKMasonry2026': read_uk}


def fill_polys(polys, w, h):
    im = Image.new('L', (w, h), 0)
    dr = ImageDraw.Draw(im)
    for p in polys:
        dr.polygon([(p[i], p[i + 1]) for i in range(0, len(p), 2)], fill=255, outline=255)
    return np.asarray(im) > 0


def joint_band(B, r):
    if not B.any():
        return np.zeros_like(B)
    p = int(np.ceil(r)) + 2
    Bp = np.pad(B, p, mode='edge')
    dil = ndi.distance_transform_edt(~Bp) <= r
    clo = dil if dil.all() else ndi.distance_transform_edt(dil) > r
    return (clo & ~Bp)[p:-p, p:-p]


def near(M, d):
    return ndi.distance_transform_edt(~M) <= d if M.any() else M


def highpass(a):
    k = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    h, w = a.shape
    p = np.pad(a, 2, mode='edge')
    b = sum(k[i] * p[i:i + h, :] for i in range(5))
    b = sum(k[i] * b[:, i:i + w] for i in range(5))
    return a - b


def thumb_feature(path):
    im = Image.open(path)
    if im.format == 'JPEG':
        im.draft('L', (THUMB * 4, THUMB * 4))
    a = np.asarray(im.convert('L').resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32)
    t = highpass(a).ravel()
    sd = float(t.std())
    t = t - t.mean()
    t /= max(float(np.linalg.norm(t)), 1e-6)
    return sd, t.astype(np.float32)


def save_mask(M, path):
    Image.fromarray((M.astype(np.uint8) * 255)).save(path, optimize=True)


def process(job):
    r, out, a = job
    try:
        with open(r['src'], 'rb') as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        with Image.open(r['src']) as im:
            w, h = im.size
            mode = im.mode
        s = dict(id=r['id'], md5=md5, w=w, h=h, img_mode=mode)
        d = os.path.join(out, r['dataset'])
        if r['dataset'] == 'MCrack1300':
            if (w, h) != (r['w'], r['h']):
                return f'{r["id"]}: image {w}x{h} but COCO says {r["w"]}x{r["h"]}'
            C = fill_polys(r['crack_polys'], w, h)
            B = fill_polys(r['brick_polys'], w, h)
            out_of_bounds = sum(1 for p in r['crack_polys'] + r['brick_polys']
                                for x, y in zip(p[0::2], p[1::2]) if x < -1 or y < -1 or x > w + 1 or y > h + 1)
            sides = r['brick_sides'] or r['broken_sides']
            nc = int(C.sum())
            if sides and B.any():
                side = float(np.median(sides))
                rad = float(np.clip(a.joint_ratio * side, a.joint_rmin, a.joint_rmax))
                M = joint_band(B | C, rad) & ~C
                ro = max(1.5, a.sliver_ratio * rad)
                if M.any() and a.sliver_ratio > 0:
                    er = ndi.distance_transform_edt(M) > ro
                    M = (ndi.distance_transform_edt(~er) <= ro) & M if er.any() else np.zeros_like(M)
                tol = max(a.joint_tol, 0.5 * rad)
                CJ = C & near(M, tol) if nc else np.zeros_like(C)
                J = M | CJ
            else:
                side, rad = float('nan'), float('nan')
                J = CJ = np.zeros_like(B)
            save_mask(B, os.path.join(d, 'brick', r['id'] + '.png'))
            save_mask(J, os.path.join(d, 'joint', r['id'] + '.png'))
            cj = int(CJ.sum())
            s.update(n_crack_polys=len(r['crack_polys']), n_brick_polys=len(r['brick_polys']),
                     bad_polys=r['bad_polys'], out_of_bounds_pts=out_of_bounds, brick_side=side, joint_r=rad,
                     brick_frac=float(B.mean()), joint_frac=float(J.mean()), crack_on_brick_px=int((C & B).sum()),
                     crack_in_joint_px=cj, nonbinary_frac=0.0)
        else:
            with Image.open(r['mask']) as mk:
                if mk.size != (w, h):
                    return f'{r["id"]}: mask {mk.size} != image {(w, h)}'
                m = np.asarray(mk.convert('L'))
            C = m > 127
            s.update(nonbinary_frac=float(((m > 0) & (m < 255)).mean()))
            nc = int(C.sum())
        save_mask(C, os.path.join(d, 'crack', r['id'] + '.png'))
        ext = os.path.splitext(r['src'])[1].lower()
        shutil.copyfile(r['src'], os.path.join(d, 'images', r['id'] + ext))
        if nc:
            lab, ncomp = ndi.label(C, structure=np.ones((3, 3)))
        else:
            ncomp = 0
        s.update(crack_px=nc, crack_frac=nc / (w * h), crack_components=int(ncomp), file=r['id'] + ext)
        s['feat_sd'], feat = thumb_feature(r['src'])
        return s, feat
    except Exception as e:
        return f'{r["id"]}: {type(e).__name__}: {e}'


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def assign_splits(comps, ratios, seed):
    rng = random.Random(seed)
    out, by = {}, defaultdict(list)
    for c in comps:
        if c['forced']:
            out[c['key']] = c['forced']
        else:
            by[c['stratum']].append(c)
    for st in sorted(by):
        cs = sorted(by[st], key=lambda c: c['key'])
        rng.shuffle(cs)
        cs.sort(key=lambda c: -c['n'])
        total = sum(c['n'] for c in cs)
        cur = dict.fromkeys(SPLITS, 0)
        for c in cs:
            s = max(SPLITS, key=lambda k: (ratios[k] * total - cur[k]) / (ratios[k] * total))
            out[c['key']] = s
            cur[s] += c['n']
    return out


def to_rgb_small(path, size):
    im = Image.open(path)
    if im.format == 'JPEG':
        im.draft('RGB', (size * 2, size * 2))
    im = im.convert('RGB')
    sc = size / max(im.size)
    return im.resize((max(1, round(im.width * sc)), max(1, round(im.height * sc))), Image.BILINEAR)


def mask_small(path, size_wh):
    return np.asarray(Image.open(path).convert('L').resize(size_wh, Image.BOX)) > 0


def overlay(base, masks_colors, alpha=0.55):
    a = np.asarray(base, dtype=np.float32).copy()
    for M, col in masks_colors:
        a[M] = (1 - alpha) * a[M] + alpha * np.array(col, dtype=np.float32)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def sheet(rows, path, cell=200, gap=4):
    ncol = max(len(r[1]) for r in rows)
    th = 14
    W = ncol * (cell + gap) + gap
    H = len(rows) * (cell + th + gap) + gap
    S = Image.new('RGB', (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(S)
    y = gap
    for title, ims in rows:
        dr.text((gap, y), title[:160], fill=(0, 0, 0))
        x = gap
        for im in ims:
            im = im.copy()
            im.thumbnail((cell, cell))
            S.paste(im, (x, y + th))
            x += cell + gap
        y += cell + th + gap
    S.save(path)


def layout_row(out, r, cell):
    d = os.path.join(out, r['dataset'])
    base = to_rgb_small(os.path.join(d, 'images', r['file']), cell)
    C = mask_small(os.path.join(d, 'crack', r['id'] + '.png'), base.size)
    ims = [base, overlay(base, [(C, (255, 0, 0))], 0.8)]
    if r['dataset'] == 'MCrack1300':
        B = mask_small(os.path.join(d, 'brick', r['id'] + '.png'), base.size)
        J = mask_small(os.path.join(d, 'joint', r['id'] + '.png'), base.size)
        ims.append(overlay(base, [(B, (40, 90, 255)), (J, (255, 220, 0)), (C, (255, 0, 0))], 0.5))
    t = f'{r["id"]} [{r["split"]}] crack {100 * r["crack_frac"]:.2f}%'
    if r['dataset'] == 'MCrack1300':
        t += f' | in joint {r["crack_in_joint_share"]:.2f} | brick side {r["brick_side"]:.0f} r {r["joint_r"]:.1f}'
    return t, ims


def fmt_pct(x):
    return f'{100 * x:.2f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default='datasets_raw')
    p.add_argument('--out', default='datasets_prepared')
    p.add_argument('--splits_dir', default='splits')
    p.add_argument('--datasets', nargs='+', default=list(READERS))
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ratios', type=float, nargs=3, default=(0.70, 0.15, 0.15))
    p.add_argument('--joint_ratio', type=float, default=0.15,
                   help='closing radius = this x median short side of whole bricks (joint ~10 mm vs brick ~65 mm)')
    p.add_argument('--joint_rmin', type=float, default=3.0)
    p.add_argument('--joint_rmax', type=float, default=40.0)
    p.add_argument('--sliver_ratio', type=float, default=0.0,
                   help='0 = off (default). >0: mortar thinner than ~2 x this x r is removed; 0.25 erased real joints (job 7091769)')
    p.add_argument('--joint_tol', type=float, default=2.0, help='min distance (px) to uncracked mortar for a crack pixel to count as in a joint (actual: max(this, r/2))')
    p.add_argument('--group_thr', type=float, default=0.60, help='NCC >= this: same group (one split). 0.60: consecutive UK photos of one wall scored 0.63-0.80 (checked by eye), no other pairs in 0.6-0.8')
    p.add_argument('--dup_thr', type=float, default=0.90, help='NCC >= this: reported as duplicate copy')
    p.add_argument('--flat_sd', type=float, default=1.0, help='high-pass SD below this: flat image, left out of NCC')
    p.add_argument('--n_check', type=int, default=30)
    a = p.parse_args()
    ratios = dict(zip(SPLITS, a.ratios))
    if abs(sum(a.ratios) - 1) > 1e-6:
        sys.exit('[ERROR] --ratios must sum to 1')
    t0 = datetime.now()

    recs = []
    for ds in a.datasets:
        root = os.path.join(a.src, ds)
        if not os.path.isdir(root) or not os.listdir(root):
            sys.exit(f'[ERROR] {root} missing or empty')
        rr = READERS[ds](root)
        print(f'[read] {ds}: {len(rr)} images')
        recs += rr
    ids = [r['id'] for r in recs]
    if len(set(ids)) != len(ids):
        sys.exit('[ERROR] duplicate ids across datasets')
    for ds in a.datasets:
        for sub in ('images', 'crack') + (('brick', 'joint') if ds == 'MCrack1300' else ()):
            os.makedirs(os.path.join(a.out, ds, sub), exist_ok=True)
    ck = os.path.join(a.out, '_checks')
    os.makedirs(ck, exist_ok=True)
    os.makedirs(a.splits_dir, exist_ok=True)

    with Pool(a.workers) as pool:
        res = pool.map(process, [(r, a.out, a) for r in recs], chunksize=4)
    errs = [x for x in res if isinstance(x, str)]
    if errs:
        print('\n'.join(f'[ERROR] {e}' for e in errs[:50]))
        sys.exit(f'[ERROR] {len(errs)} images failed')
    T = np.stack([x[1] for x in res])
    for r, (s, _) in zip(recs, res):
        r.update(s)
        r.pop('crack_polys', None), r.pop('brick_polys', None), r.pop('brick_sides', None), r.pop('broken_sides', None)
        if r['dataset'] == 'MCrack1300':
            r['crack_in_joint_share'] = r['crack_in_joint_px'] / r['crack_px'] if r['crack_px'] else float('nan')
    print(f'[masks] done in {(datetime.now() - t0).seconds} s')

    n = len(recs)
    uf = UnionFind(n)
    first = {}
    for i, r in enumerate(recs):
        k = r['name_group']
        if k in first:
            uf.union(first[k], i)
        else:
            first[k] = i
    md5_first, n_exact = {}, 0
    for i, r in enumerate(recs):
        if r['md5'] in md5_first:
            uf.union(md5_first[r['md5']], i)
            n_exact += 1
        else:
            md5_first[r['md5']] = i
    flat = np.array([r['feat_sd'] < a.flat_sd for r in recs])
    S = T @ T.T
    S[flat, :] = -2
    S[:, flat] = -2
    np.fill_diagonal(S, -2)
    best = S.max(1)
    ii, jj = np.nonzero(np.triu(S >= BANDS[-1], 1))
    ss = S[ii, jj]
    order = np.argsort(-ss, kind='stable')
    ii, jj, ss = ii[order], jj[order], ss[order]
    for i, j, s in zip(ii, jj, ss):
        if s >= a.group_thr:
            uf.union(int(i), int(j))
    ds_of = [r['dataset'] for r in recs]

    comp = defaultdict(list)
    for i in range(n):
        comp[uf.find(i)].append(i)
    comps = []
    for root_i, mem in comp.items():
        mem_sorted = sorted(mem, key=lambda k: recs[k]['id'])
        lead = recs[mem_sorted[0]]
        forced = 'test' if any(ds_of[k] == 'UKMasonry2026' for k in mem) else None
        comps.append(dict(key=lead['id'], stratum=lead['family'], n=len(mem), forced=forced, members=mem))
    assign = assign_splits(comps, ratios, a.seed)
    for c in comps:
        for k in c['members']:
            recs[k]['group'] = c['key']
            recs[k]['group_size'] = c['n']
            recs[k]['split'] = assign[c['key']]
    by_name = defaultdict(set)
    for r in recs:
        by_name[r['name_group']].add(r['split'])
    bad = [k for k, v in by_name.items() if len(v) > 1]
    bad_pairs = sum(1 for i, j, s in zip(ii, jj, ss) if s >= a.group_thr and recs[i]['split'] != recs[j]['split'])
    if bad or bad_pairs:
        sys.exit(f'[ERROR] leakage after split: {len(bad)} name groups, {bad_pairs} NCC pairs cross splits')
    uk_not_test = [r['id'] for r in recs if r['dataset'] == 'UKMasonry2026' and r['split'] != 'test']
    if uk_not_test:
        sys.exit(f'[ERROR] UK images outside test: {uk_not_test[:5]}')
    pulled = Counter(r['dataset'] for r in recs if r['dataset'] != 'UKMasonry2026' and r['split'] == 'test'
                     and any(ds_of[k] == 'UKMasonry2026' for k in next(c['members'] for c in comps
                                                                       if c['key'] == r['group'])))

    mc = [r for r in recs if r['dataset'] == 'MCrack1300']
    rf_name = defaultdict(set)
    for r in mc:
        rf_name[r['name_group']].add(r['rf_split'])
    rf_cross_groups = Counter('/'.join(sorted(v)) for v in rf_name.values() if len(v) > 1)
    rf_cross_pairs = Counter()
    for i, j, s in zip(ii, jj, ss):
        if s >= a.group_thr and ds_of[i] == ds_of[j] == 'MCrack1300' and recs[i]['rf_split'] != recs[j]['rf_split']:
            rf_cross_pairs['/'.join(sorted((recs[i]['rf_split'], recs[j]['rf_split'])))] += 1
    rf_leak_imgs = {s: sum(1 for r in mc if r['rf_split'] == s and len(rf_name[r['name_group']]) > 1)
                    for s in SPLITS}

    cols = ['id', 'dataset', 'split', 'group', 'group_size', 'family', 'name_group', 'file', 'rel', 'md5', 'w', 'h',
            'img_mode', 'crack_px', 'crack_frac', 'crack_components', 'nonbinary_frac', 'rf_split', 'n_crack_polys',
            'n_brick_polys', 'bad_polys', 'out_of_bounds_pts', 'brick_side', 'joint_r', 'brick_frac', 'joint_frac',
            'crack_on_brick_px', 'crack_in_joint_px', 'crack_in_joint_share', 'feat_sd', 'best_ncc']
    for k, r in enumerate(recs):
        r['best_ncc'] = float(best[k])
    for ds in a.datasets:
        with open(os.path.join(a.out, ds, 'manifest.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            wr.writeheader()
            for r in sorted((r for r in recs if r['dataset'] == ds), key=lambda r: r['id']):
                wr.writerow({c: (f'{r[c]:.6g}' if isinstance(r.get(c), float) else r.get(c, '')) for c in cols})
    split_doc = dict(version=1, created=t0.strftime('%Y-%m-%d %H:%M'), seed=a.seed, ratios=ratios,
                     group_thr=a.group_thr, note='groups = source photo (file name) + exact copies + NCC near '
                     'duplicates across datasets; a group never crosses splits; UKMasonry2026 = test only',
                     datasets={ds: {s: sorted(r['id'] for r in recs if r['dataset'] == ds and r['split'] == s)
                                    for s in SPLITS} for ds in a.datasets},
                     group={r['id']: r['group'] for r in recs})
    with open(os.path.join(a.splits_dir, 'masonry_grouped_v1.json'), 'w') as f:
        json.dump(split_doc, f, indent=1)
    if mc:
        with open(os.path.join(a.splits_dir, 'mcrack1300_roboflow_official.json'), 'w') as f:
            json.dump(dict(note='official Roboflow v11 split; LEAKY (crops of one photo in several splits); '
                           'supplement only', datasets={'MCrack1300': {s: sorted(r['id'] for r in mc
                                                                              if r['rf_split'] == s)
                                                                       for s in SPLITS}},
                           group={r['id']: r['group'] for r in mc}), f, indent=1)

    rng = random.Random(a.seed)
    cell = 200
    if mc:
        pos = [r for r in mc if r['crack_px']]
        pick = rng.sample(mc, min(a.n_check, len(mc)))
        for p0 in range(0, len(pick), 10):
            sheet([layout_row(a.out, r, cell) for r in pick[p0:p0 + 10]],
                  os.path.join(ck, f'MCrack1300_layout_random_{p0 // 10 + 1}.png'), cell)
        thin = sorted(pos, key=lambda r: r['crack_frac'])[:10]
        sheet([layout_row(a.out, r, cell) for r in thin], os.path.join(ck, 'MCrack1300_layout_smallest_cracks.png'))
        jf = sorted((r for r in pos if r['crack_in_joint_share'] == r['crack_in_joint_share']),
                    key=lambda r: -r['crack_in_joint_share'])[:10]
        sheet([layout_row(a.out, r, cell) for r in jf], os.path.join(ck, 'MCrack1300_layout_most_in_joint.png'))
        lowb = sorted(mc, key=lambda r: r['brick_frac'])[:10]
        sheet([layout_row(a.out, r, cell) for r in lowb], os.path.join(ck, 'MCrack1300_layout_least_brick.png'))
        empty = [r for r in mc if not r['crack_px']]
        for p0 in range(0, len(empty), 10):
            sheet([layout_row(a.out, r, cell) for r in empty[p0:p0 + 10]],
                  os.path.join(ck, f'MCrack1300_crack_free_{p0 // 10 + 1}.png'))
    for ds, k in (('Dais2021', 20), ('UKMasonry2026', 20)):
        rr = [r for r in recs if r['dataset'] == ds]
        if rr:
            pick = rng.sample(rr, min(k, len(rr)))
            for p0 in range(0, len(pick), 10):
                sheet([layout_row(a.out, r, cell) for r in pick[p0:p0 + 10]],
                      os.path.join(ck, f'{ds}_masks_random_{p0 // 10 + 1}.png'))

    def pair_img(i):
        r = recs[i]
        return to_rgb_small(os.path.join(a.out, r['dataset'], 'images', r['file']), 160)

    band_rows = []
    for b in range(len(BANDS) - 1):
        hi, lo = BANDS[b], BANDS[b + 1]
        m = [(float(s), int(i), int(j)) for i, j, s in zip(ii, jj, ss) if lo <= s < hi]
        cross = [x for x in m if ds_of[x[1]] != ds_of[x[2]]]
        same_grp = sum(1 for _, i, j in m if recs[i]['name_group'] == recs[j]['name_group'])
        band_rows.append((lo, min(hi, 1.0), len(m), len(cross), same_grp,
                          Counter('/'.join(sorted((ds_of[i], ds_of[j]))) for _, i, j in m)))
        show = cross[:12] + [x for x in m if x not in cross][:max(0, 24 - min(len(cross), 12))]
        if show:
            rows = []
            for q in range(0, len(show), 3):
                ims, t = [], []
                for s, i, j in show[q:q + 3]:
                    ims += [pair_img(i), pair_img(j)]
                    t.append(f'{s:.3f} {recs[i]["id"]}|{recs[j]["id"]}')
                rows.append(('   '.join(t), ims))
            sheet(rows, os.path.join(ck, f'ncc_{lo:.2f}-{min(hi, 1):.2f}.png'), cell=160)
    with open(os.path.join(ck, 'ncc_pairs.tsv'), 'w') as f:
        f.write('ncc\tid_a\tsplit_a\tid_b\tsplit_b\tsame_name_group\n')
        for i, j, s in zip(ii, jj, ss):
            f.write(f'{s:.4f}\t{recs[i]["id"]}\t{recs[i]["split"]}\t{recs[j]["id"]}\t{recs[j]["split"]}\t'
                    f'{int(recs[i]["name_group"] == recs[j]["name_group"])}\n')

    L = [f'# prepare_data report ({t0:%Y-%m-%d %H:%M})', '',
         f'Command: `{" ".join(sys.argv)}`', '',
         '## Images per split (grouped split, seed %d)' % a.seed, '',
         '| Dataset | split | images | groups | crack-free | crack px % | brick % | joint % | crack px in joint % (approx.) '
         '| imgs >50 % crack in joint (approx.) |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    summ = dict(splits={}, duplicates={}, roboflow_leak={})
    for ds in a.datasets:
        for s in SPLITS:
            rr = [r for r in recs if r['dataset'] == ds and r['split'] == s]
            if not rr:
                continue
            cpx = sum(r['crack_px'] for r in rr)
            tot = sum(r['w'] * r['h'] for r in rr)
            row = dict(images=len(rr), groups=len({r['group'] for r in rr}),
                       crack_free=sum(1 for r in rr if not r['crack_px']), crack_pct=100 * cpx / tot)
            if ds == 'MCrack1300':
                row.update(brick_pct=100 * np.mean([r['brick_frac'] for r in rr]),
                           joint_pct=100 * np.mean([r['joint_frac'] for r in rr]),
                           crack_in_joint_pct=100 * sum(r['crack_in_joint_px'] for r in rr) / max(cpx, 1),
                           joint_following_imgs=sum(1 for r in rr if r['crack_px']
                                                    and r['crack_in_joint_share'] > 0.5))
            summ['splits'][f'{ds}/{s}'] = row
            g = lambda k, f='{:.2f}': f.format(row[k]) if k in row else '-'
            L.append(f'| {ds} | {s} | {row["images"]} | {row["groups"]} | {row["crack_free"]} | {g("crack_pct", "{:.3f}")} '
                     f'| {g("brick_pct", "{:.1f}")} | {g("joint_pct", "{:.1f}")} | {g("crack_in_joint_pct", "{:.1f}")} '
                     f'| {g("joint_following_imgs", "{}")} |')
    L += ['', 'Families per split (stratification unit):', '', '| family | train | val | test |', '|---|---:|---:|---:|']
    fam = defaultdict(Counter)
    for r in recs:
        fam[r['family']][r['split']] += 1
    L += [f'| {k} | {v["train"]} | {v["val"]} | {v["test"]} |' for k, v in sorted(fam.items())]
    if mc:
        L += ['', '## MCrack1300 labels', '',
              f'- crack polygons {sum(r["n_crack_polys"] for r in mc)}, brick polygons '
              f'{sum(r["n_brick_polys"] for r in mc)}, dropped (< 3 points) {sum(r["bad_polys"] for r in mc)}, '
              f'points out of the image {sum(r["out_of_bounds_pts"] for r in mc)}',
              f'- images without brick labels (no joint band; broken-brick size used when no whole bricks): '
              f'{sum(1 for r in mc if r["joint_r"] != r["joint_r"])}',
              f'- joint closing radius r (px): median {np.nanmedian([r["joint_r"] for r in mc]):.1f}, '
              f'5-95 % {np.nanpercentile([r["joint_r"] for r in mc], 5):.1f}-'
              f'{np.nanpercentile([r["joint_r"] for r in mc], 95):.1f}',
              f'- crack pixels on brick labels: '
              f'{100 * sum(r["crack_on_brick_px"] for r in mc) / max(1, sum(r["crack_px"] for r in mc)):.1f} % '
              f'(cracks through bricks, or brick polygons drawn over cracks)',
              '', '### Official Roboflow split leaks (supplement)', '',
              f'- photo name groups in several Roboflow splits: {dict(rf_cross_groups)}',
              f'- images whose photo group is in another split too: {rf_leak_imgs}',
              f'- NCC >= {a.group_thr} pairs across Roboflow splits: {dict(rf_cross_pairs)}']
        summ['roboflow_leak'] = dict(groups=dict(rf_cross_groups), images=rf_leak_imgs, ncc_pairs=dict(rf_cross_pairs))
    nb = {ds: fmt_pct(np.mean([r['nonbinary_frac'] for r in recs if r['dataset'] == ds]))
          for ds in a.datasets if ds != 'MCrack1300'}
    L += ['', '## Mask binarity (Dais, UK)', '', f'- mean share of pixels not 0 / 255 (%): {nb}; thresholded at > 127']
    L += ['', '## Duplicates', '',
          f'- exact copies (md5): {n_exact}',
          f'- flat images (high-pass SD < {a.flat_sd}, left out of NCC): {int(flat.sum())}',
          f'- grouping threshold NCC >= {a.group_thr}; duplicate band >= {a.dup_thr}',
          f'- non-UK images pulled into test because they match a UK photo: {dict(pulled)}', '',
          '| NCC band | pairs | cross-dataset | same name group | by dataset pair |', '|---|---:|---:|---:|---|']
    for lo, hi, k, kc, ksg, by in band_rows:
        L.append(f'| {lo:.2f}-{hi:.2f} | {k} | {kc} | {ksg} | {dict(by)} |')
    hist = np.histogram(best[~flat], bins=[-1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01])[0]
    L += ['', f'Highest NCC of each image to any other: {dict(zip(["<0.3", "0.3-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", ">=0.95"], hist.tolist()))}',
          '', '## Groups', '',
          f'- components: {len(comps)}; largest: '
          + ', '.join(f'{c["key"]} ({c["n"]})' for c in sorted(comps, key=lambda c: -c['n'])[:8]),
          f'- leakage check after split: 0 name groups and 0 NCC >= {a.group_thr} pairs cross splits (asserted)',
          '', 'Check BY EYE: _checks/MCrack1300_layout_*.png (red crack, blue brick, yellow joint band), '
          '_checks/*_masks_random_*.png, _checks/ncc_*.png (are pairs above group_thr the same wall? are pairs '
          'below it different walls?).', '', f'Done in {(datetime.now() - t0).seconds} s.']
    summ['duplicates'] = dict(exact=n_exact, flat=int(flat.sum()),
                              bands=[dict(lo=lo, hi=hi, pairs=k, cross=kc, same_name=ksg) for lo, hi, k, kc, ksg, _ in
                                     band_rows])
    with open(os.path.join(a.out, 'prepare_report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    with open(os.path.join(a.out, 'prepare_summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    print('\n'.join(L))
    print(f'[done] split file: {os.path.join(a.splits_dir, "masonry_grouped_v1.json")}')


if __name__ == '__main__':
    main()
