import csv
import json
import os
import random

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from .wild_aug import P_DISTRACTOR, add_distractors, wild_sample
from .wall_aug import P_PASTE, ADESource, paste_nonwall

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DATASETS = ('MCrack1300', 'Dais2021', 'UKMasonry2026')
_ALB_MAJOR = int(A.__version__.split('.')[0])


def _gauss_noise(p):
    if _ALB_MAJOR >= 2:
        return A.GaussNoise(std_range=(0.02, 0.06), p=p)
    return A.GaussNoise(var_limit=(10.0, 30.0), p=p)


def build_train_transform(size, crop=True):
    first = [A.RandomResizedCrop(size=(size, size), scale=(0.5, 1.0), ratio=(0.75, 1.333))] if crop else []
    return A.Compose(first + [
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
        A.Affine(rotate=(-15, 15), p=0.3),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 5))], p=0.15),
        _gauss_noise(0.2),
        A.Normalize(mean=MEAN, std=STD), ToTensorV2(),
    ])


def build_eval_transform():
    return A.Compose([A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


def _read_mask(path):
    return (np.asarray(Image.open(path).convert('L')) > 127).astype(np.float32)


class MasonryDataset(Dataset):
    def __init__(self, root, items, transform, wild=None):
        self.wild = wild
        self.root, self.transform = root, transform
        self.items, self.files = list(items), {}
        for ds in {d for d, _ in self.items}:
            with open(os.path.join(root, ds, 'manifest.csv')) as f:
                for r in csv.DictReader(f):
                    self.files[(ds, r['id'])] = r['file']
        missing = [i for i in self.items if i not in self.files]
        if missing:
            raise FileNotFoundError(f'{len(missing)} split ids not in the manifests, e.g. {missing[:3]}')
        self.img_list = [self.files[i] for i in self.items]

    def __len__(self):
        return len(self.items)

    def _load(self, idx):
        ds, rid = self.items[idx]
        d = os.path.join(self.root, ds)
        img = np.asarray(Image.open(os.path.join(d, 'images', self.files[(ds, rid)])).convert('RGB'))
        crack = _read_mask(os.path.join(d, 'crack', rid + '.png'))
        bp, jp = os.path.join(d, 'brick', rid + '.png'), os.path.join(d, 'joint', rid + '.png')
        if os.path.isfile(bp) and os.path.isfile(jp):
            brick, joint = _read_mask(bp), _read_mask(jp)
            valid = np.full_like(crack, 1.0 if brick.any() else 0.0)
        else:
            brick = joint = valid = np.zeros_like(crack)
        return img, [crack, brick, joint, valid]

    def __getitem__(self, idx):
        if self.wild:
            img, masks = self._wild(idx)
        else:
            img, masks = self._load(idx)
        out = self.transform(image=img, masks=masks)
        tgt = torch.stack([torch.as_tensor(m, dtype=torch.float32) for m in out['masks']])
        return out['image'], tgt

    def _wild(self, idx):
        w = self.wild

        def load(i):
            img, masks = self._load(i)
            return img, np.stack(masks, -1)
        if w['scale_aug']:
            img, msk = wild_sample(load, len(self), idx, w['size'], w['distractors'])
        else:
            img, masks = self._load(idx)
            out = w['base_crop'](image=img, masks=masks)
            img, msk = out['image'], np.stack(out['masks'], -1)
            if w['distractors'] and np.random.rand() < P_DISTRACTOR:
                img, msk = add_distractors(img, msk)
        if w.get('ade') is not None:
            msk = np.concatenate([msk, np.ones_like(msk[..., :1])], -1)
            if np.random.rand() < P_PASTE:
                img, msk = paste_nonwall(img, msk, w['ade'])
        return img, [np.ascontiguousarray(msk[..., k]) for k in range(msk.shape[-1])]


def is_leaky(sp):
    return "LEAKY" in sp.get("note", "")


def load_split(split_file):
    if not split_file or not os.path.isfile(split_file):
        raise FileNotFoundError(f'split file not found: {split_file!r} (run tools/prepare_data.py)')
    with open(split_file) as f:
        sp = json.load(f)
    for ds, parts in sp['datasets'].items():
        seen = {}
        for s, ids in parts.items():
            for i in ids:
                if i in seen:
                    raise ValueError(f'{ds}: id {i} in both {seen[i]} and {s} (split file corrupt)')
                seen[i] = s
    return sp


def build_datasets(train_sets, test_set, data_root, split_file, img_size=512, scale_aug=False, distractors=False,
                   ade_zip=None):
    for ds in list(train_sets) + [test_set]:
        if ds not in DATASETS:
            raise ValueError(f'unknown dataset {ds}; options: {DATASETS}')
    sp = load_split(split_file)

    def ids(ds, s):
        return [(ds, i) for i in sp['datasets'][ds][s]]

    tr = [x for ds in train_sets for x in ids(ds, 'train')]
    va = [x for ds in train_sets for x in ids(ds, 'val')]
    te = ids(test_set, 'test')
    if not tr or not va or not te:
        raise ValueError(f'empty split: train {len(tr)} val {len(va)} test {len(te)}')
    g = sp['group']
    g_te = {g[i] for _, i in te}
    leak = [i for _, i in tr + va if g[i] in g_te]
    if leak and is_leaky(sp):
        print(f"[DATA] WARNING: published (LEAKY) protocol: {len(leak)} train/val images share a source photo with "
              f"test images. Use only for comparison with published numbers.")
    elif leak:
        raise ValueError(f'{len(leak)} train/val images share a group with test images, e.g. {leak[:3]}')
    wild = None
    if ade_zip and (scale_aug or distractors):
        raise ValueError('non-wall pasting (ade_zip) is not combined with --scale_aug / --distractors (plan: separate tests)')
    if scale_aug or distractors or ade_zip:
        wild = dict(size=img_size, scale_aug=scale_aug, distractors=distractors, base_crop=A.Compose(
            [A.RandomResizedCrop(size=(img_size, img_size), scale=(0.5, 1.0), ratio=(0.75, 1.333))]),
            ade=ADESource(ade_zip) if ade_zip else None)
    train_ds = MasonryDataset(data_root, tr, build_train_transform(img_size, crop=wild is None), wild)
    val_ds = MasonryDataset(data_root, va, build_eval_transform())
    test_ds = MasonryDataset(data_root, te, build_eval_transform())
    info = dict(root=data_root, split_file=split_file, split_version=sp.get('version'), train_sets=list(train_sets),
                test_set=test_set, n_train=len(tr), n_val=len(va), n_test=len(te),
                test_groups={i: g[i] for _, i in te})
    print(f'[DATA] split {split_file} (v{sp.get("version")}): train {len(tr)} val {len(va)} '
          f'({"+".join(train_sets)}) | test {len(te)} ({test_set}, {len(g_te)} groups)')
    return train_ds, val_ds, test_ds, info


def build_test_dataset(test_set, train_sets, data_root, split_file, part='test'):
    sp = load_split(split_file)
    te = [(test_set, i) for i in sp['datasets'][test_set][part]]
    if not te:
        raise ValueError(f'{test_set}/{part} is empty in {split_file}')
    g = sp['group']
    g_trv = {g[i] for ds in train_sets for s in ('train', 'val') for i in sp['datasets'][ds][s]}
    leak = [i for _, i in te if g[i] in g_trv]
    if leak:
        raise ValueError(f'{len(leak)} {test_set} test images share a group with training data, e.g. {leak[:3]}')
    print(f'[DATA] extra test {test_set}/{part}: {len(te)} images')
    return MasonryDataset(data_root, te, build_eval_transform())


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)
