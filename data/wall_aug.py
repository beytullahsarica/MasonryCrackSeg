import io
import os
import zipfile

import cv2
import numpy as np
from PIL import Image

from .wild_aug import _bar, _noise

P_PASTE = 0.5
P_BAR = 0.35
MIN_SHARE, MAX_SHARE = 0.05, 0.6

ADE_NONWALL = {3: 'sky', 5: 'tree', 7: 'road', 9: 'window', 10: 'grass', 12: 'sidewalk', 14: 'earth', 15: 'door',
               18: 'plant', 21: 'car', 30: 'field', 33: 'fence', 35: 'rock', 39: 'railing', 44: 'signboard', 53: 'path',
               54: 'stairs', 67: 'flower', 87: 'awning', 88: 'streetlight', 92: 'dirt track', 94: 'pole', 95: 'land',
               122: 'step'}
ADE_MAYBE_MASONRY = {1: 'wall', 2: 'building', 26: 'house', 49: 'skyscraper', 43: 'column', 50: 'fireplace'}
assert not set(ADE_NONWALL) & set(ADE_MAYBE_MASONRY)
_LUT = np.zeros(256, bool)
_LUT[list(ADE_NONWALL)] = True


class ADESource:
    def __init__(self, zip_path):
        if not os.path.isfile(zip_path):
            raise FileNotFoundError(f'ADE20K zip not found: {zip_path} (see datasets_raw/SOURCES.md)')
        self.path, self._zip, self._pid = zip_path, None, None
        with zipfile.ZipFile(zip_path) as z:
            names = set(z.namelist())
        self.images = sorted(n for n in names if '/images/training/' in n and n.endswith('.jpg'))
        self.annos = {n: n.replace('/images/', '/annotations/').replace('.jpg', '.png') for n in self.images}
        missing = [n for n in self.images if self.annos[n] not in names]
        if not self.images or missing:
            raise ValueError(f'ADE20K zip: {len(self.images)} training images, {len(missing)} without annotation')
        print(f'[ADE] {len(self.images)} training scenes from {os.path.basename(zip_path)}; '
              f'{len(ADE_NONWALL)} non-wall classes')

    def _z(self):
        if self._zip is None or self._pid != os.getpid():
            self._zip, self._pid = zipfile.ZipFile(self.path), os.getpid()
        return self._zip

    def _read(self, name, mode):
        return np.asarray(Image.open(io.BytesIO(self._z().read(name))).convert(mode))

    def sample(self, size, tries=12):
        for _ in range(tries):
            n = self.images[np.random.randint(len(self.images))]
            lab = self._read(self.annos[n], 'L')
            if _LUT[lab].mean() < MIN_SHARE:
                continue
            img = self._read(n, 'RGB')
            s = size * np.random.uniform(1.0, 1.6) / min(img.shape[:2])
            h, w = max(size, int(round(img.shape[0] * s))), max(size, int(round(img.shape[1] * s)))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
            for _ in range(4):
                y, x = np.random.randint(0, h - size + 1), np.random.randint(0, w - size + 1)
                m = _LUT[lab[y:y + size, x:x + size]]
                if m.mean() >= MIN_SHARE:
                    return img[y:y + size, x:x + size], m
        return None


def _border_shape(size):
    depth = np.random.uniform(0.15, 0.55) * size
    edge = depth + np.random.uniform(-0.3, 0.3) * np.linspace(-0.5, 0.5, size) * size
    edge = edge + np.random.uniform(0, 10) * _noise(size, (8, 32))[0]
    m = np.arange(size)[:, None] < edge[None]
    return np.rot90(m, np.random.randint(4)).copy()


def paste_nonwall(img, msk, ade):
    size = img.shape[0]
    out, msk = img.astype(np.float32), msk.copy()
    if np.random.rand() < P_BAR or ade is None:
        m, tex = _bar(size)
    else:
        got = ade.sample(size)
        if got is None:
            return img, msk
        tex, m = got
        tex = tex.astype(np.float32)
        if m.mean() > MAX_SHARE or np.random.rand() < 0.5:
            m = m & _border_shape(size)
        if m.mean() < 0.01:
            return img, msk
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), np.random.uniform(0.6, 1.5))[..., None]
    out = out * (1 - soft) + tex * soft
    msk[m, :3] = 0
    msk[m, 4] = 0
    return np.clip(out, 0, 255).astype(np.uint8), msk
