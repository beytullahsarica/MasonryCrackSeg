import cv2
import numpy as np

ZOOM = (0.4, 3.3)
P_DISTRACTOR = 0.5


def _crop(load, n, idx, size):
    zoom = float(np.exp(np.random.uniform(np.log(ZOOM[0]), np.log(ZOOM[1]))))
    ar = float(np.exp(np.random.uniform(np.log(0.8), np.log(1.25))))
    ch, cw = size / zoom * np.sqrt(ar), size / zoom / np.sqrt(ar)
    img, msk = load(idx)
    if max(ch, cw) > min(img.shape[:2]):
        H, W = img.shape[:2]
        tiles = [(img, msk)] + [load(int(i)) for i in np.random.randint(0, n, 3)]
        tiles = [tiles[k] if tiles[k][0].shape[:2] == (H, W) else
                 (cv2.resize(tiles[k][0], (W, H)), cv2.resize(tiles[k][1], (W, H), interpolation=cv2.INTER_NEAREST))
                 for k in np.random.permutation(4)]
        img, msk = (np.concatenate([np.concatenate([tiles[0][q], tiles[1][q]], 1),
                                    np.concatenate([tiles[2][q], tiles[3][q]], 1)], 0) for q in (0, 1))
    H, W = img.shape[:2]
    ch, cw = min(int(round(ch)), H), min(int(round(cw)), W)
    y, x = np.random.randint(0, H - ch + 1), np.random.randint(0, W - cw + 1)
    if zoom > 1 and np.random.rand() < 0.5:
        ys, xs = np.nonzero(msk[..., 0] > 0.5)
        if len(ys):
            k = np.random.randint(len(ys))
            y = int(np.clip(ys[k] - np.random.uniform(0.2, 0.8) * ch, 0, H - ch))
            x = int(np.clip(xs[k] - np.random.uniform(0.2, 0.8) * cw, 0, W - cw))
    img, msk = img[y:y + ch, x:x + cw], msk[y:y + ch, x:x + cw]
    shrink = ch * cw > size * size
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    msk = cv2.resize(np.ascontiguousarray(msk), (size, size),
                     interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    thr = np.array([0.3 if shrink else 0.5, 0.5, 0.5, 0.5], np.float32)
    return img, (msk > thr).astype(np.float32)


def _noise(size, cells):
    out = np.zeros((size, size), np.float32)
    for c in cells:
        g = np.random.uniform(-1, 1, (c, c)).astype(np.float32)
        out += cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC) / len(cells)
    return out


def _colour(kind):
    if kind == 'dark':
        return np.random.uniform(5, 60) + np.random.uniform(-8, 8, 3)
    if kind == 'grey':
        return np.random.uniform(70, 235) + np.random.uniform(-8, 8, 3)
    if kind == 'ground':
        return np.array([np.random.uniform(60, 150), np.random.uniform(70, 150), np.random.uniform(30, 90)])
    return np.random.uniform(20, 235, 3)


def _bar(size):
    w = np.random.uniform(14, 100)
    base = np.random.choice([0.0, 90.0], p=[0.75, 0.25])
    a = np.deg2rad(base + np.random.normal(0, 12))
    cy, cx = np.random.uniform(0.05, 0.95, 2) * size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
    u = d / (w / 2)
    shade = 1 + np.random.uniform(0, 0.6) * (np.sqrt(np.clip(1 - (u - np.random.uniform(-0.5, 0.5)) ** 2, 0, 1)) - 0.5)
    tex = _colour(np.random.choice(['dark', 'grey', 'any'], p=[0.6, 0.25, 0.15]))[None, None] * shade[..., None]
    return np.abs(u) < 1, tex + 4 * _noise(size, (64, 256))[..., None]


def _region(size):
    depth = np.random.uniform(0.08, 0.4) * size
    edge = depth + np.random.uniform(-0.25, 0.25) * np.linspace(-0.5, 0.5, size) * size
    edge = edge + np.random.uniform(0, 8) * _noise(size, (8, 32))[0]
    m = np.arange(size)[:, None] < edge[None]
    m = np.rot90(m, np.random.randint(4)).copy()
    kind = np.random.choice(['dark', 'ground', 'grey'], p=[0.4, 0.4, 0.2])
    amp = np.random.uniform(20, 60) if kind == 'ground' else np.random.uniform(2, 12)
    return m, _colour(kind)[None, None] + amp * _noise(size, (16, 64, 128, 256))[..., None]


def add_distractors(img, msk):
    size = img.shape[0]
    out = img.astype(np.float32)
    msk = msk.copy()
    for _ in range(np.random.randint(1, 3)):
        m, tex = _bar(size) if np.random.rand() < 0.65 else _region(size)
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), np.random.uniform(0.6, 1.5))[..., None]
        out = out * (1 - soft) + tex * soft
        msk[m, :3] = 0
    return np.clip(out, 0, 255).astype(np.uint8), msk


def wild_sample(load, n, idx, size, distractors):
    img, msk = _crop(load, n, idx, size)
    if distractors and np.random.rand() < P_DISTRACTOR:
        img, msk = add_distractors(img, msk)
    return img, msk
