import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import SweepMeter, cldice_metric


def pad_to_multiple(x, m=32):
    h, w = x.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    if ph or pw:
        mode = 'reflect' if (ph < h and pw < w) else 'replicate'
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


INFER_AMP = os.environ.get("INFER_AMP", "1") != "0"


def _fwd(model, x):
    with torch.autocast("cuda", dtype=torch.float16, enabled=INFER_AMP and x.is_cuda):
        return model(x).float()


@torch.no_grad()
def _predict_full(model, x, tta='none', multiple=32):
    x, (h, w) = pad_to_multiple(x, multiple)
    if tta == 'none':
        p = _fwd(model, x)
    else:
        rots = (0, 2) if tta == 'flip' else (0, 1, 2, 3)
        acc = 0.0
        for k in rots:
            for flip in (False, True):
                xi = torch.rot90(x, k, dims=(2, 3)) if k else x
                if flip:
                    xi = torch.flip(xi, dims=(3,))
                pi = _fwd(model, xi)
                if flip:
                    pi = torch.flip(pi, dims=(3,))
                if k:
                    pi = torch.rot90(pi, -k, dims=(2, 3))
                acc = acc + pi
        p = acc / (2 * len(rots))
    return p[..., :h, :w]


def _ramp(n, overlap, device):
    w = torch.ones(n, device=device)
    if overlap > 0:
        r = torch.linspace(1.0 / (overlap + 1), 1.0, overlap, device=device)
        w[:overlap] = r
        w[-overlap:] = torch.minimum(w[-overlap:], r.flip(0))
    return w


@torch.no_grad()
def predict(model, x, tta='none', multiple=32, tile=0, overlap=0.25):
    h, w = x.shape[-2:]
    if not tile or (h <= tile and w <= tile):
        return _predict_full(model, x, tta, multiple)
    ov = int(tile * overlap)
    step = tile - ov
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    out = torch.zeros((x.shape[0], 1, h, w), device=x.device)
    norm = torch.zeros((1, 1, h, w), device=x.device)
    th, tw = min(tile, h), min(tile, w)
    wgt = (_ramp(th, min(ov, th // 2), x.device)[:, None] * _ramp(tw, min(ov, tw // 2), x.device)[None, :])[None, None]
    for y0 in ys:
        for x0 in xs:
            p = _predict_full(model, x[..., y0:y0 + th, x0:x0 + tw], tta, multiple)
            out[..., y0:y0 + th, x0:x0 + tw] += p.float() * wgt
            norm[..., y0:y0 + th, x0:x0 + tw] += wgt
    return out / norm


def connected_component_filter(prob, threshold, min_size=20, fill_holes=True):
    from scipy import ndimage
    out = prob.clone()
    for i in range(prob.shape[0]):
        fg = prob[i, 0].float().cpu().numpy() > threshold
        lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
        if n:
            small = np.bincount(lab.ravel()) < min_size
            small[0] = False
            drop = small[lab]
            if drop.any():
                out[i, 0][torch.from_numpy(drop).to(prob.device)] = 0
        if fill_holes:
            lab, n = ndimage.label(~fg)
            if n:
                small = np.bincount(lab.ravel()) < min_size
                small[0] = False
                fill = small[lab]
                if fill.any():
                    out[i, 0][torch.from_numpy(fill).to(prob.device)] = 1
    return out


def _downscale(a, max_side):
    s = int(np.ceil(max(a.shape) / max_side)) if max_side else 1
    if s <= 1:
        return a
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    return F.max_pool2d(t, s, s, ceil_mode=True)[0, 0].numpy()


class MasonryCounter:
    KEYS = ('joint_px', 'joint_fp', 'brick_px', 'brick_fp', 'fp_all', 'crack_joint', 'tp_joint', 'crack_off',
            'tp_off')

    def __init__(self):
        self.total = dict.fromkeys(self.KEYS, 0.0)
        self.n_images = 0

    def update(self, pred, tgt):
        if tgt[3].max() < 0.5:
            return None
        c, b, j = tgt[0] > 0.5, tgt[1] > 0.5, tgt[2] > 0.5
        jn, bn = j & ~c, b & ~c & ~j
        cnt = dict(joint_px=jn.sum(), joint_fp=(pred & jn).sum(), brick_px=bn.sum(), brick_fp=(pred & bn).sum(),
                   fp_all=(pred & ~c).sum(), crack_joint=(c & j).sum(), tp_joint=(pred & c & j).sum(),
                   crack_off=(c & ~j).sum(), tp_off=(pred & c & ~j).sum())
        cnt = {k: float(v) for k, v in cnt.items()}
        for k in self.KEYS:
            self.total[k] += cnt[k]
        self.n_images += 1
        return cnt

    @staticmethod
    def rates(c):
        d = lambda a, b: a / b if b > 0 else float('nan')
        return dict(joint_fp_rate=d(c['joint_fp'], c['joint_px']), brick_fp_rate=d(c['brick_fp'], c['brick_px']),
                    fp_share_on_joints=d(c['joint_fp'], c['fp_all']),
                    recall_in_joint_band=d(c['tp_joint'], c['crack_joint']),
                    recall_off_joint=d(c['tp_off'], c['crack_off']))


class CrackInference:
    def __init__(self, model, device='cuda', tta='none', use_cc_filter=False, cc_min_size=20, tol=2, tile=1024,
                 overlap=0.25, probs_max_side=2048):
        self.model = model.to(device).eval()
        self.device, self.tta = device, tta
        self.use_cc_filter, self.cc_min_size, self.tol = use_cc_filter, cc_min_size, tol
        self.tile, self.overlap, self.probs_max_side = tile, overlap, probs_max_side

    def _prob(self, images):
        return predict(self.model, images.to(self.device), self.tta, tile=self.tile, overlap=self.overlap)

    @torch.no_grad()
    def find_threshold(self, val_loader, limit=0):
        meter = SweepMeter(device=self.device)
        for i, (images, masks) in enumerate(val_loader):
            if limit and i >= limit:
                break
            meter.update(self._prob(images), masks[:, :1].to(self.device))
        s = meter.summary()
        print(f"[VAL] tta={self.tta} ODS={s['ods']:.4f} @ threshold={s['threshold']:.2f}")
        return s['threshold'], s

    @torch.no_grad()
    def evaluate(self, loader, threshold, save_dir, suffix='', fig_gen=None, save_figs=12, save_probs=True, limit=0):
        assert loader.batch_size == 1, "test loader must use batch_size=1 (native-resolution images)"
        exact = SweepMeter(device=self.device)
        tolm = SweepMeter(tol=self.tol, device=self.device) if self.tol > 0 else None
        mas = MasonryCounter()
        names = getattr(loader.dataset, 'img_list', None)
        cl_scores, used, grid, per_mas, probs = [], [], [], [], {}
        n_total = min(limit, len(loader)) if limit else len(loader)
        print(f"\n[TEST] threshold(from val)={threshold:.2f} tta={self.tta} cc={self.use_cc_filter} "
              f"tile={self.tile}")
        for i, (images, masks) in enumerate(loader):
            if limit and i >= limit:
                break
            prob = self._prob(images)
            if self.use_cc_filter:
                prob = connected_component_filter(prob, threshold, self.cc_min_size)
            tgt = masks[0].to(self.device)
            exact.update(prob, tgt[None, :1])
            if tolm is not None:
                tolm.update(prob, tgt[None, :1])
            name = names[i] if names and i < len(names) else f'sample_{i:04d}.png'
            used.append(name)
            pred = prob[0, 0] > threshold
            per_mas.append(mas.update(pred, tgt))
            prob_np = prob[0, 0].float().cpu().numpy()
            gt_np = masks[0, 0].numpy() > 0.5
            cl_scores.append(cldice_metric(prob_np > threshold, gt_np))
            if save_probs:
                probs[os.path.splitext(name)[0]] = np.round(_downscale(prob_np, self.probs_max_side) * 255
                                                            ).astype(np.uint8)
            if fig_gen is not None and len(grid) < 6:
                s = int(np.ceil(max(prob_np.shape) / 1024))
                grid.append((name, images[0, :, ::s, ::s].cpu(), gt_np[::s, ::s], prob_np[::s, ::s]))
            if fig_gen is not None and 0 <= i < save_figs:
                s = int(np.ceil(max(prob_np.shape) / 1024))
                fig_gen.save_sample(name, images[0, :, ::s, ::s].cpu(), gt_np[::s, ::s], prob_np[::s, ::s], threshold,
                                    subdir=f'prediction_samples{suffix}')
            if i % 50 == 0:
                print(f"  {i}/{n_total}")

        at_thr, best, at05 = exact.summary(threshold), exact.summary(), exact.summary(0.5)
        res = {
            'threshold_from_val': threshold,
            'precision': at_thr['precision'], 'recall': at_thr['recall'], 'f1': at_thr['f1'], 'iou': at_thr['iou'],
            'miou': at_thr['miou'], 'mf1': at_thr['mf1'], 'accuracy': at_thr['accuracy'],
            'specificity': at_thr['specificity'], 'dice': at_thr['dice'],
            'f1_at_0.5': at05['f1'], 'iou_at_0.5': at05['iou'],
            'ods': best['ods'], 'ods_threshold': best['ods_threshold'], 'ois': best['ois'],
        }
        per = exact.per_image_scores(threshold)
        res.update({'per_image_f1_mean': float(np.mean(per['f1'])), 'per_image_f1_std': float(np.std(per['f1'])),
                    'per_image_iou_mean': float(np.mean(per['iou'])), 'per_image_iou_std': float(np.std(per['iou']))})
        if tolm is not None:
            t_thr, t_best = tolm.summary(threshold), tolm.summary()
            r = self.tol
            res.update({f'precision_tol{r}': t_thr['precision'], f'recall_tol{r}': t_thr['recall'],
                        f'f1_tol{r}': t_thr['f1'], f'ods_tol{r}': t_best['ods'], f'ois_tol{r}': t_best['ois']})
        cl = [c for c in cl_scores if c is not None]
        res['cldice'] = float(np.mean(cl)) if cl else None
        res['masonry_images'] = mas.n_images
        if mas.n_images:
            res.update(MasonryCounter.rates(mas.total))
        res.update({'n_images': len(used), 'tta': self.tta, 'cc_filter': self.use_cc_filter})

        self._write_csvs(save_dir, suffix, exact, threshold, used, cl_scores, per_mas)
        if save_probs and probs:
            np.savez_compressed(os.path.join(save_dir, f'probs{suffix}.npz'), **probs)
        if fig_gen is not None:
            fig_gen.plot_pr_curve(exact.sweep_table(), threshold, name=f'fig_pr_curve{suffix}.png')
            fig_gen.plot_confusion_matrix(at_thr, threshold, name=f'fig_confusion_matrix{suffix}.png')
            fig_gen.plot_prediction_grid(grid, threshold, name=f'fig_prediction_samples{suffix}.png')
        self._print(res)
        return res

    @staticmethod
    def _write_csvs(save_dir, suffix, meter, threshold, names, cl_scores, per_mas):
        per = meter.per_image_scores(threshold)
        mk = ('joint_fp_rate', 'brick_fp_rate', 'fp_share_on_joints', 'recall_in_joint_band', 'recall_off_joint')
        with open(os.path.join(save_dir, f'test_per_image{suffix}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image', 'precision', 'recall', 'f1', 'iou', 'cldice'] + list(mk) + list(MasonryCounter.KEYS) + ['tp', 'pred_px', 'gt_px'])
            for k, n in enumerate(names):
                row = [n] + [f"{per[m][k]:.6f}" for m in ('precision', 'recall', 'f1', 'iou')]
                row.append('' if cl_scores[k] is None else f"{cl_scores[k]:.6f}")
                c = per_mas[k]
                if c is None:
                    row += [''] * (len(mk) + len(MasonryCounter.KEYS))
                else:
                    r = MasonryCounter.rates(c)
                    row += [f"{r[m]:.6f}" for m in mk] + [f"{c[m]:.0f}" for m in MasonryCounter.KEYS]
                tp, n_p, _, n_g = meter.per_image[k][meter.index_of(threshold)].tolist()
                w.writerow(row + [f'{v:.0f}' for v in (tp, n_p, n_g)])
        with open(os.path.join(save_dir, f'test_threshold_sweep{suffix}.csv'), 'w', newline='') as f:
            rows = meter.sweep_table()
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    @staticmethod
    def _print(res):
        print(f"\n{'=' * 60}\nTEST RESULTS\n{'=' * 60}")
        for k, v in res.items():
            print(f"  {k:<22} {v:.4f}" if isinstance(v, float) else f"  {k:<22} {v}")
        print('=' * 60)
