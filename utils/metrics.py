import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


class SweepMeter:
    def __init__(self, thresholds=None, tol=0, device='cpu'):
        thr = DEFAULT_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=np.float32)
        self.thresholds = torch.tensor(thr, dtype=torch.float32)
        self._thr = self.thresholds.to(device).view(-1, 1, 1, 1)
        self.tol = int(tol)
        self.reset()

    def reset(self):
        self.per_image = []
        self.total = torch.zeros(len(self.thresholds), 4, dtype=torch.float64)
        self.n_pixels = 0.0
        self.soft = [0.0, 0.0, 0.0]

    @torch.no_grad()
    def update(self, prob, target):
        thr = self._thr.to(prob.device)
        for i in range(prob.shape[0]):
            p = prob[i:i + 1].float()
            g = (target[i:i + 1].to(p.device) > 0.5).float()
            g_match = F.max_pool2d(g, 2 * self.tol + 1, 1, self.tol) if self.tol > 0 else g
            chunk = max(1, int(2e8 // max(p.numel(), 1)))
            parts = []
            for t0 in range(0, thr.shape[0], chunk):
                pb = (p > thr[t0:t0 + chunk]).float()
                pb_match = F.max_pool2d(pb, 2 * self.tol + 1, 1, self.tol) if self.tol > 0 else pb
                tp_p = (pb * g_match).sum(dim=(1, 2, 3))
                n_p = pb.sum(dim=(1, 2, 3))
                tp_g = (pb_match * g).sum(dim=(1, 2, 3))
                parts.append(torch.stack([tp_p, n_p, tp_g, g.sum().expand_as(n_p)], dim=1))
            stats = torch.cat(parts).double().cpu()
            self.per_image.append(stats)
            self.total += stats
            self.n_pixels += float(g.numel())
            self.soft[0] += float((p * g).sum()); self.soft[1] += float(p.sum()); self.soft[2] += float(g.sum())

    @staticmethod
    def _scores(s):
        tp_p, n_p, tp_g, n_g = s.unbind(-1)
        pr = tp_p / n_p.clamp(min=1)
        re = tp_g / n_g.clamp(min=1)
        f1 = 2 * pr * re / (pr + re).clamp(min=1e-12)
        iou = tp_p / (n_p + n_g - tp_p).clamp(min=1)
        return pr, re, f1, iou

    def index_of(self, threshold):
        return int(torch.argmin((self.thresholds - float(threshold)).abs()))

    def _per_image_f1(self):
        per = torch.stack(self.per_image)
        _, _, f1, _ = self._scores(per)
        empty = (per[..., 1] == 0) & (per[..., 3] == 0)
        return torch.where(empty, torch.ones_like(f1), f1)

    def summary(self, threshold=None):
        pr, re, f1, iou = self._scores(self.total)
        ods_idx = int(torch.argmax(f1))
        j = ods_idx if threshold is None else self.index_of(threshold)
        ois = float(self._per_image_f1().max(dim=1).values.mean()) if self.per_image else 0.0
        tp, n_p, n_g = float(self.total[j, 0]), float(self.total[j, 1]), float(self.total[j, 3])
        fp, fn = n_p - tp, n_g - tp
        tn = self.n_pixels - tp - fp - fn
        iou_bg = tn / max(tn + fp + fn, 1.0)
        f1_bg = 2 * tn / max(2 * tn + fp + fn, 1.0)
        return {'threshold': float(self.thresholds[j]), 'precision': float(pr[j]), 'recall': float(re[j]),
                'f1': float(f1[j]), 'iou': float(iou[j]),
                'miou': 0.5 * (float(iou[j]) + iou_bg), 'mf1': 0.5 * (float(f1[j]) + f1_bg),
                'ods': float(f1[ods_idx]),
                'ods_threshold': float(self.thresholds[ods_idx]), 'ois': ois,
                'accuracy': (tp + tn) / max(self.n_pixels, 1.0), 'specificity': tn / max(tn + fp, 1.0),
                'dice': 2 * self.soft[0] / max(self.soft[1] + self.soft[2], 1e-8),
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}

    def per_image_scores(self, threshold):
        j = self.index_of(threshold)
        per = torch.stack(self.per_image)[:, j]
        pr, re, f1, iou = self._scores(per)
        f1 = torch.where((per[:, 1] == 0) & (per[:, 3] == 0), torch.ones_like(f1), f1)
        return {'precision': pr.numpy(), 'recall': re.numpy(), 'f1': f1.numpy(), 'iou': iou.numpy()}

    def sweep_table(self):
        pr, re, f1, iou = self._scores(self.total)
        return [{'threshold': float(t), 'precision': float(a), 'recall': float(b), 'f1': float(c), 'iou': float(d)}
                for t, a, b, c, d in zip(self.thresholds, pr, re, f1, iou)]


def cldice_metric(pred, gt):
    try:
        from skimage.morphology import skeletonize
    except ImportError:
        return None
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return float(2 * tprec * tsens / (tprec + tsens + 1e-8))
