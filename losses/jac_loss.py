import torch
import torch.nn as nn
import torch.nn.functional as F

from .crack_loss import CrackLoss, _to_float


def layout_target(t):
    j, b = t[:, 2] > 0.5, t[:, 1] > 0.5
    lab = torch.full_like(j, 2, dtype=torch.long)
    lab[b] = 0
    lab[j] = 1
    return lab


def tversky_loss(p, y, w, alpha=0.3, beta=0.7, smooth=1.0):
    tp = (p * y * w).sum((1, 2, 3))
    fp = (p * (1 - y) * w).sum((1, 2, 3))
    fn = ((1 - p) * y * w).sum((1, 2, 3))
    return (1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()


class JACLoss(nn.Module):
    def __init__(self, lambda_layout=0.5, lambda_jfp=0.5, lambda_jtversky=0.5, lambda_unc=0.5, unc_samples=8,
                 **crack_kw):
        super().__init__()
        self.crack = CrackLoss(**crack_kw)
        self.l_lay, self.l_jfp, self.l_jtv, self.l_unc = lambda_layout, lambda_jfp, lambda_jtversky, lambda_unc
        self.T = unc_samples

    def forward(self, outputs, target):
        res = self.crack(outputs, target)
        with torch.autocast(device_type=target.device.type, enabled=False):
            out = {k: _to_float(v) for k, v in outputs.items()}
            t = target.float()
            y, joint, valid = t[:, :1], t[:, 2:3], t[:, 3:4]
            logit = out['main']
            p = torch.sigmoid(logit)
            zero = y.new_zeros(())
            extra = zero

            lay = out.get('layout')
            if lay is not None and self.l_lay > 0 and valid.sum() > 0:
                ce = F.cross_entropy(lay, layout_target(t), reduction='none')
                res['layout'] = (ce * valid[:, 0]).sum() / valid[:, 0].sum().clamp(min=1)
                extra = extra + self.l_lay * res['layout']
            if self.l_jfp > 0 and valid.sum() > 0:
                intact = joint * (1 - y) * valid
                res['jfp'] = (p * intact).sum() / intact.sum().clamp(min=1)
                extra = extra + self.l_jfp * res['jfp']
            if self.l_jtv > 0 and valid.sum() > 0:
                res['jtversky'] = tversky_loss(p, y, joint * valid)
                extra = extra + self.l_jtv * res['jtversky']
            lv = out.get('logvar')
            if lv is not None and self.l_unc > 0:
                std = torch.exp(0.5 * lv)
                eps = torch.randn((self.T,) + logit.shape, device=logit.device)
                lt = logit[None] + std[None] * eps
                ll = -F.binary_cross_entropy_with_logits(lt, y[None].expand_as(lt), reduction='none')
                res['unc'] = -(torch.logsumexp(ll, 0) - torch.log(torch.tensor(float(self.T)))).mean()
                extra = extra + self.l_unc * res['unc']
            for k in ('layout', 'jfp', 'jtversky', 'unc'):
                res.setdefault(k, zero)
            res['total'] = res['total'] + extra
        return res
