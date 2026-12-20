import torch
import torch.nn as nn
import torch.nn.functional as F


class WallLoss(nn.Module):
    def __init__(self, base, lambda_wall=0.5, lambda_out=0.0):
        super().__init__()
        self.base, self.lw, self.lo = base, lambda_wall, lambda_out

    def forward(self, outputs, target):
        if target.shape[1] != 5:
            raise ValueError(f'WallLoss needs 5 target channels (… , wall), got {tuple(target.shape)}')
        res = self.base(outputs, target[:, :4])
        with torch.autocast(device_type=target.device.type, enabled=False):
            wall = target[:, 4:5].float()
            w = outputs['wall'].float()
            bce = F.binary_cross_entropy_with_logits(w, wall)
            q, nw = 1 - torch.sigmoid(w), 1 - wall
            has = (nw.sum((1, 2, 3)) > 0).float()
            inter, den = (q * nw).sum((1, 2, 3)), (q + nw).sum((1, 2, 3))
            dice = ((1 - (2 * inter + 1) / (den + 1)) * has).sum() / has.sum().clamp(min=1)
            res['wall_bce'], res['wall_dice'] = bce, dice
            off = (torch.sigmoid(outputs['crack'].float()) * nw).sum() / nw.sum().clamp(min=1)
            res['crack_off_wall'] = off
            extra = self.lw * (bce + dice) + self.lo * off
        res['total'] = res['total'] + extra
        return res
