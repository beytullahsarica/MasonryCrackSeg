import torch
import torch.nn as nn
import torch.nn.functional as F

WALL_BIAS_INIT = 3.0


def _widen(conv):
    new = nn.Conv2d(conv.in_channels, 2, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups,
                    bias=True)
    with torch.no_grad():
        new.weight[:1].copy_(conv.weight)
        new.weight[1:].normal_(0, 1e-3)
        new.bias[0] = conv.bias[0] if conv.bias is not None else 0.0
        new.bias[1] = WALL_BIAS_INIT
    return new


def log1mexp(x):
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


class WallGateNet(nn.Module):
    def __init__(self, base, mode='gate'):
        super().__init__()
        if mode not in ('head', 'gate'):
            raise ValueError(f'wall mode {mode!r}: head | gate')
        self.mode, self.base = mode, base
        kind = type(base).__name__
        if kind == 'SMPWrapper':
            head = getattr(base.model, 'segmentation_head', None)
            idx = [i for i, m in enumerate(head or []) if isinstance(m, nn.Conv2d) and m.out_channels == 1]
            if head is None or len(idx) != 1:
                raise ValueError(f'{type(base.model).__name__}: no single 1-channel conv in segmentation_head')
            head[idx[0]] = _widen(head[idx[0]])
            self.kind = 'smp'
        elif kind == 'JACNet':
            if base.use_layout or base.use_unc:
                raise ValueError('WallGateNet on JACNet: use the plain variant (layout=0,jrr=0,unc=0)')
            base.out = _widen(base.out)
            self.kind = 'jac'
        else:
            raise ValueError(f'WallGateNet does not support {kind} yet')
        print(f'[WallGate] mode={mode} on {kind}: wall channel added to the last conv')

    def xai_layer(self):
        return self.base.xai_layer() if hasattr(self.base, 'xai_layer') else None

    def _split(self, x):
        z = self.base.model(x) if self.kind == 'smp' else self.base.forward_all(x)[0]
        return z[:, :1], z[:, 1:2]

    def answer_logit(self, c, w):
        if self.mode == 'head':
            return c
        c, w = c.float(), w.float()
        logp = (F.logsigmoid(c) + F.logsigmoid(w)).clamp(max=-1e-6)
        return logp - log1mexp(logp)

    def forward(self, x):
        c, w = self._split(x)
        main = self.answer_logit(c, w)
        if self.training:
            return {'main': main, 'crack': c, 'wall': w, 'sides': [], 'edges': []}
        return torch.sigmoid(main)

    @torch.no_grad()
    def predict_maps(self, x):
        c, w = self._split(x)
        return torch.sigmoid(self.answer_logit(c, w)), torch.sigmoid(w)


