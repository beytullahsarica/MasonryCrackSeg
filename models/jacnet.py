import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def box_mean(x, k):
    x = F.avg_pool2d(x, (k, 1), 1, (k // 2, 0), count_include_pad=False)
    return F.avg_pool2d(x, (1, k), 1, (0, k // 2), count_include_pad=False)


def masked_local_mean(x, w, k):
    num = box_mean(x * w, k)
    den = box_mean(w, k)
    return num / (den + 1e-4), den


class JointRelativeResidual(nn.Module):
    def __init__(self, c, cout, windows=(15, 41)):
        super().__init__()
        self.windows = tuple(windows)
        self.fuse = nn.Sequential(_cbr(c * (1 + 2 * len(self.windows)), cout), _cbr(cout, cout))

    def forward(self, x, pj, pb):
        feats = [x]
        for k in self.windows:
            mj, _ = masked_local_mean(x, pj, k)
            mb, _ = masked_local_mean(x, pb, k)
            feats += [pj * (x - mj), pb * (x - mb)]
        return self.fuse(torch.cat(feats, 1))


class JACNet(nn.Module):
    LAYOUT_CLASSES = ('brick', 'joint', 'other')

    def __init__(self, timm_name='vit_small_patch14_dinov2.lvd142m', pretrained=True, layers=(2, 5, 8, 11),
                 dim=128, in_channels=3, layout=True, jrr=True, unc=True, windows=(15, 41)):
        super().__init__()
        import timm
        if jrr and not layout:
            raise ValueError('jrr needs the layout head (layout=True)')
        self.use_layout, self.use_jrr, self.use_unc = layout, jrr, unc
        self.windows = tuple(windows)
        kw = dict(pretrained=pretrained, dynamic_img_size=True, num_classes=0)
        if pretrained:
            from .model_registry import timm_weight_file
            kw['pretrained_cfg_overlay'] = dict(file=timm_weight_file(timm_name))
        self.encoder = timm.create_model(timm_name, **kw)
        self.patch = self.encoder.patch_embed.patch_size[0]
        self.layers = tuple(layers)
        c = self.encoder.embed_dim
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, 1) for _ in self.layers])
        self.fuse = _cbr(dim * len(self.layers), dim)
        self.stem = nn.Sequential(_cbr(in_channels, 16, s=2), _cbr(16, 32, s=2))
        self.base = nn.Sequential(_cbr(dim + 32, 64), _cbr(64, 64))
        if layout:
            self.layout_head = nn.Sequential(_cbr(64, 32), nn.Conv2d(32, len(self.LAYOUT_CLASSES), 1))
        self.jrr = JointRelativeResidual(64, 64, windows) if jrr else None
        self.dec = _cbr(64, 32)
        self.out = nn.Conv2d(32, 1, 1)
        if unc:
            self.logvar = nn.Conv2d(32, 1, 1)
            nn.init.zeros_(self.logvar.weight)
            nn.init.constant_(self.logvar.bias, -4.0)
        n = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"[JACNet] {timm_name}, layout={layout} jrr={jrr} unc={unc} windows={self.windows}: {n:.2f}M params")

    def xai_layer(self):
        return 'fuse', self.fuse

    def _features(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.patch, (-w) % self.patch
        xp = F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x
        feats = self.encoder.get_intermediate_layers(xp, n=self.layers, reshape=True)
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, feats)], 1))
        s = self.stem(xp)
        f = F.interpolate(f, size=s.shape[-2:], mode='bilinear', align_corners=False)
        return self.base(torch.cat([f, s], 1)), xp.shape[-2:], (h, w)

    def forward_all(self, x):
        z, (H, W), (h, w) = self._features(x)
        lay = None
        if self.use_layout:
            lay = self.layout_head(z)
            if self.use_jrr:
                p = torch.softmax(lay, 1)
                z = self.jrr(z, p[:, 1:2], p[:, 0:1])
        d = self.dec(z)
        up = lambda t: F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)[..., :h, :w]
        logit = up(self.out(d))
        logvar = up(self.logvar(d)).clamp(-10, 6) if self.use_unc else None
        return logit, (up(lay) if lay is not None else None), logvar

    def forward(self, x):
        logit, lay, logvar = self.forward_all(x)
        if self.training:
            return {'main': logit, 'sides': [], 'edges': [], 'layout': lay, 'logvar': logvar}
        return torch.sigmoid(logit)

    @torch.no_grad()
    def predict_maps(self, x):
        logit, lay, logvar = self.forward_all(x)
        std = torch.exp(0.5 * logvar) if logvar is not None else None
        return torch.sigmoid(logit), std, (torch.softmax(lay, 1) if lay is not None else None)

    @staticmethod
    def brick_scale(layout_prob, min_px=50):
        import numpy as np
        from scipy import ndimage
        b = (layout_prob[0].argmax(0) == 0).cpu().numpy()
        lab, n = ndimage.label(b)
        if n == 0:
            return None
        dt = ndimage.distance_transform_edt(b)
        size = np.bincount(lab.ravel())
        mx = ndimage.maximum(dt, lab, index=np.arange(1, n + 1))
        sides = 2.0 * np.asarray(mx)[size[1:] >= min_px]
        return float(np.median(sides)) if sides.size else None
