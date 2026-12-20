import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DinoHead(nn.Module):
    def __init__(self, timm_name='vit_small_patch14_dinov2.lvd142m', pretrained=True, layers=(2, 5, 8, 11),
                 dim=128, in_channels=3):
        super().__init__()
        import timm
        kw = dict(pretrained=pretrained, dynamic_img_size=True, num_classes=0)
        if pretrained:
            from ..model_registry import timm_weight_file
            kw['pretrained_cfg_overlay'] = dict(file=timm_weight_file(timm_name))
        self.encoder = timm.create_model(timm_name, **kw)
        self.patch = self.encoder.patch_embed.patch_size[0]
        self.layers = tuple(layers)
        c = self.encoder.embed_dim
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, 1) for _ in self.layers])
        self.fuse = _cbr(dim * len(self.layers), dim)
        self.stem = nn.Sequential(_cbr(in_channels, 16, s=2), _cbr(16, 32, s=2))
        self.dec = nn.Sequential(_cbr(dim + 32, 64), _cbr(64, 32))
        self.out = nn.Conv2d(32, 1, 1)
        n = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"[DINO] {timm_name} + light head, layers {self.layers}: {n:.2f}M params")

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.patch, (-w) % self.patch
        xp = F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x
        H, W = xp.shape[-2:]
        feats = self.encoder.get_intermediate_layers(xp, n=self.layers, reshape=True)
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, feats)], 1))
        s = self.stem(xp)
        f = F.interpolate(f, size=s.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.out(self.dec(torch.cat([f, s], 1)))
        logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)[..., :h, :w]
        if self.training:
            return {'main': logits, 'sides': [], 'edges': []}
        return torch.sigmoid(logits)
