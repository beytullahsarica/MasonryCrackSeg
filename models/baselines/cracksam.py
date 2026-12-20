import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAM_WEIGHTS = {'vit_b': 'sam_vit_b_01ec64.pth', 'vit_l': 'sam_vit_l_0b3195.pth', 'vit_h': 'sam_vit_h_4b8939.pth'}


class LoRAqkv(nn.Module):

    def __init__(self, qkv, r):
        super().__init__()
        self.qkv, self.dim = qkv, qkv.in_features
        self.a_q, self.b_q = nn.Linear(self.dim, r, bias=False), nn.Linear(r, self.dim, bias=False)
        self.a_v, self.b_v = nn.Linear(self.dim, r, bias=False), nn.Linear(r, self.dim, bias=False)
        for a, b in ((self.a_q, self.b_q), (self.a_v, self.b_v)):
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)

    def forward(self, x):
        out = self.qkv(x)
        d = self.dim
        return torch.cat([out[..., :d] + self.b_q(self.a_q(x)), out[..., d:2 * d],
                          out[..., 2 * d:] + self.b_v(self.a_v(x))], -1)


class CrackSAM(nn.Module):
    def __init__(self, variant='vit_b', rank=4, pretrained=True):
        super().__init__()
        from segment_anything import sam_model_registry
        sam = sam_model_registry[variant](checkpoint=None)
        if pretrained:
            f = os.path.join(ROOT, 'weights', 'sam', SAM_WEIGHTS[variant])
            if not os.path.isfile(f):
                raise FileNotFoundError(f'SAM weights not found: {f}')
            sam.load_state_dict(torch.load(f, map_location='cpu'), strict=True)
            print(f'[CrackSAM] SAM {variant} weights: {f}')
        for p in sam.image_encoder.parameters():
            p.requires_grad_(False)
        for blk in sam.image_encoder.blocks:
            blk.attn.qkv = LoRAqkv(blk.attn.qkv, rank)
        self.image_encoder, self.prompt_encoder, self.mask_decoder = sam.image_encoder, sam.prompt_encoder, sam.mask_decoder
        self.patch = 16
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        n = sum(p.numel() for p in self.parameters()) / 1e6
        print(f'[CrackSAM] {variant}, LoRA r={rank} on q,v: {n:.2f}M params, {tr:.2f}M trainable')

    def _encode(self, x):
        enc = self.image_encoder
        t = enc.patch_embed(x)
        pe = enc.pos_embed
        if pe.shape[1:3] != t.shape[1:3]:
            pe = F.interpolate(pe.permute(0, 3, 1, 2), size=t.shape[1:3], mode='bicubic',
                               align_corners=False).permute(0, 2, 3, 1)
        t = t + pe
        for blk in enc.blocks:
            t = blk(t)
        return enc.neck(t.permute(0, 3, 1, 2))

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.patch, (-w) % self.patch
        xp = F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x
        H, W = xp.shape[-2:]
        emb = self._encode(xp)
        gh, gw = emb.shape[-2:]
        pen = self.prompt_encoder
        sparse = emb.new_zeros((1, 0, pen.embed_dim), dtype=pen.no_mask_embed.weight.dtype)
        dense = pen.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, gh, gw)
        image_pe = pen.pe_layer((gh, gw)).unsqueeze(0)
        masks, _ = self.mask_decoder.predict_masks(image_embeddings=emb, image_pe=image_pe,
                                                   sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense)
        logits = F.interpolate(masks[:, :1], size=(H, W), mode='bilinear', align_corners=False)[..., :h, :w]
        if self.training:
            return {'main': logits, 'sides': [], 'edges': []}
        return torch.sigmoid(logits)
