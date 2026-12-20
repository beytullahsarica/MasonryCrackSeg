import glob
import os

import torch
import torch.nn as nn

SMP_MODELS = {
    'unet': 'Unet', 'unetplusplus': 'UnetPlusPlus', 'deeplabv3': 'DeepLabV3',
    'deeplabv3plus': 'DeepLabV3Plus', 'fpn': 'FPN', 'pspnet': 'PSPNet', 'pan': 'PAN',
    'manet': 'MAnet', 'linknet': 'Linknet', 'segformer': 'Segformer', 'upernet': 'UPerNet',
}


def normalize_name(model_name):
    return model_name.lower().replace('-', '').replace('_', '').replace('+', 'plus')


class SMPWrapper(nn.Module):
    def __init__(self, smp_model):
        super().__init__()
        self.model = smp_model

    def forward(self, x):
        logits = self.model(x)
        if self.training:
            return {'main': logits, 'sides': [], 'edges': []}
        return torch.sigmoid(logits)


def get_model(model_name, backbone='mit_b2', pretrained=True, in_channels=3, **kwargs):
    name = normalize_name(model_name)
    if name in ('dinov2', 'dino'):
        from .baselines.dino_head import DinoHead
        tn = backbone if backbone.startswith('vit_') else 'vit_small_patch14_dinov2.lvd142m'
        return DinoHead(timm_name=tn, pretrained=pretrained, in_channels=in_channels)
    if name == 'jacnet':
        from .jacnet import JACNet
        tn = backbone if backbone.startswith('vit_') else 'vit_small_patch14_dinov2.lvd142m'
        return JACNet(timm_name=tn, pretrained=pretrained, in_channels=in_channels, **kwargs)
    if name == 'deepcrack':
        from .baselines import DeepCrackZou
        return DeepCrackZou(in_channels=in_channels, pretrained=pretrained)
    if name == 'cracksam':
        from .baselines.cracksam import CrackSAM
        return CrackSAM(variant=backbone if backbone in ('vit_b', 'vit_l', 'vit_h') else 'vit_b', pretrained=pretrained)
    if name.startswith('hrsegnet'):
        from .baselines import HrSegNet
        base = int(name[len('hrsegnetb'):]) if name.startswith('hrsegnetb') else 48
        return HrSegNet(in_channels=in_channels, base=base)
    if name in SMP_MODELS:
        return _create_smp_model(name, backbone, pretrained, in_channels)
    raise ValueError(f"Unknown model '{model_name}'. Options: jacnet, dinov2, deepcrack, hrsegnet, cracksam, "
                     f"{', '.join(sorted(SMP_MODELS))}")


HF_CACHES = tuple(os.path.expanduser(d) for d in os.environ.get('TIMM_WEIGHT_DIRS', '~/.cache/huggingface/hub').split(':') if d)


def timm_weight_file(timm_name):
    for root in HF_CACHES:
        hits = sorted(glob.glob(os.path.join(root, f'models--timm--{timm_name}', 'snapshots', '*', 'model.safetensors'))
                      + glob.glob(os.path.join(root, f'models--timm--{timm_name}', 'snapshots', '*', 'pytorch_model.bin')))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'no cached weights for timm model {timm_name!r} in {HF_CACHES}; name the exact tag '
                            f'(e.g. tu-convnext_tiny.fb_in22k_ft_in1k) or download it first (ask the user)')


def _create_smp_model(name, backbone, pretrained, in_channels):
    import segmentation_models_pytorch as smp
    arch = SMP_MODELS[name]
    if name == 'segformer':
        if not backbone.startswith('mit_'):
            backbone = 'mit_b2'
        if not hasattr(smp, 'Segformer'):
            print("[WARN] this SMP version has no Segformer; falling back to FPN + MiT (as in the earlier runs)")
            arch = 'FPN'
    if name == 'upernet' and not hasattr(smp, 'UPerNet'):
        raise ImportError("UPerNet needs segmentation-models-pytorch>=0.4 (pip install -U segmentation-models-pytorch)")
    kw = {}
    if backbone.startswith('tu-') and pretrained:
        f = timm_weight_file(backbone[3:])
        kw['pretrained_cfg_overlay'] = dict(file=f)
        print(f"[SMP] timm weights: {f}")
    model = getattr(smp, arch)(encoder_name=backbone, encoder_weights='imagenet' if pretrained else None,
                               in_channels=in_channels, classes=1, **kw)
    print(f"[SMP] {arch}(encoder={backbone}) {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    return SMPWrapper(model)


def list_models():
    print("Proposed: (to be added after the baseline error analysis)")
    print("Baselines: SMP models below + deepcrack, hrsegnet")
    print("Crack-specific baselines (re-implemented): deepcrack, hrsegnet[b16|b32|b48]")
    print("SMP baselines: " + ", ".join(sorted(SMP_MODELS)))
