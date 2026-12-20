# MasonryCrackSeg

Code, data split, wall outlines and trained models for the paper

> B. Sarica, *Wall-aware deep learning for crack inspection of masonry buildings: fewer false alarms on real building
> photographs*, submitted to the Journal of Building Engineering.

Crack networks for masonry are trained on close-ups of walls. Photographs of whole houses also show windows, pipes,
ground and sky, and these networks mark much of it as crack. **Wall-aware training (WAT)** pastes real non-wall regions
(ADE20K) and synthetic pipes into the training crops and adds one output channel that predicts the wall. The network
used at test time is unchanged.

Trained models: [GitHub release v1.0.0](https://github.com/beytullahsarica/MasonryCrackSeg/releases/tag/v1.0.0)

## Installation

```bash
conda create -n masonrycrackseg python=3.10 -y
conda activate masonrycrackseg
pip install torch torchvision          # choose the build for your CUDA version
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.2 and one 16 GB GPU. Pretrained backbones are downloaded on first use.

## Data

The images are not redistributed. Download them into `datasets_raw/`:

| Folder | Dataset | Use | Licence |
|---|---|---|---|
| `datasets_raw/MCrack1300/` | MCrack1300, Roboflow Universe `uni-of-birmingham/masonry`, version 11, COCO export | training | CC BY 4.0 |
| `datasets_raw/UKMasonry2026/` | UK masonry building cracks, doi:10.5281/zenodo.18458458 | test | CC BY 4.0 |
| `datasets_raw/Dais2021/` | Dais et al. 2021, github.com/dimitrisdais/crack_detection_CNN_masonry | test | see source |
| `datasets_raw/ADE20K/ADEChallengeData2016.zip` | ADE20K scene parsing, ade20k.csail.mit.edu | non-wall pastes | non-commercial research |

Prepare the masks and manifests once:

```bash
python tools/prepare_data.py --src datasets_raw --out datasets_prepared --splits_dir splits --workers 8
```

`splits/masonry_grouped_v1.json` is the split of the paper: crops of one photograph stay together, after an exact and
near-duplicate audit.

## Training

WAT on SegFormer-B2 (seed 0; the paper uses seeds 0, 1 and 2):

```bash
python train.py --model segformer --backbone mit_b2 --wall head \
  --epochs 200 --early_stopping 50 --seed 0 --extra_test UKMasonry2026 Dais2021 \
  --experiment mc_grouped_wall_segformer_G1_base_s0
```

Other networks of the paper:

```bash
# UPerNet with ConvNeXt-T
--model upernet --backbone tu-convnext_tiny.fb_in22k_ft_in1k
# DINOv2-S with a light head
--model jacnet --backbone vit_small_patch14_dinov2.lvd142m --model_opts layout=0,jrr=0,unc=0 --lambda_jfp 0 --lambda_jtversky 0
```

`--wall head` is WAT. Leave it out for the plain network; `--wall paste` gives the pastes without the wall output.
The threshold is chosen on the MCrack1300 validation images and used unchanged on every test set. Results are written
to `results/<experiment>/`.

## Evaluation of a trained model

Download a model from the release, unzip it into `results/` and run:

```bash
python train.py --eval_dir results/mc_grouped_wall_segformer_G1_base_s0
```

| File | Network | Training |
|---|---|---|
| `wat_segformer_b2_s0.zip` | SegFormer-B2 | WAT |
| `plain_segformer_b2_s0.zip` | SegFormer-B2 | plain |
| `wat_upernet_convnext_s0.zip` | UPerNet, ConvNeXt-T | WAT |
| `plain_upernet_convnext_s0.zip` | UPerNet, ConvNeXt-T | plain |
| `wat_dinov2s_s0.zip` | DINOv2-S, light head | WAT |
| `plain_dinov2s_s0.zip` | DINOv2-S, light head | plain |

The WAT models were trained with ADE20K images. Use them for non-commercial research only.

## Wall outlines

`wall_outlines/` holds hand-drawn polygons (labelme) of the masonry wall in 20 UK test photographs, listed in
`wall_outlines/PHOTOS.txt`. They measure how many false alarms lie off the wall:

```bash
python tools/explain_wall.py --parts hand
```

## Analyses of the paper

| Script | Result |
|---|---|
| `tools/gain_analysis.py`, `tools/wall_rule.py` | gains, confidence intervals, decision rules |
| `tools/revision_analysis.py` | results per crack, seed-inclusive intervals |
| `tools/two_stage_baseline.py` | masking with a scene parser |
| `tools/explain_wall.py`, `tools/explain.py` | wall map, HiResCAM, wall outlines |
| `tools/published_protocol.py` | comparison under a published protocol |
| `tools/audit_zhou.py`, `tools/diagnose.py` | split audit and label check |
| `tools/make_paper_numbers.py`, `tools/make_extra_figures.py` | tables and figures |

## Licence

Code: MIT. Wall outlines: CC BY 4.0. Trained WAT models: non-commercial research. The datasets keep their own licences.
