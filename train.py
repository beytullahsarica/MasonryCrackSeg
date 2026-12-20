import argparse
import gc
import json
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.multiprocessing
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
torch.multiprocessing.set_sharing_strategy('file_system')

from data import build_datasets, build_test_dataset, worker_init_fn
from losses import CrackLoss, JACLoss
from models import get_model, normalize_name
from utils import (CrackInference, CrackTrainer, FigureGenerator, ResultsReporter,
                   TrainLogger, load_checkpoint, model_complexity)

EVAL_KEYS = ('eval_only', 'eval_dir', 'eval_checkpoint', 'tta', 'use_cc_filter', 'cc_min_size', 'tol', 'save_figs',
             'no_save_probs', 'limit_batches', 'num_workers', 'data_root', 'complexity_size', 'tile', 'overlap',
             'extra_test', 'no_extra_tta_eval')


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group('data')
    g.add_argument('--train_sets', nargs='+', default=['MCrack1300'],
                   choices=['MCrack1300', 'Dais2021'], help='train + val come from these datasets')
    g.add_argument('--test_set', default=None, help='default: the first train set')
    g.add_argument('--extra_test', nargs='*', default=[], help='cross-dataset tests, e.g. UKMasonry2026 Dais2021')
    g.add_argument('--data_root', default=os.path.join(PROJECT_ROOT, 'datasets_prepared'))
    g.add_argument('--split_file', default=os.path.join(PROJECT_ROOT, 'splits', 'masonry_grouped_v1.json'),
                   help='REQUIRED to exist; grouped (leak-free) by default')
    g.add_argument('--img_size', type=int, default=512, help='training crop size (multiple of 32)')
    g.add_argument('--num_workers', type=int, default=8)
    g.add_argument('--scale_aug', action='store_true', help='wide zoom range + mosaics (data/wild_aug.py)')
    g.add_argument('--distractors', action='store_true', help='synthetic non-wall objects (data/wild_aug.py)')
    g.add_argument('--wall', default='none', choices=['none', 'paste', 'head', 'gate'],
                   help='wall-aware training: paste = non-wall pastes only (G0), head = pastes + wall output (G1 = WAT, the '
                        'method of the paper), gate = + crack x wall gate (G2, ablation)')
    g.add_argument('--ade_zip', default=os.path.join(PROJECT_ROOT, 'datasets_raw', 'ADE20K', 'ADEChallengeData2016.zip'),
                   help='ADE20K challenge zip, source of the real non-wall regions (--wall != none)')
    g = p.add_argument_group('model')
    g.add_argument('--model', default='unet')
    g.add_argument('--backbone', default='resnet34')
    g.add_argument('--no_pretrained', action='store_true')
    g.add_argument('--model_opts', default='', help='JACNet switches for ablations, e.g. "layout=1,jrr=0,unc=1"')
    g = p.add_argument_group('loss (generic base; masonry terms come with the proposed model)')
    g.add_argument('--focal_alpha', type=float, default=0.5)
    g.add_argument('--focal_gamma', type=float, default=2.0)
    g.add_argument('--boundary_weight', type=float, default=1.0)
    g.add_argument('--lambda_cldice', type=float, default=0.3)
    g.add_argument('--lambda_side', type=float, default=0.4)
    g.add_argument('--lambda_edge', type=float, default=0.2)
    g.add_argument('--lambda_layout', type=float, default=0.5, help='JACNet: layout cross-entropy')
    g.add_argument('--lambda_jfp', type=float, default=0.5, help='JACNet: crack prob. on intact mortar joints')
    g.add_argument('--lambda_jtversky', type=float, default=0.5, help='JACNet: Tversky inside the joint band')
    g.add_argument('--lambda_unc', type=float, default=0.5, help='JACNet: heteroscedastic crack loss')
    g.add_argument('--lambda_wall', type=float, default=0.5, help='wall model: BCE + Dice of the wall map (losses/wall_loss.py)')
    g.add_argument('--lambda_out', type=float, default=0.0, help='wall model: raw crack prob. off the wall (ablation only)')
    g = p.add_argument_group('training')
    g.add_argument('--epochs', type=int, default=100)
    g.add_argument('--batch_size', type=int, default=8)
    g.add_argument('--lr', type=float, default=1e-4)
    g.add_argument('--enc_lr_mult', type=float, default=0.1)
    g.add_argument('--weight_decay', type=float, default=1e-4)
    g.add_argument('--warmup_epochs', type=int, default=3)
    g.add_argument('--min_lr_ratio', type=float, default=0.01)
    g.add_argument('--no_ema', action='store_true')
    g.add_argument('--ema_decay', type=float, default=0.999)
    g.add_argument('--use_cutmix', action='store_true')
    g.add_argument('--cutmix_alpha', type=float, default=1.0)
    g.add_argument('--cutmix_prob', type=float, default=0.5)
    g.add_argument('--grad_accum_steps', type=int, default=1)
    g.add_argument('--early_stopping', type=int, default=0)
    g.add_argument('--val_every', type=int, default=1)
    g.add_argument('--amp', default='auto', choices=['auto', 'bf16', 'fp16', 'none'])
    g.add_argument('--seed', type=int, default=0)
    g = p.add_argument_group('evaluation')
    g.add_argument('--tta', default='none', choices=['none', 'flip', 'd4'])
    g.add_argument('--use_cc_filter', action='store_true')
    g.add_argument('--no_extra_tta_eval', action='store_true', help='skip the extra flip / d4 + CC tests')
    g.add_argument('--cc_min_size', type=int, default=20)
    g.add_argument('--tol', type=int, default=2, help='pixel tolerance for the tolerant P/R/F1 (0 = off)')
    g.add_argument('--tile', type=int, default=1024, help='sliding-window tile for large images (0 = whole image)')
    g.add_argument('--overlap', type=float, default=0.25)
    g.add_argument('--save_figs', type=int, default=12, help='per-image figure strips (small images only)')
    g.add_argument('--no_save_probs', action='store_true', help='do not write probs<suffix>.npz')
    g.add_argument('--complexity_size', type=int, default=512)
    g = p.add_argument_group('run')
    g.add_argument('--save_dir', default=os.path.join(PROJECT_ROOT, 'results'))
    g.add_argument('--experiment', default=None)
    g.add_argument('--tag', default='base')
    g.add_argument('--eval_only', action='store_true')
    g.add_argument('--eval_dir', default=None)
    g.add_argument('--eval_checkpoint', default=None)
    g.add_argument('--resume', default=None)
    g.add_argument('--auto_resume', action='store_true')
    g.add_argument('--keep_last', action='store_true',
                   help='keep last_checkpoint.pth (391 MB for U-Net) after a finished run; default: deleted, best_model.pth kept')
    g.add_argument('--limit_batches', type=int, default=0, help='debug: cap train/val/test batches')
    a = p.parse_args()
    if a.wall != 'none' and (a.use_cutmix or a.scale_aug or a.distractors):
        p.error('--wall is not combined with --use_cutmix / --scale_aug / --distractors')
    if a.wall == 'none' and (a.lambda_out > 0):
        p.error('--lambda_out needs --wall head or gate')
    a.test_set = a.test_set or a.train_sets[0]
    a.eval_size = 0
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def protocol(a):
    return os.path.splitext(os.path.basename(a.split_file))[0]


def experiment_name(a):
    if a.experiment:
        return a.experiment
    ts = '+'.join(a.train_sets)
    return (f'{ts}_{protocol(a)}_{normalize_name(a.model)}_{a.backbone.replace("-", "").replace("_", "")}'
            f'_{a.img_size}_{a.tag}_s{a.seed}')


def run_test(inf, loader, thr, save_dir, suffix, a, extra, fig=None):
    res = inf.evaluate(loader, thr, save_dir, suffix=suffix, fig_gen=fig, save_figs=a.save_figs if fig else 0,
                       save_probs=not a.no_save_probs, limit=a.limit_batches)
    res.update(extra)
    with open(os.path.join(save_dir, f'test_results{suffix}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    return res


def main():
    t_start, dt_start = time.time(), datetime.now()
    a = get_args()
    if a.eval_dir:
        with open(os.path.join(a.eval_dir, 'config.json')) as f:
            cfg = json.load(f)['args']
        for k, v in cfg.items():
            if k not in EVAL_KEYS:
                setattr(a, k, v)
        a.eval_only = True
    set_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    exp = experiment_name(a)
    save_dir = a.eval_dir or os.path.join(a.save_dir, exp)
    os.makedirs(save_dir, exist_ok=True)
    print(f"{'=' * 70}\nSTART TIME: {dt_start:%Y-%m-%d %H:%M:%S}\n{'=' * 70}")
    print(f"Experiment: {exp}\nTrain={'+'.join(a.train_sets)} Test={a.test_set} Extra={a.extra_test} "
          f"Split={a.split_file}\nModel={a.model} Backbone={a.backbone} Device={device} Crop={a.img_size} "
          f"BS={a.batch_size}x{a.grad_accum_steps} Epochs={a.epochs} LR={a.lr} Seed={a.seed}")
    print(f"EMA={not a.no_ema} CutMix={a.use_cutmix} AMP={a.amp} TTA={a.tta} Tile={a.tile}\n"
          f"Results -> {save_dir}\n{'=' * 70}")

    train_ds, val_ds, test_ds, split_info = build_datasets(a.train_sets, a.test_set, a.data_root, a.split_file,
                                                           a.img_size, a.scale_aug, a.distractors,
                                                           ade_zip=a.ade_zip if a.wall != 'none' and not a.eval_only else None)
    extra_ds = {ds: build_test_dataset(ds, a.train_sets, a.data_root, a.split_file) for ds in a.extra_test
                if ds != a.test_set}
    if not a.eval_only:
        info = {k: v for k, v in split_info.items() if k != 'test_groups'}
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            json.dump({'args': vars(a), 'experiment': exp, 'split': info, 'started': f'{dt_start:%Y-%m-%d %H:%M:%S}'},
                      f, indent=2)
        with open(os.path.join(save_dir, 'test_groups.json'), 'w') as f:
            json.dump(split_info['test_groups'], f)

    mopts = {k: bool(int(v)) for k, v in (kv.split('=') for kv in a.model_opts.split(',') if kv)}
    model = get_model(a.model, backbone=a.backbone, pretrained=not a.no_pretrained, **mopts)
    if a.wall in ('head', 'gate'):
        from models.wallgate import WallGateNet
        model = WallGateNet(model, a.wall)
    nw = a.num_workers
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=nw, pin_memory=True,
                              drop_last=True, worker_init_fn=worker_init_fn, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(nw, 4))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=min(nw, 4))

    if not a.eval_only:
        ckw = dict(focal_alpha=a.focal_alpha, focal_gamma=a.focal_gamma, boundary_weight=a.boundary_weight,
                   lambda_cldice=a.lambda_cldice, lambda_side=a.lambda_side, lambda_edge=a.lambda_edge)
        if normalize_name(a.model) == 'jacnet':
            criterion = JACLoss(lambda_layout=a.lambda_layout, lambda_jfp=a.lambda_jfp,
                                lambda_jtversky=a.lambda_jtversky, lambda_unc=a.lambda_unc, **ckw)
        else:
            criterion = CrackLoss(**ckw)
        if a.wall in ('head', 'gate'):
            from losses.wall_loss import WallLoss
            criterion = WallLoss(criterion, a.lambda_wall, a.lambda_out)
        trainer = CrackTrainer(
            model, train_loader, val_loader, criterion, device=device, save_dir=save_dir, experiment_name=exp,
            lr=a.lr, enc_lr_mult=a.enc_lr_mult, weight_decay=a.weight_decay, epochs=a.epochs,
            warmup_epochs=a.warmup_epochs, min_lr_ratio=a.min_lr_ratio, use_ema=not a.no_ema,
            ema_decay=a.ema_decay, use_cutmix=a.use_cutmix, cutmix_alpha=a.cutmix_alpha, cutmix_prob=a.cutmix_prob,
            grad_accum_steps=a.grad_accum_steps, early_stopping_patience=a.early_stopping, val_every=a.val_every,
            amp=a.amp, limit_batches=a.limit_batches)
        last = os.path.join(save_dir, 'last_checkpoint.pth')
        if a.resume:
            trainer.resume(a.resume)
        elif a.auto_resume and os.path.exists(last):
            trainer.resume(last)
        logger = trainer.train()
        peak_train = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else 0.0
        first = trainer.mem_first_peak_gb
        extra = f' (first {trainer.mem_warmup_batches} batches incl. cuDNN search: {first:.2f} GB)' if first else ''
        print(f'[MEM] peak GPU memory, training: {peak_train:.2f} GB, steady state after warm-up{extra}')
        fg = FigureGenerator(save_dir)
        fg.plot_training_curves(logger)
        fg.plot_validation_metrics(logger)
        del trainer
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    else:
        logger = TrainLogger.load(save_dir, exp)

    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    print(f"\n{'=' * 60}\nTEST EVALUATION\n{'=' * 60}")
    ckpt_path = a.eval_checkpoint or os.path.join(save_dir, 'best_model.pth')
    if not os.path.isfile(ckpt_path):
        sys.exit(f'FAILED: no checkpoint {ckpt_path}')
    ckpt = load_checkpoint(ckpt_path)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"[EVAL] {ckpt_path} (epoch {ckpt.get('epoch', -1) + 1}, ema={ckpt.get('is_ema', False)})")
    meta = {'best_epoch': ckpt.get('epoch', -1) + 1, 'experiment': exp, 'train_sets': a.train_sets,
            'model': a.model, 'backbone': a.backbone, 'seed': a.seed, 'protocol': protocol(a)}
    base = f'_tta-{a.tta}' if a.tta != 'none' else ''
    base += '_cc' if a.use_cc_filter else ''
    inf = CrackInference(model, device, tta=a.tta, use_cc_filter=a.use_cc_filter, cc_min_size=a.cc_min_size,
                         tol=a.tol, tile=a.tile, overlap=a.overlap)
    thr, val_summary = inf.find_threshold(val_loader, limit=a.limit_batches)
    fig = FigureGenerator(save_dir) if a.save_figs != 0 else None
    results = run_test(inf, test_loader, thr, save_dir, base, a,
                       dict(meta, val_ods=val_summary['ods'], test_set=a.test_set), fig)
    summary = [f"{a.test_set} F1 = {results['f1']:.4f}"]
    for ds, dset in extra_ds.items():
        print(f"\n{'=' * 60}\nCROSS-DATASET TEST: {ds} (threshold from {'+'.join(a.train_sets)} val)\n{'=' * 60}")
        loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=min(nw, 4))
        r = run_test(inf, loader, thr, save_dir, f'{base}_on-{ds}', a, dict(meta, val_ods=val_summary['ods'],
                                                                             test_set=ds), fig)
        summary.append(f"{ds} F1 = {r['f1']:.4f}")

    if not a.no_extra_tta_eval and a.tta == 'none' and not a.use_cc_filter and not a.eval_dir:
        for tta_mode in ('flip', 'd4'):
            print(f"\n{'=' * 60}\nEXTRA TEST: {tta_mode} TTA + CC filter\n{'=' * 60}")
            inf2 = CrackInference(model, device, tta=tta_mode, use_cc_filter=True, cc_min_size=a.cc_min_size,
                                  tol=a.tol, tile=a.tile, overlap=a.overlap)
            thr2, val2 = inf2.find_threshold(val_loader, limit=a.limit_batches)
            r2 = run_test(inf2, test_loader, thr2, save_dir, f'_tta-{tta_mode}_cc', a,
                          dict(meta, val_ods=val2['ods'], test_set=a.test_set))
            summary.append(f"{a.test_set} {tta_mode}+CC F1 = {r2['f1']:.4f}")
    print('\n[SUMMARY] ' + ' | '.join(summary))
    if device == 'cuda':
        print(f'[MEM] peak GPU memory, testing (incl. sliding window): {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')

    complexity = model_complexity(model, device, a.complexity_size)
    with open(os.path.join(save_dir, 'complexity.json'), 'w') as f:
        json.dump(complexity, f, indent=2)
    ResultsReporter(save_dir).generate(exp, a, logger, results, complexity, base)

    last = os.path.join(save_dir, 'last_checkpoint.pth')
    if not a.keep_last and os.path.isfile(last) and os.path.isfile(os.path.join(save_dir, 'best_model.pth')):
        os.remove(last)
        print(f'[CLEAN] removed {last} (best_model.pth kept; --keep_last to keep it)')
    sec = int(time.time() - t_start)
    print(f"\nALL DONE! Results -> {save_dir}\nSTART : {dt_start:%Y-%m-%d %H:%M:%S}\n"
          f"END   : {datetime.now():%Y-%m-%d %H:%M:%S}\nTOTAL : {sec // 3600}h {sec % 3600 // 60}m {sec % 60}s")


if __name__ == '__main__':
    main()
