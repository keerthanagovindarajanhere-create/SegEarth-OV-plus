#!/usr/bin/env python
"""Qualitative comparison figure: Image | GT | method 1 | method 2 | ...

Run from the SegEarth-OV repo root, e.g.

  python tools/compare_figure.py --dataset openearthmap --num 1 \
      --out figures/oem_compare.png

By default it compares CLIP, MaskCLIP, SCLIP, ClearCLIP, GEM and SegEarth-OV
using configs/baselines/cfg_<dataset>_<m>.py and configs/cfg_<dataset>.py.
Add your own model with  --extra "Ours=configs/prompts/cfg_oem_best.py".
Pick specific images with --images name1.tif name2.tif (file names in the
dataset's image folder); otherwise --num N random images (seed fixed).
Each panel is also saved separately under <out>_panels/ for later editing.
"""
import argparse
import glob
import os
import os.path as osp
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from matplotlib.patches import Patch
from mmengine.config import Config
from mmseg.registry import DATASETS, MODELS

import custom_datasets  # noqa: F401  (registers datasets)
import segearth_segmentor  # noqa: F401  (registers the model)

MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
STD = np.array([0.26862954, 0.26130258, 0.27577711])

DEFAULT_METHODS = [
    ('CLIP', 'configs/baselines/cfg_{ds}_vanilla.py'),
    ('MaskCLIP', 'configs/baselines/cfg_{ds}_maskclip.py'),
    ('SCLIP', 'configs/baselines/cfg_{ds}_sclip.py'),
    ('ClearCLIP', 'configs/baselines/cfg_{ds}_clearclip.py'),
    ('GEM', 'configs/baselines/cfg_{ds}_gem.py'),
    ('SegEarth-OV', 'configs/cfg_{ds}.py'),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True,
                   help='openearthmap | loveda | udd5 | vdd | potsdam | ...')
    p.add_argument('--images', nargs='*', default=None)
    p.add_argument('--num', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--methods', nargs='*', default=None,
                   help='Override the method list: Label=config.py ...')
    p.add_argument('--extra', nargs='*', default=[],
                   help='Extra columns appended at the end: Label=config.py')
    p.add_argument('--long-side', type=int, default=448)
    p.add_argument('--out', required=True)
    return p.parse_args()


def parse_pairs(items):
    pairs = []
    for it in items:
        label, path = it.split('=', 1)
        pairs.append((label, path))
    return pairs


def data_dirs(cfg):
    ds = cfg.test_dataloader.dataset
    root = ds.get('data_root', '') or ''
    return (osp.join(root, ds.data_prefix.img_path),
            osp.join(root, ds.data_prefix.seg_map_path))


def find_by_stem(folder, name):
    stem = osp.splitext(osp.basename(name))[0]
    hits = sorted(glob.glob(osp.join(folder, stem + '.*')))
    return hits[0] if hits else None


def resize_long(img, long_side, interp):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return mmcv.imresize(img, size, interpolation=interp)


def colorize(mask, palette):
    pal = np.asarray(palette, dtype=np.uint8)
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)  # out-of-range -> black
    valid = (mask >= 0) & (mask < len(pal))
    out[valid] = pal[mask[valid]]
    return out


@torch.no_grad()
def predict(model, img_rgb):
    x = (img_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).cuda()
    pred = model.predict(x, data_samples=None)
    return pred.squeeze().cpu().numpy().astype(np.int64)


def main():
    args = parse_args()
    ds = args.dataset
    methods = (parse_pairs(args.methods) if args.methods else
               [(l, p.format(ds=ds)) for l, p in DEFAULT_METHODS])
    methods += parse_pairs(args.extra)
    for label, path in methods:
        if not osp.exists(path):
            raise FileNotFoundError(f'{label}: config not found: {path}')

    ref_cfg = Config.fromfile(methods[-1][1])
    img_dir, ann_dir = data_dirs(ref_cfg)
    meta = DATASETS.get(ref_cfg.dataset_type).METAINFO
    classes, palette = list(meta['classes']), meta['palette']

    if args.images:
        names = args.images
    else:
        all_imgs = sorted(os.listdir(img_dir))
        random.Random(args.seed).shuffle(all_imgs)
        names = all_imgs[:args.num]

    # Load images and ground truth once.
    samples = []
    for n in names:
        img_path = osp.join(img_dir, n) if osp.exists(osp.join(img_dir, n)) \
            else find_by_stem(img_dir, n)
        gt_path = find_by_stem(ann_dir, n)
        if img_path is None or gt_path is None:
            raise FileNotFoundError(f'image or label missing for {n}')
        img = mmcv.imread(img_path, channel_order='rgb')
        img = resize_long(img, args.long_side, 'bilinear')
        gt = mmcv.imread(gt_path, flag='unchanged')
        if gt.ndim == 3:
            raise ValueError(f'{gt_path} is a colour image; expected class indices')
        gt = mmcv.imresize(gt, (img.shape[1], img.shape[0]),
                           interpolation='nearest').astype(np.int64)
        samples.append((osp.basename(img_path), img, gt))

    # Predict with one model at a time to keep GPU memory low.
    preds = {label: [] for label, _ in methods}
    for label, path in methods:
        print(f'running {label} ({path})')
        cfg = Config.fromfile(path)
        model = MODELS.build(cfg.model).cuda().eval()
        for _, img, _ in samples:
            preds[label].append(predict(model, img))
        del model
        torch.cuda.empty_cache()

    cols = ['Image', 'GT'] + [l for l, _ in methods]
    nrow, ncol = len(samples), len(cols)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.2 * nrow + 0.6),
                             squeeze=False)
    panel_dir = osp.splitext(args.out)[0] + '_panels'
    os.makedirs(panel_dir, exist_ok=True)
    os.makedirs(osp.dirname(args.out) or '.', exist_ok=True)

    for r, (name, img, gt) in enumerate(samples):
        stem = osp.splitext(name)[0]
        panels = [img, colorize(gt, palette)] + \
                 [colorize(preds[l][r], palette) for l, _ in methods]
        for c, (title, panel) in enumerate(zip(cols, panels)):
            ax = axes[r][c]
            ax.imshow(panel)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=10)
            mmcv.imwrite(panel[:, :, ::-1],
                         osp.join(panel_dir, f'{stem}_{title}.png'))
        axes[r][0].set_ylabel(stem, fontsize=7)

    handles = [Patch(facecolor=np.array(palette[i]) / 255.0, edgecolor='k',
                     label=classes[i]) for i in range(len(classes))]
    fig.legend(handles=handles, loc='lower center', ncol=min(len(classes), 9),
               fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(args.out, dpi=200)
    print(f'saved {args.out} and panels in {panel_dir}/')


if __name__ == '__main__':
    main()
