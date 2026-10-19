"""APLICALR V1 diagnostic. Run from project root: python diagnostic_unet_v1.py --checkpoint results/<run>/best.pt"""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data.ultrasound_dataset import UltrasoundDataset
from src.train_unet import UNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--samples', type=int, default=100, help='Max val samples for probability diagnostics')
    args = p.parse_args()
    ckpt_path = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    size = (cfg['height'], cfg['width'])
    train = UltrasoundDataset('data/processed/train.csv', root=ROOT, size_hw=size)
    val = UltrasoundDataset('data/processed/val.csv', root=ROOT, size_hw=size)

    # Measure distribution on TRAIN ONLY to avoid choosing class weights from validation.
    positive_pixels = total_pixels = nonempty = 0
    for idx in range(len(train)):
        mask = train[idx]['mask']
        count = int(mask.sum().item())
        positive_pixels += count
        total_pixels += mask.numel()
        nonempty += count > 0
    fraction = positive_pixels / total_pixels
    print(f'TRAIN samples: {len(train)}, nonempty: {nonempty}, empty: {len(train)-nonempty}')
    print(f'TRAIN positive pixels: {positive_pixels} / {total_pixels} = {fraction:.6%}')
    print(f'TRAIN background / positive ratio: {(total_pixels-positive_pixels)/positive_pixels:.1f}' if positive_pixels else 'No positive pixels!')

    model = UNet(cfg['base_channels']).cpu()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    # Take a fixed, balanced sample of validation entries; never train on these.
    positives = [i for i, r in enumerate(val.rows) if r['empty_mask']=='0']
    empties = [i for i, r in enumerate(val.rows) if r['empty_mask']=='1']
    k = max(1, args.samples // 2)
    indices = positives[:k] + empties[:k]
    thresholds = (0.1, 0.2, 0.3, 0.4, 0.5)
    scores = {t: [] for t in thresholds}
    max_probs_positive = []
    mean_probs_positive = []
    max_probs_empty = []
    with torch.inference_mode():
        for idx in indices:
            sample = val[idx]
            probability = model(sample['image'].unsqueeze(0)).sigmoid()[0, 0]
            target = sample['mask'][0].bool()
            mx = probability.max().item()
            if target.any():
                max_probs_positive.append(mx)
                mean_probs_positive.append(probability[target].mean().item())
                for t in thresholds:
                    pred = probability >= t
                    denom = pred.sum().item() + target.sum().item()
                    scores[t].append(2 * (pred & target).sum().item() / denom if denom else 1.0)
            else:
                max_probs_empty.append(mx)
    print(f'VAL inspected: {len(indices)} samples ({len(max_probs_positive)} positive, {len(max_probs_empty)} empty)')
    if max_probs_positive:
        print('Positive masks: median maximum predicted probability:', round(float(np.median(max_probs_positive)), 5))
        print('Positive masks: mean predicted probability inside nerve:', round(float(np.mean(mean_probs_positive)), 5))
        for t in thresholds:
            print(f'Positive-mask Dice at threshold {t:.1f}: {np.mean(scores[t]):.5f}')
    if max_probs_empty:
        print('Empty masks: median maximum predicted probability:', round(float(np.median(max_probs_empty)), 5))
    print('Note: threshold figures are exploratory on a subset of validation; not test scores.')

if __name__ == '__main__':
    main()
