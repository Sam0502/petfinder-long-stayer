"""EfficientNet-B0 (ImageNet) features for the Pawpularity photos.

Uses the same frozen backbone and preprocessing as the adoption first-photo extractor, so the
two image analyses share one feature definition.

Usage:
    python src/extract_paw_features.py [--batch 64] [--workers 12]
Outputs:
    data/pawpularity/train_image_features.npz  -> ids (str array), X (float32 [n, 1280])
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAW = os.path.join(ROOT, 'data', 'pawpularity')

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.workers)
    meta = pd.read_csv(os.path.join(PAW, 'train.csv'), usecols=['Id'])
    if args.limit:
        meta = meta.head(args.limit)
    img_dir = os.path.join(PAW, 'train')
    print('images:', img_dir, os.path.isdir(img_dir), '| photos:', len(meta))

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).eval()
    model.classifier = torch.nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)

    ids, feats, batch_imgs, batch_ids = [], [], [], []
    t0 = time.time()
    missing = 0

    def flush():
        nonlocal batch_imgs, batch_ids
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs)
        with torch.inference_mode():
            feats.append(model(x).numpy().astype(np.float32))
        ids.extend(batch_ids)
        batch_imgs, batch_ids = [], []

    for k, photo_id in enumerate(meta.Id):
        path = os.path.join(img_dir, f'{photo_id}.jpg')
        try:
            with Image.open(path) as im:
                t = TRANSFORM(im.convert('RGB'))
        except Exception:
            missing += 1
            continue
        batch_imgs.append(t)
        batch_ids.append(photo_id)
        if len(batch_imgs) >= args.batch:
            flush()
        if (k + 1) % 2000 == 0:
            print(f'{k + 1}/{len(meta)}, {(k + 1) / (time.time() - t0):.1f}/s, {time.time() - t0:.0f}s', flush=True)
    flush()

    X = np.concatenate(feats) if feats else np.zeros((0, 1280), np.float32)
    out_path = os.path.join(PAW, 'train_image_features.npz')
    np.savez_compressed(out_path, ids=np.array(ids), X=X)
    print(f'saved {out_path}: X {X.shape}, missing {missing}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
