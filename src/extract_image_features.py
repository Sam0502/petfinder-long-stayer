"""EfficientNet-B0 (ImageNet) features for each listing's first photo.

CPU-friendly: batches images through a frozen, eval-mode EfficientNet-B0 and saves the 1280-d
penultimate features to an .npz keyed by PetID. No fine-tuning (as in the starter analysis).

Usage:
    python src/extract_image_features.py [--split train] [--workers 12] [--batch 64]
Outputs:
    data/adoption/{split}_image_features.npz  -> ids (str array), X (float32 [n, 1280])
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
ADOPT = os.path.join(ROOT, 'data', 'adoption')

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_image(path):
    try:
        with Image.open(path) as im:
            return TRANSFORM(im.convert('RGB'))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='train', choices=['train', 'test'])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='only first N listings (debug)')
    args = ap.parse_args()

    torch.set_num_threads(args.workers)
    meta = pd.read_csv(os.path.join(ADOPT, f'{args.split}.csv'), usecols=['PetID', 'PhotoAmt'])
    if args.limit:
        meta = meta.head(args.limit)
    img_dir = os.path.join(ADOPT, f'{args.split}_images')
    if not os.path.isdir(img_dir):  # older kaggle mounts keep images one level up
        alt = os.path.join(ROOT, 'data', 'raw', f'petfinder-adoption-prediction', f'{args.split}_images')
        img_dir = alt if os.path.isdir(alt) else img_dir
    print('images:', img_dir, os.path.isdir(img_dir), '| listings:', len(meta))

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights).eval()
    model.classifier = torch.nn.Identity()  # return the 1280-d pooled embedding, not 1000-d logits
    for p in model.parameters():
        p.requires_grad_(False)

    ids, feats = [], []
    batch_imgs, batch_ids = [], []
    t0 = time.time()
    missing = 0

    def flush():
        nonlocal batch_imgs, batch_ids
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs)
        with torch.inference_mode():
            out = model(x).numpy().astype(np.float32)
        feats.append(out)
        ids.extend(batch_ids)
        batch_imgs, batch_ids = [], []

    for k, (pet_id, n_photos) in enumerate(meta.itertuples(index=False)):
        if n_photos == 0:
            continue
        # prefer the -1 photo; fall back to any photo if the first is missing
        t = None
        for suffix in range(1, int(n_photos) + 1):
            path = os.path.join(img_dir, f'{pet_id}-{suffix}.jpg')
            if os.path.exists(path):
                t = load_image(path)
                if t is not None or suffix > 2:
                    break
        if t is None:
            missing += 1
            continue
        batch_imgs.append(t)
        batch_ids.append(pet_id)
        if len(batch_imgs) >= args.batch:
            flush()
        if (k + 1) % 2000 == 0:
            rate = (k + 1) / max(time.time() - t0, 1e-6)
            print(f'{k + 1}/{len(meta)} listings, {rate:.1f}/s, {time.time() - t0:.0f}s', flush=True)
    flush()

    X = np.concatenate(feats) if feats else np.zeros((0, 1280), np.float32)
    out_path = os.path.join(ADOPT, f'{args.split}_image_features.npz')
    np.savez_compressed(out_path, ids=np.array(ids), X=X)
    print(f'saved {out_path}: X {X.shape}, missing {missing}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
