"""Generate the self-contained Kaggle notebook from a list of cells."""
import json
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'petfinder-long-stay-model.ipynb')

cells = []


def md(text):
    cells.append(('md', text.strip('\n')))


def code(text):
    cells.append(('code', text.strip('\n')))


md(r'''
# PetFinder.my — AI Fur Good: an honest long-stay model for fundraising

**What this notebook is for.** A fundraising product for shelters and rescuers needs to answer one
question well: *which pets are most likely to still be waiting after 100 days?* That score decides
where a donor's money goes and which listing a rescuer should fix first.

This notebook builds that model on the two public PetFinder starter datasets and measures, honestly,
what each extra data source adds. It is the modelling half of the product; the app consumes the
artifacts saved at the end.

**What is new compared with the starter EDA notebook**

1. Every extra source is measured on the **same rescuer-grouped folds**, and every transformer that
   learns from data (TF-IDF/SVD, image PCA) is fit **inside the training folds only** — no leakage.
2. Ablation across all four extra sources: description sentiment, first-photo Vision labels/colours,
   description TF-IDF, and first-photo EfficientNet-B0 embeddings.
3. Calibration and error slices (who the score is weak for), so the product can show it as a hint
   with reasons rather than an automatic decision.
4. Cost and latency of the final model, and a deployable bundle with per-listing reason codes.
5. A check of whether the photo itself (not the 12 Pawpularity flags) predicts attention.
6. A deeper error/slice analysis (section 7) and a reproducible harness for improving the grouped
   AUC — feature pruning, engineered features, rescuer profiles, image/text variants, tuning and
   model-family tests (section 8).

**How to run on Kaggle**

* Add the competition data (the `petfinder-ai-fur-good` dataset with `petfinder-adoption-prediction/`
  and `petfinder-pawpularity-score/`).
* Turn **Internet on** in the notebook settings so the pretrained EfficientNet-B0 weights can be
  downloaded (one 20 MB file). Without it, set `USE_IMAGES = False` in the setup cell and everything
  else still runs.
* A GPU speeds up photo embedding (~1–2 min instead of ~8 min); CPU is fine.

Caches are written to `/kaggle/working`, so re-running is fast.
''')

code(r'''
import glob, json, os, time, warnings
from datetime import datetime, timezone

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold

pd.set_option('display.width', 140)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold', 'figure.figsize': (9, 4)})

# ---------------------------------------------------------------- configuration
IS_KAGGLE = os.path.isdir('/kaggle/input')
WORK = '/kaggle/working' if IS_KAGGLE else os.path.abspath('.')
os.makedirs(WORK, exist_ok=True)

SEED = 42
N_FOLDS = 5
USE_IMAGES = True        # photo embeddings; needs Internet for the pretrained weights
N_IMAGE_PCS = 32
N_TEXT_SVDS = 20
RECOMPUTE = False        # True re-parses JSON / re-extracts photos even when caches exist

# ---------------------------------------------------------------- data discovery
ROOTS = sorted(glob.glob('/kaggle/input/*') + glob.glob('/kaggle/input/*/*')) if IS_KAGGLE else [os.path.abspath('.')]

def find(rel, local=None):
    """Locate a competition file on Kaggle, falling back to the local project layout."""
    for root in ROOTS:
        path = os.path.join(root, rel)
        if os.path.exists(path):
            return path
    if local and os.path.exists(local):
        return local
    return None

A_TRAIN = find('petfinder-adoption-prediction/train/train.csv', 'data/adoption/train.csv')
A_TEST = find('petfinder-adoption-prediction/test/test.csv', 'data/adoption/test.csv')
PAW = find('petfinder-pawpularity-score/train.csv', 'data/pawpularity/train.csv')
assert A_TRAIN, 'Could not find the adoption train.csv — attach the competition dataset.'

_train_dir = os.path.dirname(os.path.abspath(A_TRAIN))
ADOPTION_DIR = os.path.dirname(_train_dir) if os.path.basename(_train_dir) in ('train', 'test') else _train_dir
PAW_DIR = os.path.dirname(PAW) if PAW else None
print('working dir  :', WORK)
print('adoption dir :', ADOPTION_DIR)
print('pawpularity  :', PAW_DIR)
try:
    import torch
    if torch.cuda.is_available():
        print(f'compute      : {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()} '
              f'(torch {torch.__version__}, CUDA {torch.version.cuda})')
        print('               photo embedding (Sections 2.2, 6, 8.6) uses GPU 0; LightGBM, XGBoost,')
        print('               TF-IDF/SVD and PCA are CPU-only, so idle GPU elsewhere is expected.')
    else:
        print(f'compute      : CPU only (torch {torch.__version__})')
except Exception:
    print('compute      : CPU only (torch not installed)')
''')

md(r'''
## 1. Data audit

One row per listing. `AdoptionSpeed` 0–3 means adopted within the same day, a week, a month or three
months; **4 means still not adopted after 100 days** — the long-stay label this notebook predicts.

The competition split was made **by rescuer**: no rescuer in the test set appears in training. That
is also how a new shelter joining the platform would look, so validation must group by `RescuerID`.
''')

code(r'''
train = pd.read_csv(A_TRAIN)
test = pd.read_csv(A_TEST) if A_TEST else None
train['long_stay'] = (train.AdoptionSpeed == 4).astype(int)
y = train.long_stay.values
desc = train.Description.fillna('').str.lower()
texts = desc.values

speed_names = {0: 'same day', 1: '1-7 days', 2: '8-30 days', 3: '31-90 days', 4: 'not adopted in 100 days'}
audit = pd.DataFrame({
    'check': ['listings (train)', 'listings (test)', 'duplicate PetIDs', 'missing names', 'missing descriptions',
              'rescuers (train)', 'test rescuers also in train', 'Pawpularity photos'],
    'value': [f'{len(train):,}', f'{len(test):,}' if test is not None else '-',
              f'{train.PetID.duplicated().sum():,}', f'{train.Name.isna().sum():,}',
              f'{train.Description.isna().sum():,}', f'{train.RescuerID.nunique():,}',
              f'{test.RescuerID.isin(train.RescuerID).mean():.0%}' if test is not None else '-',
              f'{len(pd.read_csv(PAW)):,}' if PAW else '-'],
})
display(audit.style.hide(axis='index'))

dist = train.AdoptionSpeed.value_counts(normalize=True).sort_index().mul(100).round(1)
display(pd.DataFrame({'AdoptionSpeed': dist.index, 'meaning': dist.index.map(speed_names),
                      'share of listings (%)': dist.values})
        .style.hide(axis='index').format({'share of listings (%)': '{:.1f}'}))
print(f'long-stay rate: {y.mean():.1%}  ({y.sum():,} of {len(y):,} listings)')
''')

md(r'''
**Who waits longest.** A compact view of the groups the model has to separate. Pets from one-off
rescuers, young adults and listings with no photos wait far longer than the average — these are the
animals a sponsorship feature should prioritise.
''')

code(r'''
rescuer_counts = train.RescuerID.value_counts()
groups = {
    'age 0-3 months': train.Age <= 3,
    'age 4-6 months': train.Age.between(4, 6),
    'age 7-12 months': train.Age.between(7, 12),
    'age 1-3 years': train.Age.between(13, 36),
    'age 3+ years': train.Age > 36,
    'no photos': train.PhotoAmt == 0,
    '1-3 photos': train.PhotoAmt.between(1, 3),
    '4+ photos': train.PhotoAmt >= 4,
    'rescuer: 1 listing': train.RescuerID.map(rescuer_counts) == 1,
    'rescuer: 2-20 listings': train.RescuerID.map(rescuer_counts).between(2, 20),
    'rescuer: 20+ listings': train.RescuerID.map(rescuer_counts) > 20,
    'dogs': train.Type == 1,
    'cats': train.Type == 2,
    'free to adopt': train.Fee == 0,
    'adoption fee paid': train.Fee > 0,
}
tbl = pd.DataFrame([(name, int(m.sum()), round(y[m].mean() * 100, 1)) for name, m in groups.items()],
                   columns=['group', 'listings', 'long-stay (%)'])
display(tbl.style.hide(axis='index').format({'listings': '{:,}', 'long-stay (%)': '{:.1f}'}))
''')

md(r'''
## 2. Features

* **Listing fields** — species, age, breed, gender, size, fur, health/care flags, fee, quantity,
  state, photo/video counts, colours, has-name, description length, spay/vet mentions.
* **Rescuer size** — how many listings the rescuer has in this snapshot. It is the strongest single
  feature: organised shelters get pets adopted, one-off rescuers struggle. A live system would count
  the rescuer's listings so far.
* **Description sentiment** — Google NLP document/sentence sentiment and entity counts.
* **First-photo Vision labels** — label count/scores, dog/cat labels, dominant colours, crop hints.
* **Description TF-IDF** — 20 SVD components of word 1–2-grams, fit inside each fold.
* **First-photo image embedding** — 1280-d EfficientNet-B0 (ImageNet) features, reduced to 32 PCs
  inside each fold. No fine-tuning: this is the cheapest possible photo signal.

Folds: rescuers are sorted, permuted with a fixed seed and split into five groups, so all of a
rescuer's listings sit in one fold — the same construction as the original test split.
''')

code(r'''
def build_base(df, rescuer_counts, text):
    """The starter notebook's listing features, reusable for train or new listings."""
    return pd.DataFrame({
        'dog': (df.Type == 1).astype(int), 'age_months': df.Age, 'mixed_breed': (df.Breed1 == 307).astype(int),
        'two_breeds': (df.Breed2 > 0).astype(int), 'gender': df.Gender, 'maturity_size': df.MaturitySize,
        'fur_length': df.FurLength, 'vaccinated': df.Vaccinated, 'dewormed': df.Dewormed,
        'sterilized': df.Sterilized, 'health': df.Health, 'quantity': df.Quantity, 'fee': df.Fee,
        'state': df.State.astype('category'), 'photos': df.PhotoAmt, 'videos': df.VideoAmt,
        'n_colors': (df[['Color1', 'Color2', 'Color3']] > 0).sum(axis=1),
        'has_name': df.Name.notna().astype(int), 'desc_words': text.str.split().str.len(),
        'rescuer_listings': df.RescuerID.map(rescuer_counts),
        'mentions_spay_neuter': text.str.contains(r'neuter|spay|steril').astype(int),
        'mentions_vet': text.str.contains(r'\bvet|medical|treatment').astype(int),
    })

def rescuer_folds(df, n_folds=N_FOLDS, seed=SEED):
    """Group folds by rescuer: every listing of a rescuer lands in exactly one fold."""
    rescuers = np.sort(df.RescuerID.unique())
    fold_of = pd.Series(np.random.RandomState(seed).permutation(len(rescuers)) % n_folds, index=rescuers)
    g = df.RescuerID.map(fold_of).values
    return [(np.where(g != f)[0], np.where(g == f)[0]) for f in range(n_folds)]

base = build_base(train, rescuer_counts, desc)
folds = rescuer_folds(train)
print('listings per fold :', np.bincount([len(j) for _, j in folds]).tolist())
print('long-stay per fold:', [f'{y[j].mean():.0%}' for _, j in folds])
base.head(3)
''')

md(r'''
### 2.1 Sentiment and Vision JSON features

The competition folder holds one Google NLP sentiment file per listing (96% coverage) and one Google
Vision metadata file per photo (98% of listings have the first photo's). On Kaggle's read-only input
mount, per-listing `exists()`/`glob()` calls are very slow (20+ minutes serially), so this cell scans
each directory once and parses files in a thread pool. The result is cached to CSV; later runs load
the cache instantly.
''')

code(r'''
JSON_CACHE = os.path.join(WORK, 'train_json_features.csv')
SENT_DIR = os.path.join(ADOPTION_DIR, 'train_sentiment')
META_DIR = os.path.join(ADOPTION_DIR, 'train_metadata')

def sentiment_features(path):
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return None
    doc = d.get('documentSentiment') or {}
    sents = d.get('sentences') or []
    ents = d.get('entities') or []
    scores = [((s.get('sentiment') or {}).get('score', 0.0)) for s in sents]
    mags = [((s.get('sentiment') or {}).get('magnitude', 0.0)) for s in sents]
    return {
        'sent_has_sentiment': 1,
        'sent_doc_score': doc.get('score', 0.0),
        'sent_doc_magnitude': doc.get('magnitude', 0.0),
        'sent_n_sentences': len(sents),
        'sent_min_sentence_score': min(scores) if scores else np.nan,
        'sent_mean_sentence_score': float(np.mean(scores)) if scores else np.nan,
        'sent_max_sentence_score': max(scores) if scores else np.nan,
        'sent_mean_sentence_magnitude': float(np.mean(mags)) if mags else np.nan,
        'sent_n_entities': len(ents),
        'sent_mean_entity_salience': float(np.mean([(e.get('salience') or 0.0) for e in ents])) if ents else 0.0,
        'sent_n_entity_types': len({e.get('type') for e in ents if e.get('type')}),
        'sent_is_english': int(str(d.get('language') or '').lower() == 'en'),
    }

def _colour_stats(colors):
    if not colors:
        return [np.nan] * 8
    acc, tot = np.zeros(3), 0.0
    for c in colors:
        rgb = c.get('color') or {}
        w = float(c.get('score') or 0.0)
        acc += w * np.array([rgb.get('red', 0.0), rgb.get('green', 0.0), rgb.get('blue', 0.0)])
        tot += w
    mean_rgb = acc / tot if tot > 0 else np.array([np.nan] * 3)
    top = max(colors, key=lambda c: c.get('score') or 0.0)
    rgb = top.get('color') or {}
    dom = np.array([rgb.get('red', 0.0), rgb.get('green', 0.0), rgb.get('blue', 0.0)])
    return [mean_rgb[0], mean_rgb[1], mean_rgb[2], dom[0], dom[1], dom[2],
            float(top.get('score') or 0.0), float(top.get('pixelFraction') or 0.0)]

def metadata_features(path):
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return None
    labels = d.get('labelAnnotations') or []
    scores = [float(l.get('score') or 0.0) for l in labels]
    text = ' '.join(str(l.get('description') or '').lower() for l in labels)
    colors = (d.get('imagePropertiesAnnotation') or {}).get('dominantColors', {}).get('colors') or []
    r, g, b, dr, dg, db, dscore, dfrac = _colour_stats(colors)
    hints = (d.get('cropHintsAnnotation') or {}).get('cropHints') or []
    out = {
        'meta_has_metadata': 1, 'meta_n_labels': len(labels),
        'meta_sum_label_score': float(np.sum(scores)), 'meta_max_label_score': max(scores) if scores else np.nan,
        'meta_n_labels_hi': int(sum(1 for s in scores if s >= 0.9)),
        'meta_has_dog_label': int('dog' in text), 'meta_has_cat_label': int('cat' in text),
        'meta_n_colors': len(colors), 'meta_color_red': r, 'meta_color_green': g, 'meta_color_blue': b,
        'meta_color_brightness': (r + g + b) / 3 if not np.isnan(r) else np.nan,
        'meta_dom_red': dr, 'meta_dom_green': dg, 'meta_dom_blue': db,
        'meta_dom_color_score': dscore, 'meta_dom_pixel_fraction': dfrac,
        'meta_n_crop_hints': len(hints),
        'meta_crop_confidence': max((float(h.get('confidence') or 0.0) for h in hints), default=np.nan),
        'meta_crop_importance': max((float(h.get('importanceFraction') or 0.0) for h in hints), default=np.nan),
    }
    if hints:
        verts = hints[0].get('boundingPoly', {}).get('vertices') or []
        xs, ys = [v.get('x', 0) for v in verts], [v.get('y', 0) for v in verts]
        out['meta_crop_width'], out['meta_crop_height'] = max(xs) - min(xs), max(ys) - min(ys)
        out['meta_crop_area'] = out['meta_crop_width'] * out['meta_crop_height']
    else:
        out['meta_crop_width'] = out['meta_crop_height'] = out['meta_crop_area'] = np.nan
    return out

# Optional shortcut: if a dataset with train_json_features.csv (produced by this notebook) is
# attached, use it and skip parsing entirely.
JSON_CACHE_INPUT = find('train_json_features.csv')

if os.path.exists(JSON_CACHE) and not RECOMPUTE:
    jf = pd.read_csv(JSON_CACHE)
    print('loaded cached JSON features:', jf.shape)
elif JSON_CACHE_INPUT and not RECOMPUTE:
    jf = pd.read_csv(JSON_CACHE_INPUT)
    if 'sent_mean_entity_score' in jf.columns:   # legacy column; keep the 12-sentiment-feature schema
        jf = jf.drop(columns=['sent_mean_entity_score'])
    print('loaded JSON features from attached dataset:', JSON_CACHE_INPUT, jf.shape)
    jf.to_csv(JSON_CACHE, index=False)
    print('copied to', JSON_CACHE)
elif os.path.isdir(SENT_DIR) and os.path.isdir(META_DIR):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    t0 = time.time()
    PARSE_WORKERS = 16

    # One directory listing each. The old per-listing exists()+glob() fallback could rescan a
    # ~100k-file directory on the Kaggle mount for every missing first photo, which is what made
    # this take 20+ minutes. Now: O(1) membership tests and only open files that exist.
    sent_names = set(os.listdir(SENT_DIR))
    meta_by_pet = {}
    for name in os.listdir(META_DIR):
        if not name.endswith('.json'):
            continue
        pid, sep, suffix = name[:-5].rpartition('-')
        if not sep or not suffix.isdigit():
            pid, suffix = name[:-5], '0'
        prev = meta_by_pet.get(pid)
        if prev is None or int(suffix) < prev[0]:
            meta_by_pet[pid] = (int(suffix), name)

    def parse_row(pet_id):
        fname = f'{pet_id}.json'
        s = sentiment_features(os.path.join(SENT_DIR, fname)) if fname in sent_names else None
        hit = meta_by_pet.get(pet_id)
        m = metadata_features(os.path.join(META_DIR, hit[1])) if hit else None
        row = {'PetID': pet_id}
        row.update(s or {'sent_has_sentiment': 0})
        row.update(m or {'meta_has_metadata': 0})
        return row

    rows = [None] * len(train)
    print(f'parsing {len(train):,} listings with {PARSE_WORKERS} threads '
          f'({len(sent_names):,} sentiment files, {len(meta_by_pet):,} metadata pets) ...', flush=True)
    with ThreadPoolExecutor(max_workers=PARSE_WORKERS) as pool:
        futures = {pool.submit(parse_row, pid): k for k, pid in enumerate(train.PetID)}
        for done, fut in enumerate(as_completed(futures), 1):
            rows[futures[fut]] = fut.result()
            if done % 3000 == 0:
                elapsed = time.time() - t0
                print(f'  parsed {done:,}/{len(train):,} listings ({elapsed:.0f}s, '
                      f'{done / elapsed:.0f}/s)', flush=True)
    jf = pd.DataFrame(rows)
    jf.to_csv(JSON_CACHE, index=False)
    print(f'parsed and cached {len(jf):,} listings in {time.time() - t0:.0f}s')
else:
    print('sentiment/metadata folders not found — continuing without them')
    jf = pd.DataFrame({'PetID': train.PetID})

jf = jf.set_index('PetID').reindex(train.PetID)
jf.index = train.index
sent = jf[[c for c in jf.columns if c.startswith('sent_')]].copy()
meta = jf[[c for c in jf.columns if c.startswith('meta_') and c != 'meta_has_metadata']].copy()

print(f'coverage: sentiment {jf.get("sent_has_sentiment", pd.Series(0, index=jf.index)).mean():.1%}, '
      f'first-photo metadata {jf.get("meta_has_metadata", pd.Series(0, index=jf.index)).mean():.1%}')
corr = pd.concat([sent, meta], axis=1).corrwith(pd.Series(y, index=jf.index)).sort_values()
print('strongest correlations with long-stay (|r|):')
print(corr.abs().sort_values(ascending=False).head(8).round(3).to_string())
''')

md(r'''
### 2.2 First-photo embeddings

A frozen EfficientNet-B0 (ImageNet weights) turns each listing's first photo into 1,280 numbers.
Images are the biggest untapped signal in the starter data, and this is the cheapest way to use them:
one forward pass per photo, no fine-tuning, and the same encoder can run on a CPU at serving time.

If Internet is off, the pretrained weights cannot be downloaded and this section is skipped
automatically — the rest of the notebook still runs.
''')

code(r'''
ADOPTION_IMG_CACHE = os.path.join(WORK, 'adoption_photo_embeddings.npz')
PAW_IMG_CACHE = os.path.join(WORK, 'paw_photo_embeddings.npz')

def _load_backbone():
    """Frozen EfficientNet-B0 without the classifier; returns (model, transform, device) or None."""
    import torch
    from torchvision import transforms
    try:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        print('loading EfficientNet-B0 weights (downloads 20 MB once if not cached) ...', flush=True)
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    except Exception:
        try:
            from torchvision.models import efficientnet_b0
            model = efficientnet_b0(pretrained=True)
        except Exception as e:
            print('could not load pretrained weights:', e)
            return None
    import torch.nn as nn
    model.classifier = nn.Identity()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.eval().to(device)
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    for p in model.parameters():
        p.requires_grad_(False)
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    where = f'{device} ({torch.cuda.get_device_name(0)})' if device == 'cuda' else 'cpu (no GPU available)'
    print(f'backbone ready on {where}', flush=True)
    return model, transform, device

def embed_photos(items, batch=128, workers=4):
    """items: list of (id, image_path). Returns (ids, float32 [n, 1280]).

    Decoding/resizing is the bottleneck on a GPU (single-threaded PIL fed the T4 only ~85 photos/s,
    <5% GPU utilisation). Here worker threads decode the next chunk while the GPU runs the current
    one, and batches of 128 keep the GPU busy.
    """
    import torch
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    if not items:
        return [], np.zeros((0, 1280), np.float32)
    loaded = _load_backbone()
    if loaded is None:
        return [], np.zeros((0, 1280), np.float32)
    model, transform, device = loaded
    ids, out = [], []
    t0 = time.time()
    n_workers = workers if device == 'cuda' else max(2, min(workers, 4))
    chunk_size = batch * n_workers

    def load_one(item):
        item_id, path = item
        try:
            with Image.open(path) as im:
                return item_id, transform(im.convert('RGB'))
        except Exception:
            return item_id, None

    def load_chunk(chunk):
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return [(i, t) for i, t in pool.map(load_one, chunk) if t is not None]

    def run_chunk(loaded_chunk):
        if not loaded_chunk:
            return
        c_ids = [i for i, _ in loaded_chunk]
        tensors = [t for _, t in loaded_chunk]
        with torch.inference_mode():
            for start in range(0, len(tensors), batch):
                x = torch.stack(tensors[start:start + batch]).to(device)
                out.append(model(x).float().cpu().numpy())
                ids.extend(c_ids[start:start + batch])

    starts = list(range(0, len(items), chunk_size))
    with ThreadPoolExecutor(max_workers=1) as submitter:
        pending = submitter.submit(load_chunk, items[starts[0]:starts[0] + chunk_size])
        for k, s in enumerate(starts):
            cur = pending
            if k + 1 < len(starts):
                nxt = starts[k + 1]
                pending = submitter.submit(load_chunk, items[nxt:nxt + chunk_size])
            run_chunk(cur.result())
            done = min(s + chunk_size, len(items))
            if k + 1 == len(starts) or (k + 1) % 4 == 0:
                elapsed = max(time.time() - t0, 1e-6)
                print(f'  {done:,}/{len(items):,} photos, {done / elapsed:.0f}/s on {device}', flush=True)
    X = np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1280), np.float32)
    print(f'  embedded {len(ids):,}/{len(items):,} in {time.time() - t0:.0f}s on {device}', flush=True)
    return ids, X

# adoption: first existing photo of each listing
if USE_IMAGES and os.path.exists(ADOPTION_IMG_CACHE) and not RECOMPUTE:
    z = np.load(ADOPTION_IMG_CACHE, allow_pickle=True)
    adopt_ids, adopt_X = list(z['ids']), z['X']
    print(f'loaded cached adoption embeddings: {adopt_X.shape}')
elif USE_IMAGES:
    img_dir = os.path.join(ADOPTION_DIR, 'train_images')
    items = []
    if os.path.isdir(img_dir):
        for pet_id, n_photos in zip(train.PetID, train.PhotoAmt):
            for suffix in range(1, int(n_photos) + 1):
                p = os.path.join(img_dir, f'{pet_id}-{suffix}.jpg')
                if os.path.exists(p):
                    items.append((pet_id, p))
                    break
        print(f'found first photos for {len(items):,} of {len(train):,} listings')
    else:
        print('train_images not found — skipping photo embeddings')
    adopt_ids, adopt_X = embed_photos(items) if items else ([], np.zeros((0, 1280), np.float32))
    np.savez_compressed(ADOPTION_IMG_CACHE, ids=np.array(adopt_ids), X=adopt_X)
    print('saved', ADOPTION_IMG_CACHE)
else:
    adopt_ids, adopt_X = [], np.zeros((0, 1280), np.float32)

# align to train rows (missing listings get NaN, which LightGBM handles)
img_X = np.full((len(train), adopt_X.shape[1] if adopt_X.size else 1280), np.nan, np.float32)
img_have = np.zeros(len(train), bool)
pos = {pid: i for i, pid in enumerate(adopt_ids)}
for i, pid in enumerate(train.PetID):
    j = pos.get(pid)
    if j is not None:
        img_X[i] = adopt_X[j]
        img_have[i] = True
print(f'photo coverage: {img_have.sum():,}/{len(train):,} listings ({img_have.mean():.1%})')
''')

md(r'''
## 3. Honest validation: grouped folds versus random folds

Random folds let the same rescuer sit in training and validation, which flatters the model. The
grouped folds reproduce the real test split. Both use the same features and parameters.
''')

code(r'''
PARAMS = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)

def cv_score(base_frame, y, folds, builders=(), name=None, seed=SEED):
    """Train LightGBM per fold; return OOF predictions, best iterations and AUC."""
    oof, trees = np.zeros(len(y)), []
    for i, j in folds:
        parts_tr = [base_frame.iloc[i].reset_index(drop=True)]
        parts_va = [base_frame.iloc[j].reset_index(drop=True)]
        for b in builders:
            A, B = b(i, j)
            parts_tr.append(A.reset_index(drop=True))
            parts_va.append(B.reset_index(drop=True))
        Xtr, Xva = pd.concat(parts_tr, axis=1), pd.concat(parts_va, axis=1)
        m = lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(
            Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
            callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[j] = m.predict_proba(Xva)[:, 1]
        trees.append(m.best_iteration_)
    auc = roc_auc_score(y, oof)
    if name is not None:
        print(f'{name:<48} AUC {auc:.4f}   trees ~{np.mean(trees):.0f}')
    return oof, trees, auc

print('one-feature baselines:')
print(f'{"age only (older = riskier)":<48} AUC {roc_auc_score(y, base.age_months):.4f}')
print(f'{"photos only (fewer = riskier)":<48} AUC {roc_auc_score(y, -base.photos):.4f}')

random_folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(base, y))
oof_random, _, auc_random = cv_score(base, y, random_folds, name='LightGBM, random folds (leaky reference)')
oof_group, trees_group, auc_group = cv_score(base, y, folds, name='LightGBM, rescuer-grouped folds')

print(f'\nrandom folds overstate AUC by {auc_random - auc_group:.3f}')
''')

md(r'''
## 4. What each extra data source adds

One step at a time, same folds. A single 5-fold split can move AUC by a few thousandths by chance,
so every step is run on **three repeated 5-fold rescuer-grouped splits** (seeds 42, 43, 44) and
reported as mean ± standard deviation; the gain column compares means. TF-IDF/SVD and image PCA are
refit inside every training fold, so validation listings never influence the representation. A gain
smaller than the spread is noise, not signal.
''')

code(r'''
def static_builder(frame):
    def f(i, j):
        return frame.iloc[i].reset_index(drop=True), frame.iloc[j].reset_index(drop=True)
    return f

def tfidf_builder(n_components=N_TEXT_SVDS):
    def f(i, j):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
        A = vec.fit_transform(texts[i])
        B = vec.transform(texts[j])
        svd = TruncatedSVD(n_components=n_components, random_state=SEED)
        A, B = svd.fit_transform(A), svd.transform(B)
        cols = [f'txt_svd{k}' for k in range(n_components)]
        return pd.DataFrame(A, columns=cols), pd.DataFrame(B, columns=cols)
    return f

def image_builder(X, have, n_components=N_IMAGE_PCS):
    def f(i, j):
        pca = PCA(n_components=n_components, random_state=SEED).fit(X[i[have[i]]])
        cols = [f'img_pc{k}' for k in range(n_components)]
        A = pd.DataFrame(np.zeros((len(i), n_components), np.float32), columns=cols)
        B = pd.DataFrame(np.zeros((len(j), n_components), np.float32), columns=cols)
        A.iloc[:] = pca.transform(np.nan_to_num(X[i], nan=0.0)) * have[i, None]
        B.iloc[:] = pca.transform(np.nan_to_num(X[j], nan=0.0)) * have[j, None]
        return A, B
    return f

steps = [
    ('base (listing + rescuer features)', ()),
    ('+ description sentiment', (static_builder(sent),)),
    ('+ first-photo Vision labels/colours', (static_builder(sent), static_builder(meta))),
    ('+ description TF-IDF (SVD 20)', (static_builder(sent), static_builder(meta), tfidf_builder())),
]
if img_have.sum() > 100:
    steps.append(('+ first-photo embedding (PCA 32)',
                  (static_builder(sent), static_builder(meta), tfidf_builder(), image_builder(img_X, img_have))))

N_REPEATS = 3
REPEAT_SEEDS = [SEED + r for r in range(N_REPEATS)]

def repeated_cv(base_frame, y, builders, name):
    """Mean ± sd of full-data OOF AUC across repeated 5-fold rescuer-grouped splits."""
    aucs, all_trees, rep_oofs = [], [], []
    for rep_seed in REPEAT_SEEDS:
        rep_folds = rescuer_folds(train, seed=rep_seed)
        oof, trees, auc = cv_score(base_frame, y, rep_folds, builders, seed=rep_seed)
        aucs.append(auc)
        all_trees += trees
        rep_oofs.append(oof)
    mean_auc, sd_auc = float(np.mean(aucs)), float(np.std(aucs))
    print(f'{name:<44} AUC {mean_auc:.4f} ± {sd_auc:.4f}   trees ~{np.mean(all_trees):.0f}', flush=True)
    return np.mean(rep_oofs, axis=0), mean_auc, sd_auc, float(np.mean(all_trees))

ablation, oofs, tree_counts = [], {}, {}
for name, builders in steps:
    oof, mean_auc, sd_auc, mean_trees = repeated_cv(base, y, builders, name)
    ablation.append((name, mean_auc, sd_auc))
    oofs[name] = oof
    tree_counts[name] = mean_trees

ablation_df = pd.DataFrame(ablation, columns=['model', 'roc_auc', 'std'])
ablation_df['gain'] = ablation_df.roc_auc.diff().fillna(0)
display(ablation_df.style.hide(axis='index').format({'roc_auc': '{:.4f}', 'std': '{:.4f}', 'gain': '{:+.4f}'}))

# image features on their own, for the "photos are informative" claim
if img_have.sum() > 100:
    img_aucs = []
    for rep_seed in REPEAT_SEEDS:
        rep_folds = rescuer_folds(train, seed=rep_seed)
        oof_img = np.zeros(len(y))
        for i, j in rep_folds:
            pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(img_X[i[img_have[i]]])
            A = np.zeros((len(i), N_IMAGE_PCS), np.float32)
            B = np.zeros((len(j), N_IMAGE_PCS), np.float32)
            A[:] = pca.transform(np.nan_to_num(img_X[i], nan=0.0)) * img_have[i, None]
            B[:] = pca.transform(np.nan_to_num(img_X[j], nan=0.0)) * img_have[j, None]
            clf = LogisticRegression(max_iter=2000, C=0.5).fit(A, y[i])
            oof_img[j] = clf.predict_proba(B)[:, 1]
        img_aucs.append(roc_auc_score(y, oof_img))
    img_only_mean, img_only_sd = float(np.mean(img_aucs)), float(np.std(img_aucs))
    print(f'{"image features only (logistic on 32 PCs)":<44} AUC {img_only_mean:.4f} ± {img_only_sd:.4f}')
    ablation_df.loc[len(ablation_df)] = ['image features only (logistic on 32 PCs)', img_only_mean, img_only_sd, np.nan]
''')

code(r'''
fig, ax = plt.subplots(figsize=(9, 0.52 * len(ablation_df) + 1.2))
labels = list(ablation_df.model)
colors = ['#8fb8e8'] * (len(ablation_df) - 1) + ['#1f6fd0']
ax.barh(labels[::-1], ablation_df.roc_auc[::-1], xerr=ablation_df['std'][::-1], color=colors[::-1],
        height=0.6, capsize=3, error_kw=dict(ecolor='#444', lw=1))
for k, (v, sd) in enumerate(zip(ablation_df.roc_auc[::-1], ablation_df['std'][::-1])):
    ax.text(v + sd + 0.003, k, f'{v:.3f}', va='center', fontsize=9)
ax.axvline(0.5, color='#999', lw=1, ls='--')
ax.set_xlim(0.5, ablation_df.roc_auc.max() + ablation_df['std'].max() + 0.03)
ax.set_xlabel('ROC AUC, rescuer-grouped folds, mean ± sd over 3 repeats (0.5 = coin flip)')
ax.set_title('Ablation: what each data source adds')
plt.tight_layout()
plt.show()
''')

md(r'''
## 5. Calibration and error slices

A ranking model is only useful if the product knows where it can be trusted. The decile table shows
how well the score ranks listings; the slice table shows which groups it is weakest on.
''')

code(r'''
best_name = ablation_df.loc[ablation_df.roc_auc.idxmax(), 'model']
best_oof = oofs[best_name]          # out-of-fold risk averaged over the repeated folds
best_auc = ablation_df.roc_auc.max()
best_sd = ablation_df.loc[ablation_df.roc_auc.idxmax(), 'std']
print(f'best model: {best_name}  (grouped AUC {best_auc:.4f} ± {best_sd:.4f})')

# per-listing out-of-fold risk scores, averaged over the repeated splits
pd.DataFrame({'PetID': train.PetID, 'long_stay': y, 'risk_oof': best_oof}).to_csv(
    os.path.join(WORK, 'long_stay_risk_oof.csv'), index=False)
print('saved', os.path.join(WORK, 'long_stay_risk_oof.csv'))

dec = pd.qcut(best_oof, 10, labels=False, duplicates='drop')
d = (pd.DataFrame({'decile': dec + 1, 'actual': y, 'predicted': best_oof})
     .groupby('decile').agg(listings=('actual', 'size'), actual=('actual', 'mean'), predicted=('predicted', 'mean')))
d[['actual', 'predicted']] *= 100
display(d.round(1).style.format({'listings': '{:,}', 'actual': '{:.1f}', 'predicted': '{:.1f}'}))

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(d.index, d.actual, color='#1f6fd0', width=0.65, label='actually long-stay')
ax.plot(d.index, d.predicted, 'o', color='#e2703a', ms=7, label='average predicted risk')
ax.set_xticks(d.index)
ax.set_xlabel('predicted risk decile (1 = safest, 10 = riskiest)')
ax.set_ylabel('% not adopted in 100 days')
ax.set_title('The score ranks well; treat it as a ranking, not a precise probability')
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

slices = {
    'dogs': train.Type == 1, 'cats': train.Type == 2,
    'age 0-3 months': train.Age <= 3, 'age 4+ months': train.Age > 3,
    'rescuer with 1 listing': base.rescuer_listings == 1,
    'rescuer with 20+ listings': base.rescuer_listings >= 20,
    'no photos': train.PhotoAmt == 0,
}
rows = [(k, int(m.sum()), f'{y[m].mean():.0%}', round(roc_auc_score(y[m], best_oof[m]), 3)) for k, m in slices.items()]
display(pd.DataFrame(rows, columns=['group', 'listings', 'long-stay rate', 'AUC (grouped OOF)'])
        .style.hide(axis='index').format({'listings': '{:,}', 'AUC (grouped OOF)': '{:.3f}'}))
''')

md(r'''
## 6. Does the photo predict attention? (Pawpularity)

Pawpularity is derived from page views, so it is the closest thing in the starter data to "how much
attention a photo gets". The 12 composition flags are cheap, so it is worth checking whether they
carry that signal. A ridge regression on the same EfficientNet embedding is the honest comparison.
''')

code(r'''
if PAW:
    paw = pd.read_csv(PAW)
    flags = [c for c in paw.columns if c not in ('Id', 'Pawpularity')]
    py = paw.Pawpularity.values.astype(float)

    flag_corr = paw[flags].corrwith(paw.Pawpularity)
    print(f'12 flags: strongest correlation with Pawpularity is |r| = {flag_corr.abs().max():.3f}')

    kf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(paw, np.zeros(len(paw))))
    def cv_rmse(X, name, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
        oof = np.zeros(len(py))
        for tr, va in kf:
            oof[va] = RidgeCV(alphas=alphas).fit(X[tr], py[tr]).predict(X[va])
        rmse = mean_squared_error(py, oof) ** 0.5
        print(f'  {name:<44} RMSE {rmse:.2f}   corr {np.corrcoef(py, oof)[0, 1]:.2f}')
        return rmse

    mean_rmse = np.mean([((py[va] - py[tr].mean()) ** 2).mean() ** 0.5 for tr, va in kf])
    print(f'  {"always predict the training mean":<44} RMSE {mean_rmse:.2f}')
    flag_rmse = cv_rmse(paw[flags].values.astype(float), '12 composition flags (ridge)')

    if USE_IMAGES:
        if os.path.exists(PAW_IMG_CACHE) and not RECOMPUTE:
            z = np.load(PAW_IMG_CACHE, allow_pickle=True)
            paw_ids, paw_X = list(z['ids']), z['X']
            print(f'  loaded cached pawpularity embeddings: {paw_X.shape}')
        else:
            paw_dir = os.path.join(PAW_DIR, 'train')
            items = [(pid, os.path.join(paw_dir, f'{pid}.jpg')) for pid in paw.Id] if os.path.isdir(paw_dir) else []
            paw_ids, paw_X = embed_photos(items) if items else ([], np.zeros((0, 1280), np.float32))
            np.savez_compressed(PAW_IMG_CACHE, ids=np.array(paw_ids), X=paw_X)
        if len(paw_ids) > 100:
            pos = {pid: i for i, pid in enumerate(paw_ids)}
            keep = [k for k, pid in enumerate(paw.Id) if pid in pos]
            Xp = np.stack([paw_X[pos[paw.Id.iloc[k]]] for k in keep])
            yp = py[keep]
            oof = np.zeros(len(yp))
            kfp = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xp, np.zeros(len(yp))))
            for tr, va in kfp:
                oof[va] = RidgeCV(alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)).fit(Xp[tr], yp[tr]).predict(Xp[va])
            print(f'  {"EfficientNet-B0 embedding (ridge)":<44} RMSE {mean_squared_error(yp, oof) ** 0.5:.2f}   '
                  f'corr {np.corrcoef(yp, oof)[0, 1]:.2f}')
    else:
        print('  photo embeddings disabled (USE_IMAGES = False)')
else:
    print('Pawpularity data not found — skipping this section')
''')

md(r'''
## 7. Error and slice analysis (deep dive)

Section 5 showed the score ranks well overall. This section asks **where it fails**: how calibrated the
probabilities are, which slices are weakest, who gets flagged wrongly, and how much of the ranking
comes from rescuer-level versus listing-level signal. Everything here reuses the seed-averaged
grouped OOF scores `best_oof` from Section 5 — no new fitting and no test-set peeking.
''')

code(r'''
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

# best_oof averages the 3 repeats, which slightly compresses extremes; read it as a ranking signal.
p_oof = np.clip(best_oof, 1e-6, 1 - 1e-6)

def ece_score(y_true, p, n_bins=10):
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    return float(sum((idx == b).mean() * abs(y_true[idx == b].mean() - p[idx == b].mean())
                     for b in range(n_bins) if (idx == b).any()))

report = {
    'ROC AUC': roc_auc_score(y, p_oof),
    'PR-AUC (long-stay)': average_precision_score(y, p_oof),
    'Brier': brier_score_loss(y, p_oof),
    'Log loss': log_loss(y, p_oof),
    'ECE (10 bins)': ece_score(y, p_oof),
}
for frac in (0.05, 0.10, 0.20):
    top = p_oof >= np.quantile(p_oof, 1 - frac)
    report[f'top {int(frac * 100)}% precision'] = y[top].mean()
    report[f'top {int(frac * 100)}% recall of long-stayers'] = y[top].sum() / y.sum()
    report[f'top {int(frac * 100)}% lift vs base rate'] = y[top].mean() / y.mean()
display(pd.Series(report, name='grouped OOF').to_frame().round(4))

q90, q80, q50 = np.quantile(best_oof, [0.90, 0.80, 0.50])
band_masks = {
    'Critical (top 10%)': best_oof >= q90,
    'High (80-90th pct)': (best_oof >= q80) & (best_oof < q90),
    'Watch (50-80th pct)': (best_oof >= q50) & (best_oof < q80),
    'Lower (bottom 50%)': best_oof < q50,
}
band_rows = [{
    'band': name,
    'listings': int(m.sum()),
    'long-stay %': round(100 * y[m].mean(), 1),
    'mean predicted %': round(100 * best_oof[m].mean(), 1),
    'share of all long-stayers %': round(100 * y[m].sum() / y.sum(), 1),
} for name, m in band_masks.items()]
display(pd.DataFrame(band_rows).style.hide(axis='index'))
''')

md(r'''
**Where is the ranking weakest?** The table is sorted by AUC (lowest first). `calib gap pp` is mean
predicted risk minus the observed long-stay rate — positive means the score over-states risk for that
slice. Slices with fewer than 20 listings or only one class show `n/a` for AUC.
''')

code(r'''
def slice_table(y_true, p, slices):
    rows = []
    for name, mask in slices.items():
        m = np.asarray(mask, dtype=bool)
        n = int(m.sum())
        if n == 0:
            continue
        auc = roc_auc_score(y_true[m], p[m]) if (n >= 20 and y_true[m].min() != y_true[m].max()) else np.nan
        rows.append({
            'slice': name, 'n': n,
            'long-stay %': round(100 * y_true[m].mean(), 1),
            'mean pred %': round(100 * p[m].mean(), 1),
            'calib gap pp': round(100 * (p[m].mean() - y_true[m].mean()), 1),
            'AUC': None if np.isnan(auc) else round(auc, 3),
            'Brier': round(brier_score_loss(y_true[m], np.clip(p[m], 1e-6, 1 - 1e-6)), 3),
        })
    return pd.DataFrame(rows).sort_values(['AUC', 'n'], ascending=[True, False], na_position='last')

top_states = train.State.value_counts().head(5).index
slices = {
    'all listings': np.ones(len(train), dtype=bool),
    'dogs': (train.Type == 1).values, 'cats': (train.Type == 2).values,
    'age 0-3 mo': (train.Age <= 3).values, 'age 4-12 mo': train.Age.between(4, 12).values,
    'age 13-36 mo': train.Age.between(13, 36).values, 'age 37+ mo': (train.Age > 36).values,
    'rescuer 1 listing': (base.rescuer_listings == 1).values,
    'rescuer 2-9 listings': base.rescuer_listings.between(2, 9).values,
    'rescuer 10-19 listings': base.rescuer_listings.between(10, 19).values,
    'rescuer 20+ listings': (base.rescuer_listings >= 20).values,
    'no photos': (train.PhotoAmt == 0).values, '1-3 photos': train.PhotoAmt.between(1, 3).values,
    '4-7 photos': train.PhotoAmt.between(4, 7).values, '8+ photos': (train.PhotoAmt >= 8).values,
    'no description': (desc.str.len() == 0).values,
    'desc 1-20 words': desc.str.split().str.len().between(1, 20).values,
    'desc 21-60 words': desc.str.split().str.len().between(21, 60).values,
    'desc 61+ words': (desc.str.split().str.len() > 60).values,
    'free (Fee 0)': (train.Fee == 0).values, 'fee > 0': (train.Fee > 0).values,
    'single animal': (train.Quantity == 1).values, 'group listing': (train.Quantity > 1).values,
    'mixed breed': (train.Breed1 == 307).values, 'named': train.Name.notna().values,
    'vaccinated yes': (train.Vaccinated == 1).values, 'vaccinated no/unsure': (train.Vaccinated > 1).values,
    'sterilized yes': (train.Sterilized == 1).values, 'sterilized no/unsure': (train.Sterilized > 1).values,
    'top-5 states': train.State.isin(top_states).values, 'other states': (~train.State.isin(top_states)).values,
    'no photo + 1-listing rescuer': ((train.PhotoAmt == 0) & (base.rescuer_listings == 1)).values,
    'photos + 20+ listing rescuer': ((train.PhotoAmt > 0) & (base.rescuer_listings >= 20)).values,
}
slice_df = slice_table(y, p_oof, slices)
display(slice_df.style.hide(axis='index').format({'AUC': '{:.3f}', 'Brier': '{:.3f}'}, na_rep='n/a'))
slice_df.to_csv(os.path.join(WORK, 'error_slices.csv'), index=False)
print('saved', os.path.join(WORK, 'error_slices.csv'))
''')

md(r'''
**Who gets mis-ranked?** Calling the Critical band (top-decile OOF score) "flagged", the table compares
flagged hits, false alarms, misses (long-stayers not flagged) and safe listings. The second table asks
what separates long-stayers the model catches from long-stayers it misses.
''')

code(r'''
flag = best_oof >= q90
group = np.select(
    [flag & (y == 1), flag & (y == 0), ~flag & (y == 1)],
    ['flagged & long-stay (hit)', 'flagged & adopted (false alarm)', 'not flagged & long-stay (miss)'],
    default='not flagged & adopted (safe)')
group_s = pd.Series(group, name='group')
display(group_s.value_counts().to_frame('listings').T.style.hide(axis='index'))

compare = pd.DataFrame({
    'age_months': train.Age.values, 'photos': train.PhotoAmt.values, 'videos': train.VideoAmt.values,
    'rescuer_listings': base.rescuer_listings.values, 'desc_words': base.desc_words.values,
    'fee': train.Fee.values, 'quantity': train.Quantity.values, 'mixed_breed': base.mixed_breed.values,
    'is_dog': base.dog.values, 'no_photo': (train.PhotoAmt == 0).astype(int).values,
    'mean predicted risk': best_oof,
})
display(compare.groupby(group_s).mean().round(3).T)

hits, misses = group == 'flagged & long-stay (hit)', group == 'not flagged & long-stay (miss)'
sep = pd.DataFrame({
    'hit mean': compare[hits].mean(), 'miss mean': compare[misses].mean(),
    'difference (hit - miss)': compare[hits].mean() - compare[misses].mean(),
}).round(3)
display(sep.sort_values('difference (hit - miss)', key=lambda s: s.abs(), ascending=False))
''')

md(r'''
**Rescuer-level versus listing-level signal.** Because rescuers are grouped, the model cannot memorise
a rescuer — but it can still separate rescuers from each other using rescuer-level features. Comparing
rescuer-mean predictions with actual rates, and measuring within-rescuer AUC (ranking among listings of
the *same* rescuer), shows how much of the score is "which rescuer" versus "which listing".
''')

code(r'''
resc = train.groupby('RescuerID').agg(listings=('PetID', 'size'), actual=('long_stay', 'mean'),
                                       any_long_stay=('long_stay', 'max'))
resc['predicted'] = pd.Series(best_oof, index=train.index).groupby(train.RescuerID).mean()
multi = resc[resc.listings >= 3]
mask_multi = train.RescuerID.isin(multi.index).values
print(f'rescuers with 3+ listings: {len(multi)} ({int(multi.listings.sum()):,} listings, '
      f'{multi.listings.sum() / len(train):.0%} of train)')
print(f'rescuer-level corr(actual rate, mean predicted risk): {multi.actual.corr(multi.predicted):.3f}')
if multi.any_long_stay.nunique() == 2:
    print(f'rescuer-level AUC (has any long-stay, 3+ listings):   {roc_auc_score(multi.any_long_stay, multi.predicted):.3f}')
print(f'listing-level AUC on the same rows:                   {roc_auc_score(y[mask_multi], best_oof[mask_multi]):.3f}')
display(multi.sort_values('listings', ascending=False).head(10).round(3))

within = []
for rid, idx in train.groupby('RescuerID').indices.items():
    yy, pp = y[idx], best_oof[idx]
    if len(idx) >= 5 and yy.min() != yy.max():
        within.append((rid, len(idx), roc_auc_score(yy, pp)))
within_df = pd.DataFrame(within, columns=['RescuerID', 'listings', 'within_auc'])
if len(within_df):
    w = within_df.listings / within_df.listings.sum()
    print(f'\nwithin-rescuer AUC: {np.average(within_df.within_auc, weights=w):.3f} '
          f'across {len(within_df)} mixed-label rescuers ({int(within_df.listings.sum()):,} listings)')
    display(within_df.sort_values('listings', ascending=False).head(10).round(3))
''')

md(r'''
## 8. Improvement experiments (grouped AUC)

Goal: push the **grouped AUC** above the baseline **0.7839 ± 0.0026** while keeping the protocol
honest. Rules for every experiment below:

* Same rescuer-grouped folds (seeds 42/43/44); report mean ± sd AUC across repeats.
* Anything that learns from data (TF-IDF/SVD, image PCA, encoders) is fit **inside each training fold**.
* New features use only listing content and snapshot-level information that also exists for the test
  listings (no labels, no test-set peeking).
* Screen on **seed 42 only** (`SCREEN_SEEDS = [42]`) for speed, then confirm the best candidates on all
  three seeds (`EXP_SEEDS = [42, 43, 44]`). Screening is paired across experiments, but a single seed is
  noisy — treat differences under ~0.003 as tentative until confirmed.
* Results accumulate in `experiments_results.csv` in `/kaggle/working`; download it at the end and
  bring it back so any winner can be moved into `app/features.py` and the serving bundle rebuilt.

The 108-feature fold matrices are built **once** into `fold_cache` (Section 4 refits TF-IDF and image
PCA every time; this reuses them across experiments). Expect a couple of minutes to build the cache.
''')

code(r'''
PARAMS_BASE = dict(PARAMS)
EXP_SEEDS = list(REPEAT_SEEDS)                 # [42, 43, 44]
SCREEN_SEEDS = [SEED]                          # [42] - fast screen
RESULTS_PATH = os.path.join(WORK, 'experiments_results.csv')
BASELINE_REF = (0.7839, 0.0026)                # notebook baseline (Section 4)
EXP_ROWS, SPECS, CONFIRM_FNS, OOF_STORE = [], {}, {}, {}

def build_fold_cache(seeds):
    """Pre-compute the 108-feature fold matrices once per repeat seed (exactly as Section 4)."""
    cache = {}
    f_tfidf = tfidf_builder()
    f_img = image_builder(img_X, img_have) if img_have.sum() > 100 else None
    for s in seeds:
        rep_folds = rescuer_folds(train, seed=s)
        fold_list = []
        t_seed = time.time()
        for fi, (i, j) in enumerate(rep_folds):
            Xtr = base.iloc[i].reset_index(drop=True).copy()
            Xva = base.iloc[j].reset_index(drop=True).copy()
            for frame in (sent, meta):
                Xtr = pd.concat([Xtr, frame.iloc[i].reset_index(drop=True)], axis=1)
                Xva = pd.concat([Xva, frame.iloc[j].reset_index(drop=True)], axis=1)
            A, B = f_tfidf(i, j)
            Xtr = pd.concat([Xtr, A.reset_index(drop=True)], axis=1)
            Xva = pd.concat([Xva, B.reset_index(drop=True)], axis=1)
            if f_img is not None:
                A, B = f_img(i, j)
                Xtr = pd.concat([Xtr, A.reset_index(drop=True)], axis=1)
                Xva = pd.concat([Xva, B.reset_index(drop=True)], axis=1)
            fold_list.append((Xtr, Xva, i, j))
            print(f'  seed {s} fold {fi + 1}/{len(rep_folds)} cached '
                  f'({time.time() - t_seed:.0f}s; TF-IDF/SVD is single-threaded CPU, no GPU use)', flush=True)
        cache[s] = fold_list
        print(f'cached seed {s}: {len(fold_list)} folds x {fold_list[0][0].shape[1]} features', flush=True)
    return cache

print('building fold cache ...')
fold_cache = build_fold_cache(EXP_SEEDS)
CACHED_COLS = list(fold_cache[EXP_SEEDS[0]][0][0].columns)
print('cached columns:', len(CACHED_COLS))
''')

code(r'''
def record_result(name, seeds, aucs, trees, n_features, notes=''):
    mean_auc, sd_auc = float(np.mean(aucs)), float(np.std(aucs))
    row = {'experiment': name, 'seeds': '+'.join(map(str, seeds)), 'features': int(n_features),
           'mean_auc': round(mean_auc, 4), 'sd_auc': round(sd_auc, 4),
           'delta_vs_base': round(mean_auc - BASELINE_REF[0], 4),
           'mean_trees': round(float(np.mean(trees))), 'notes': notes}
    EXP_ROWS[:] = [r for r in EXP_ROWS if r['experiment'] != name]
    EXP_ROWS.append(row)
    print(f'{name:<56} AUC {mean_auc:.4f} +/- {sd_auc:.4f}  delta {row["delta_vs_base"]:+.4f}  '
          f'feat {n_features}  trees {row["mean_trees"]}', flush=True)
    pd.DataFrame(EXP_ROWS).to_csv(RESULTS_PATH, index=False)
    return row

def run_cached(name, fold_cache, seeds=None, params=None, columns=None, extra_fn=None,
               weights=None, notes=''):
    seeds = list(seeds or SCREEN_SEEDS)
    p = {**PARAMS_BASE, **(params or {})}
    aucs, all_trees, rep_oofs, models, n_feat = [], [], [], [], 0
    oof_by_seed = {}
    for s in seeds:
        oof = np.zeros(len(y))
        for f, (Xtr0, Xva0, i, j) in enumerate(fold_cache[s]):
            Xtr = Xtr0 if columns is None else Xtr0[columns]
            Xva = Xva0 if columns is None else Xva0[columns]
            if extra_fn is not None:
                Xtr, Xva = extra_fn(Xtr, Xva, i, j)
            n_feat = Xtr.shape[1]
            fit_kw = {}
            if weights is not None:
                fit_kw['sample_weight'] = np.asarray(weights)[i]
            m = lgb.LGBMClassifier(**p, random_state=s).fit(
                Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                callbacks=[lgb.early_stopping(100, verbose=False)], **fit_kw)
            oof[j] = m.predict_proba(Xva)[:, 1]
            all_trees.append(m.best_iteration_)
            models.append(m)
        aucs.append(roc_auc_score(y, oof))
        rep_oofs.append(oof)
        oof_by_seed[s] = oof
    OOF_STORE[name] = oof_by_seed
    record_result(name, seeds, aucs, all_trees, n_feat, notes)
    return np.mean(rep_oofs, axis=0), aucs, models

def screen(name, **kwargs):
    """Run on seed 42 only and remember the spec so it can be confirmed later."""
    SPECS[name] = kwargs
    run_cached(name, fold_cache, seeds=SCREEN_SEEDS, **kwargs)

def run_custom(name, build_fold_fn, seeds=None, params=None, notes='', weights=None):
    """Custom fold builder: build_fold_fn(seed, fold_idx, i, j) -> (Xtr, Xva)."""
    seeds = list(seeds or SCREEN_SEEDS)
    p = {**PARAMS_BASE, **(params or {})}
    aucs, all_trees, rep_oofs, models, n_feat = [], [], [], [], 0
    oof_by_seed = {}
    for s in seeds:
        oof = np.zeros(len(y))
        for f, (_, _, i, j) in enumerate(fold_cache[s]):
            Xtr, Xva = build_fold_fn(s, f, i, j)
            n_feat = Xtr.shape[1]
            fit_kw = {}
            if weights is not None:
                fit_kw['sample_weight'] = np.asarray(weights)[i]
            m = lgb.LGBMClassifier(**p, random_state=s).fit(
                Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                callbacks=[lgb.early_stopping(100, verbose=False)], **fit_kw)
            oof[j] = m.predict_proba(Xva)[:, 1]
            all_trees.append(m.best_iteration_)
            models.append(m)
        aucs.append(roc_auc_score(y, oof))
        rep_oofs.append(oof)
        oof_by_seed[s] = oof
    OOF_STORE[name] = oof_by_seed
    record_result(name, seeds, aucs, all_trees, n_feat, notes)
    return np.mean(rep_oofs, axis=0), aucs, models

def confirm(names=None, top_n=3):
    """Re-run the best screened experiments on all repeats (seeds 42/43/44)."""
    if names is None:
        df = pd.DataFrame(EXP_ROWS)
        scr = df[df.seeds == '+'.join(map(str, SCREEN_SEEDS))].sort_values('mean_auc', ascending=False)
        names = [n for n in scr.experiment if n in SPECS or n in CONFIRM_FNS][:top_n]
    for nm in names:
        if nm in SPECS:
            run_cached(nm + ' [confirmed]', fold_cache, seeds=EXP_SEEDS, **SPECS[nm])
        elif nm in CONFIRM_FNS:
            CONFIRM_FNS[nm](nm + ' [confirmed]', EXP_SEEDS)
        else:
            print('no stored spec for:', nm)

# sanity check: the cached baseline must reproduce the Section 4 number
_base_oof, _base_aucs, _base_models = run_cached('baseline 108 features (cached)', fold_cache,
                                                 seeds=EXP_SEEDS, notes='reproduces Section 4 best model')
print('baseline check:', np.round(_base_aucs, 4), 'mean', round(float(np.mean(_base_aucs)), 4))
''')

md(r'''
### 8.1 Feature-set pruning

The Section 4 ablation showed description TF-IDF/SVD *hurt* AUC (−0.0055) and sentiment was noise.
Those were added step-by-step in order; pruning from the full model tests whether dropping them from the
final model helps.
''')

code(r'''
def cols_without(*prefixes):
    return [c for c in CACHED_COLS if not any(c == p or c.startswith(p) for p in prefixes)]

print('feature-set pruning (screen on seed 42):')
screen('prune: drop text SVD', columns=cols_without('txt_svd'))
screen('prune: drop sentiment', columns=cols_without('sent_'))
screen('prune: drop text + sentiment', columns=cols_without('txt_svd', 'sent_'))
screen('prune: drop Vision meta', columns=cols_without('meta_'))
screen('prune: drop image PCs (reference)', columns=cols_without('img_pc'))
screen('prune: listing + image only', columns=cols_without('txt_svd', 'sent_', 'meta_'))
''')

md(r'''
### 8.2 Engineered listing & description features

Cheap features computed from row content only — no new data, valid for the test set and for fresh
listings in the app: fee/quantity ratios, care-flag counts, log transforms, breed/state frequency in
the snapshot, and simple description structure/keyword indicators.
''')

code(r'''
def engineered_features(idx):
    """Listing/description features computed from row content only (no labels, works on test too)."""
    df = train.iloc[idx].reset_index(drop=True)
    t = df.Description.fillna('').str.lower()
    raw = df.Description.fillna('')
    words = t.str.split()
    rc = df.RescuerID.map(rescuer_counts).fillna(1)
    out = pd.DataFrame(index=np.arange(len(df)))
    out['e_is_free'] = (df.Fee == 0).astype(int)
    out['e_is_group'] = (df.Quantity > 1).astype(int)
    out['e_fee_per_animal'] = df.Fee / df.Quantity.clip(lower=1)
    out['e_photos_per_animal'] = df.PhotoAmt / df.Quantity.clip(lower=1)
    out['e_no_photo'] = (df.PhotoAmt == 0).astype(int)
    out['e_one_photo'] = (df.PhotoAmt == 1).astype(int)
    out['e_log_age'] = np.log1p(df.Age)
    out['e_log_rescuer_listings'] = np.log1p(rc)
    out['e_rescuer_single'] = (rc == 1).astype(int)
    care = df[['Vaccinated', 'Dewormed', 'Sterilized']]
    out['e_care_yes'] = (care == 1).sum(axis=1)
    out['e_care_unknown'] = (care == 3).sum(axis=1)
    out['e_not_vaccinated'] = (df.Vaccinated == 2).astype(int)
    out['e_not_dewormed'] = (df.Dewormed == 2).astype(int)
    out['e_not_sterilized'] = (df.Sterilized == 2).astype(int)
    out['e_health_issue'] = (df.Health > 1).astype(int)
    out['e_state_freq'] = df.State.map(train.State.value_counts()).fillna(0)
    out['e_breed_freq'] = df.Breed1.map(train.Breed1.value_counts()).fillna(0)
    out['e_name_len'] = df.Name.fillna('').str.len()
    out['e_desc_chars'] = t.str.len()
    out['e_desc_words_calc'] = words.str.len()
    out['e_desc_avg_word_len'] = (out['e_desc_chars'] / out['e_desc_words_calc'].clip(lower=1)).round(3)
    out['e_desc_digits'] = t.str.count(r'\d')
    out['e_desc_exclaim'] = raw.str.count('!')
    out['e_desc_question'] = raw.str.count(r'\?')
    out['e_desc_newlines'] = raw.str.count('\n')
    out['e_desc_upper_ratio'] = raw.map(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
    out['e_desc_non_ascii'] = raw.map(lambda s: sum(ord(ch) > 127 for ch in s))
    out['e_kw_contact'] = t.str.contains(r'whatsapp|wa\.me|http|www\.|\bcall\b|contact|\bpm\b|\bdm\b|\b01\d', regex=True).astype(int)
    out['e_kw_urgent'] = t.str.contains(r'urgent|asap|last chance|euthan|deadline', regex=True).astype(int)
    out['e_kw_free'] = t.str.contains(r'\bfree\b', regex=True).astype(int)
    out['e_kw_adopt'] = t.str.contains(r'adopt', regex=True).astype(int)
    out['e_kw_kitten'] = t.str.contains(r'kitten', regex=True).astype(int)
    out['e_kw_puppy'] = t.str.contains(r'puppy', regex=True).astype(int)
    out['e_kw_kids'] = t.str.contains(r'kids|children|family', regex=True).astype(int)
    out['e_kw_litter'] = t.str.contains(r'litter|siblings?', regex=True).astype(int)
    out['e_kw_indoor'] = t.str.contains(r'indoor|apartment', regex=True).astype(int)
    out['e_kw_pure'] = t.str.contains(r'pure\s*breed|pedigree', regex=True).astype(int)
    return out

eng_all = engineered_features(train.index.values)
print('engineered features:', eng_all.shape)

def add_engineered(Xtr, Xva, i, j):
    return (pd.concat([Xtr, eng_all.iloc[i].reset_index(drop=True)], axis=1),
            pd.concat([Xva, eng_all.iloc[j].reset_index(drop=True)], axis=1))

screen('feat: + engineered listing & description', extra_fn=add_engineered)
''')

md(r'''
### 8.3 Rescuer snapshot profile features

At serving time the catalog snapshot contains all of a rescuer's listings (the test set has 1,518
rescuers and no overlap with train). Aggregating **listing content** per rescuer across that snapshot —
no labels involved — gives the model a rescuer profile that is available for unseen rescuers too:
share of no-photo listings, mean age/photos/description length, rescuer diversity, and how far this
listing deviates from the rescuer's own average. (For a rescuer with one listing these equal the
listing's own fields; for a fresh single-listing score the profile falls back to that listing.)
''')

code(r'''
def rescuer_profile_features(frame):
    """Aggregate listing attributes per rescuer across the snapshot (no labels -> usable on test too)."""
    f = frame.reset_index(drop=True)
    words = f.Description.fillna('').str.split().str.len().astype(float)
    tmp = pd.DataFrame({
        'RescuerID': f.RescuerID.values,
        'has_photo': (f.PhotoAmt > 0).astype(float).values,
        'PhotoAmt': f.PhotoAmt.astype(float).values,
        'Age': f.Age.astype(float).values,
        'is_dog': (f.Type == 1).astype(float).values,
        'mixed': (f.Breed1 == 307).astype(float).values,
        'Fee': f.Fee.astype(float).values,
        'Quantity': f.Quantity.astype(float).values,
        'desc_words': words.values,
        'steril_yes': (f.Sterilized == 1).astype(float).values,
        'vacc_yes': (f.Vaccinated == 1).astype(float).values,
        'has_name': f.Name.notna().astype(float).values,
    })
    g = tmp.groupby('RescuerID', sort=False)
    out = pd.DataFrame(index=np.arange(len(f)))
    out['rp_n'] = g['has_photo'].transform('size').values
    for col in ['has_photo', 'PhotoAmt', 'Age', 'is_dog', 'mixed', 'Fee', 'Quantity',
                'desc_words', 'steril_yes', 'vacc_yes', 'has_name']:
        out[f'rp_mean_{col}'] = g[col].transform('mean').values
    out['rp_max_age'] = g['Age'].transform('max').values
    out['rp_min_photos'] = g['PhotoAmt'].transform('min').values
    out['rp_n_states'] = pd.Series(f.State.values).groupby(f.RescuerID.values).transform('nunique').values
    out['rp_age_minus_mean'] = f.Age.astype(float).values - out['rp_mean_Age'].values
    out['rp_photos_minus_mean'] = f.PhotoAmt.astype(float).values - out['rp_mean_PhotoAmt'].values
    out['rp_desc_minus_mean'] = words.values - out['rp_mean_desc_words'].values
    out.index = frame.index
    return out

rp_all = rescuer_profile_features(train)
print('rescuer profile features:', rp_all.shape)

def add_rescuer_profile(Xtr, Xva, i, j):
    return (pd.concat([Xtr, rp_all.iloc[i].reset_index(drop=True)], axis=1),
            pd.concat([Xva, rp_all.iloc[j].reset_index(drop=True)], axis=1))

screen('feat: + rescuer snapshot profile', extra_fn=add_rescuer_profile)
''')

md(r'''
### 8.4 LightGBM hyperparameter screen

Single-change variations around the baseline parameters (`num_leaves=15`, `min_child_samples=40`,
`learning_rate=0.02`, `colsample_bytree=0.8`, `reg_lambda=1.0`, early stopping 100).
''')

code(r'''
HP_SCREEN = {
    'hp: num_leaves 31': dict(num_leaves=31),
    'hp: num_leaves 31, min_child 20': dict(num_leaves=31, min_child_samples=20),
    'hp: num_leaves 63': dict(num_leaves=63),
    'hp: min_child_samples 20': dict(min_child_samples=20),
    'hp: min_child_samples 80': dict(min_child_samples=80),
    'hp: colsample_bytree 0.6': dict(colsample_bytree=0.6),
    'hp: colsample_bytree 1.0': dict(colsample_bytree=1.0),
    'hp: learning_rate 0.03': dict(learning_rate=0.03),
    'hp: reg_lambda 5': dict(reg_lambda=5.0),
    'hp: extra_trees': dict(extra_trees=True),
}
for _name, _over in HP_SCREEN.items():
    screen(_name, params=_over)
''')

md(r'''
### 8.5 Text representation variants

Two alternatives to the 20-dim word (1–2 gram) TF-IDF SVD, fit inside each training fold:
a wider word SVD (40 components) and a character 3–5-gram TF-IDF SVD (20 components), which can pick
up spelling variation, emoji/misspellings and Malay/English mixing.
''')

code(r'''
def screen_text_variant(name, analyzer, ngram_range, n_components, min_df=5, max_features=50000):
    cols_no_text = cols_without('txt_svd')
    def build(seed, f, i, j):
        Xtr0, Xva0, _, _ = fold_cache[seed][f]
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, min_df=min_df,
                              max_features=max_features, sublinear_tf=True)
        A = vec.fit_transform(texts[i])
        B = vec.transform(texts[j])
        svd = TruncatedSVD(n_components=n_components, random_state=SEED)
        A2, B2 = svd.fit_transform(A), svd.transform(B)
        cols = [f'txtv_svd{k}' for k in range(n_components)]
        return (pd.concat([Xtr0[cols_no_text].reset_index(drop=True), pd.DataFrame(A2, columns=cols)], axis=1),
                pd.concat([Xva0[cols_no_text].reset_index(drop=True), pd.DataFrame(B2, columns=cols)], axis=1))
    def fn(out_name, seeds):
        run_custom(out_name, build, seeds=seeds, notes=f'{analyzer} {ngram_range} svd{n_components}')
    CONFIRM_FNS[name] = fn
    fn(name, SCREEN_SEEDS)

print('text representation variants (screen on seed 42):')
screen_text_variant('text: word (1,2) SVD 40', 'word', (1, 2), 40)
screen_text_variant('text: char_wb (3,5) SVD 20', 'char_wb', (3, 5), 20)
''')

md(r'''
### 8.6 Image experiments

First-photo PCA dimensionality (16 / 48 / 64 components instead of 32), then — if images are enabled
and Internet is on — mean-pooling EfficientNet-B0 embeddings of the **first up to 4 photos** per listing
instead of only the first photo. The multi-photo extraction runs once and is cached in
`/kaggle/working`; on a Kaggle GPU it takes a few minutes, on CPU much longer — set
`RUN_MULTI_PHOTO = False` to skip it.
''')

code(r'''
def screen_image_dims(name, n_components):
    cols_no_img = cols_without('img_pc')
    def build(seed, f, i, j):
        Xtr0, Xva0, _, _ = fold_cache[seed][f]
        pca = PCA(n_components=n_components, random_state=SEED).fit(img_X[i][img_have[i]])
        cols = [f'img_k{k}' for k in range(n_components)]
        A = pca.transform(np.nan_to_num(img_X[i], nan=0.0)) * img_have[i, None]
        B = pca.transform(np.nan_to_num(img_X[j], nan=0.0)) * img_have[j, None]
        return (pd.concat([Xtr0[cols_no_img].reset_index(drop=True),
                           pd.DataFrame(A, columns=cols, dtype=np.float32)], axis=1),
                pd.concat([Xva0[cols_no_img].reset_index(drop=True),
                           pd.DataFrame(B, columns=cols, dtype=np.float32)], axis=1))
    def fn(out_name, seeds):
        run_custom(out_name, build, seeds=seeds, notes=f'first-photo PCA {n_components}')
    CONFIRM_FNS[name] = fn
    fn(name, SCREEN_SEEDS)

if img_have.sum() > 100:
    for k in (16, 48, 64):
        screen_image_dims(f'img: first-photo PCA {k}', k)
else:
    print('photo embeddings not available - skipping PCA dimensionality screen')
''')

code(r'''
MULTI_K = 4
MULTI_CACHE = os.path.join(WORK, f'adoption_photo_embeddings_mean{MULTI_K}.npz')
RUN_MULTI_PHOTO = True

if RUN_MULTI_PHOTO and USE_IMAGES and img_have.sum() > 100:
    img_dir = os.path.join(ADOPTION_DIR, 'train_images')
    if os.path.exists(MULTI_CACHE) and not RECOMPUTE:
        z = np.load(MULTI_CACHE, allow_pickle=True)
        multi_ids, multi_emb = list(z['ids']), z['X']
        print(f'loaded cached multi-photo embeddings: {multi_emb.shape}')
    elif os.path.isdir(img_dir):
        items = []
        for pet_id, n_photos in zip(train.PetID, train.PhotoAmt):
            n_photos = int(n_photos)
            if n_photos <= 0:
                continue
            taken = 0
            for suffix in range(1, n_photos + 1):
                p = os.path.join(img_dir, f'{pet_id}-{suffix}.jpg')
                if os.path.exists(p):
                    items.append((pet_id, p))
                    taken += 1
                    if taken >= MULTI_K:
                        break
        print(f'found {len(items):,} photos for up to {MULTI_K} per listing')
        raw_ids, raw_X = embed_photos(items)
        if len(raw_ids):
            uniq, inv = np.unique(np.array(raw_ids), return_inverse=True)
            sums = np.zeros((len(uniq), raw_X.shape[1]), np.float32)
            np.add.at(sums, inv, raw_X)
            counts = np.bincount(inv).astype(np.float32)[:, None]
            multi_ids, multi_emb = list(uniq), (sums / counts).astype(np.float32)
            np.savez_compressed(MULTI_CACHE, ids=np.array(multi_ids), X=multi_emb)
            print('saved', MULTI_CACHE)
        else:
            multi_ids, multi_emb = [], np.zeros((0, 1280), np.float32)
    else:
        print('train_images not found - skipping multi-photo experiment')
        multi_ids, multi_emb = [], np.zeros((0, 1280), np.float32)

    if len(multi_ids):
        mX = np.full((len(train), multi_emb.shape[1]), np.nan, np.float32)
        m_have = np.zeros(len(train), bool)
        pos = {pid: i for i, pid in enumerate(multi_ids)}
        for i, pid in enumerate(train.PetID):
            j = pos.get(pid)
            if j is not None:
                mX[i] = multi_emb[j]
                m_have[i] = True
        print(f'multi-photo coverage: {m_have.sum():,}/{len(train):,} listings ({m_have.mean():.1%})')

        def screen_multi_image(name, keep_first=False):
            cols_no_img = cols_without('img_pc')
            first_cols = [c for c in CACHED_COLS if c.startswith('img_pc')]
            def build(seed, f, i, j):
                Xtr0, Xva0, _, _ = fold_cache[seed][f]
                parts_tr = [Xtr0[cols_no_img].reset_index(drop=True)]
                parts_va = [Xva0[cols_no_img].reset_index(drop=True)]
                if keep_first and first_cols:
                    parts_tr.append(Xtr0[first_cols].reset_index(drop=True))
                    parts_va.append(Xva0[first_cols].reset_index(drop=True))
                pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(mX[i[m_have[i]]])
                cols = [f'img_m{k}' for k in range(N_IMAGE_PCS)]
                A = pca.transform(np.nan_to_num(mX[i], nan=0.0)) * m_have[i, None]
                B = pca.transform(np.nan_to_num(mX[j], nan=0.0)) * m_have[j, None]
                parts_tr.append(pd.DataFrame(A, columns=cols, dtype=np.float32))
                parts_va.append(pd.DataFrame(B, columns=cols, dtype=np.float32))
                return pd.concat(parts_tr, axis=1), pd.concat(parts_va, axis=1)
            def fn(out_name, seeds):
                run_custom(out_name, build, seeds=seeds,
                           notes=f'mean of up to {MULTI_K} photos, PCA32')
            CONFIRM_FNS[name] = fn
            fn(name, SCREEN_SEEDS)

        screen_multi_image('img: mean up to 4 photos PCA32')
        screen_multi_image('img: first-photo + multi-photo PCA32', keep_first=True)
else:
    print('multi-photo experiment skipped (disabled or no photo embeddings)')
''')

md(r'''
### 8.7 Model family and weighting

* **XGBoost** (`hist`, native categorical support) on the same cached folds.
* **LightGBM multiclass** on the five `AdoptionSpeed` classes — risk = P(class 4), which uses the
  ordinal information in the other classes instead of collapsing them into 0.
* **Inverse-rescuer-size weights** — every rescuer contributes equal total weight, giving one-off
  rescuer listings (the weakest slice) more influence.
''')

code(r'''
def screen_xgboost(name, params=None):
    try:
        import xgboost as xgb
    except Exception as e:
        print('xgboost not available:', e)
        return None
    p = dict(n_estimators=2000, learning_rate=0.02, max_depth=5, min_child_weight=5,
             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist',
             enable_categorical=True, eval_metric='auc', early_stopping_rounds=100, n_jobs=-1)
    if params:
        p.update(params)
    def run(out_name, seeds):
        seeds = list(seeds)
        aucs, all_trees, rep_oofs, oof_by_seed = [], [], [], {}
        for s in seeds:
            oof = np.zeros(len(y))
            for f, (Xtr, Xva, i, j) in enumerate(fold_cache[s]):
                m = xgb.XGBClassifier(**p, random_state=s)
                m.fit(Xtr, y[i], eval_set=[(Xva, y[j])], verbose=False)
                oof[j] = m.predict_proba(Xva)[:, 1]
                all_trees.append(getattr(m, 'best_iteration', 0) + 1)
                if f == 0:
                    n_feat = Xtr.shape[1]
            aucs.append(roc_auc_score(y, oof))
            rep_oofs.append(oof)
            oof_by_seed[s] = oof
        OOF_STORE[out_name] = oof_by_seed
        record_result(out_name, seeds, aucs, all_trees, n_feat, 'XGBoost hist')
        return np.mean(rep_oofs, axis=0), aucs
    CONFIRM_FNS[name] = run
    run(name, SCREEN_SEEDS)

screen_xgboost('model: XGBoost hist depth 5')

def screen_multiclass(name):
    y5 = train.AdoptionSpeed.values
    def run(out_name, seeds):
        seeds = list(seeds)
        aucs, all_trees, rep_oofs, oof_by_seed = [], [], [], {}
        p = {**PARAMS_BASE, 'objective': 'multiclass', 'num_class': 5}
        for s in seeds:
            oof = np.zeros(len(y))
            for f, (Xtr, Xva, i, j) in enumerate(fold_cache[s]):
                m = lgb.LGBMClassifier(**p, random_state=s).fit(
                    Xtr, y5[i], eval_set=[(Xva, y5[j])], eval_metric='multi_logloss',
                    callbacks=[lgb.early_stopping(100, verbose=False)])
                oof[j] = m.predict_proba(Xva)[:, 4]
                all_trees.append(m.best_iteration_)
                if f == 0:
                    n_feat = Xtr.shape[1]
            aucs.append(roc_auc_score(y, oof))
            rep_oofs.append(oof)
            oof_by_seed[s] = oof
        OOF_STORE[out_name] = oof_by_seed
        record_result(out_name, seeds, aucs, all_trees, n_feat, '5-class softmax, P(speed=4)')
        return np.mean(rep_oofs, axis=0), aucs
    CONFIRM_FNS[name] = run
    run(name, SCREEN_SEEDS)

screen_multiclass('model: LightGBM multiclass P(speed=4)')

w_inv = 1.0 / train.RescuerID.map(rescuer_counts).values
screen('model: inverse-rescuer-size weights', weights=w_inv)
''')

md(r'''
### 8.8 Confirm the best candidates on all three seeds, blend, and summarise

`confirm()` re-runs the top three seed-42 experiments on seeds 42/43/44. The blend check rank-averages
OOF scores from the seed-42 screen (baseline + XGBoost + multiclass, whichever ran) — edit `blend_keys`
to test other combinations after reading the screen table. Download `experiments_results.csv` from the
Kaggle output and bring it back: any confirmed winner then gets moved into `app/features.py`, the
serving preprocessors are refit, and the golden test is regenerated.
''')

code(r'''
confirm(top_n=3)
''')

code(r'''
def blend_auc(keys, seeds=None, mode='rank'):
    seeds = list(seeds or SCREEN_SEEDS)
    aucs = []
    for s in seeds:
        parts = [OOF_STORE[k][s] for k in keys if k in OOF_STORE and s in OOF_STORE[k]]
        if len(parts) < 2:
            print('cannot blend', keys, 'on seed', s)
            return []
        parts = [pd.Series(p).rank(pct=True).values if mode == 'rank' else p for p in parts]
        aucs.append(roc_auc_score(y, np.mean(parts, axis=0)))
    return aucs

blend_keys = [k for k in ['baseline 108 features (cached)', 'model: XGBoost hist depth 5',
                          'model: LightGBM multiclass P(speed=4)'] if k in OOF_STORE]
if len(blend_keys) >= 2:
    b_aucs = blend_auc(blend_keys)
    if b_aucs:
        record_result('blend: ' + ' + '.join(k.replace('model: ', '') for k in blend_keys),
                      SCREEN_SEEDS, b_aucs, [0], 108, 'rank-average blend (screen)')
''')

md(r'''
### 8.9 Combine the confirmed winners and widen the rescuer profile

Section 8.8 confirmed three real signals beyond the 108-feature baseline: the rescuer snapshot
profile (+0.0106), multi-photo image PCs (+0.0038) and inverse-rescuer-size weighting (+0.0036), with
`min_child_samples=80` (+0.0034) and engineered features (+0.0025) close behind. This section combines
them, running every combination on **all three seeds** and the same rescuer folds.

It also tests a richer profile (`v2`): leave-one-out means (this listing excluded from its rescuer's
average), spread (std / min / max), shares (cats, group listings, paid fee, health issues, empty
description), breed diversity, and this listing's percentile rank inside the rescuer's catalog.

The paired table at the end compares each 3-seed result with the rescuer-profile model **per seed**
(same seed, same folds), which is less noisy than comparing levels. Treat anything that is not
consistently positive across seeds as noise.
''')

code(r'''
def rescuer_profile_features_v2(frame):
    """Richer snapshot aggregates (leave-one-out means, spread, shares, ranks); no labels used."""
    f = frame.reset_index(drop=True)
    words = f.Description.fillna('').str.split().str.len().astype(float).values
    tmp = pd.DataFrame({
        'RescuerID': f.RescuerID.values,
        'age': f.Age.astype(float).values, 'photos': f.PhotoAmt.astype(float).values,
        'desc': words, 'fee': f.Fee.astype(float).values, 'qty': f.Quantity.astype(float).values,
        'is_cat': (f.Type == 2).astype(float).values, 'is_group': (f.Quantity > 1).astype(float).values,
        'fee_pos': (f.Fee > 0).astype(float).values,
        'health_issue': (f.Health > 1).astype(float).values,
    })
    g = tmp.groupby('RescuerID', sort=False)
    n = g['age'].transform('size').values.astype(float)
    out = pd.DataFrame(index=np.arange(len(f)))
    for col in ['age', 'photos', 'desc', 'fee', 'qty']:
        mean = g[col].transform('mean').values
        out[f'rp2_mean_{col}'] = mean
        out[f'rp2_std_{col}'] = g[col].transform('std').values
        loo = np.where(n > 1, (mean * n - tmp[col].values) / np.maximum(n - 1, 1), np.nan)
        out[f'rp2_loo_diff_{col}'] = tmp[col].values - loo
    out['rp2_share_cat'] = g['is_cat'].transform('mean').values
    out['rp2_share_group'] = g['is_group'].transform('mean').values
    out['rp2_share_fee_pos'] = g['fee_pos'].transform('mean').values
    out['rp2_share_health_issue'] = g['health_issue'].transform('mean').values
    out['rp2_share_desc_empty'] = g['desc'].transform(lambda s: (s == 0).mean()).values
    out['rp2_min_age'] = g['age'].transform('min').values
    out['rp2_max_photos'] = g['photos'].transform('max').values
    out['rp2_max_desc'] = g['desc'].transform('max').values
    out['rp2_n_breeds'] = f.groupby('RescuerID')['Breed1'].transform('nunique').values
    out['rp2_age_rank'] = g['age'].rank(pct=True).values
    out['rp2_photos_rank'] = g['photos'].rank(pct=True).values
    out['rp2_desc_rank'] = g['desc'].rank(pct=True).values
    out['rp2_age_minus_min'] = tmp['age'].values - out['rp2_min_age'].values
    out['rp2_photos_gap_max'] = out['rp2_max_photos'].values - tmp['photos'].values
    out['rp2_age_over_mean'] = tmp['age'].values / (out['rp2_mean_age'].values + 1.0)
    out.index = frame.index
    return out

rp2_all = rescuer_profile_features_v2(train)
print('rescuer profile v2 features:', rp2_all.shape, 'NaN cols:', int(rp2_all.isna().any().sum()))

def combine_extras(*fns):
    def fn(Xtr, Xva, i, j):
        for f in fns:
            Xtr, Xva = f(Xtr, Xva, i, j)
        return Xtr, Xva
    return fn

def add_rp2(Xtr, Xva, i, j):
    return (pd.concat([Xtr, rp2_all.iloc[i].reset_index(drop=True)], axis=1),
            pd.concat([Xva, rp2_all.iloc[j].reset_index(drop=True)], axis=1))

W_INV = 1.0 / train.RescuerID.map(rescuer_counts).values
''')

code(r'''
def run_seeds(name, **kw):
    """Run one configuration on all three repeat seeds."""
    run_cached(name, fold_cache, seeds=EXP_SEEDS, **kw)

# --- richer snapshot profile
run_seeds('profile v2: richer snapshot profile', extra_fn=add_rp2,
          notes='30 profile v2 features (LOO means, std, ranks)')
run_seeds('profile v2: v1 + v2', extra_fn=combine_extras(add_rescuer_profile, add_rp2),
          notes='18 v1 + 30 v2 profile features')

# --- combinations of confirmed winners and cheap screens
run_seeds('combo: profile + engineered',
          extra_fn=combine_extras(add_rescuer_profile, add_engineered), notes='profile v1 + 37 engineered')
run_seeds('combo: profile + min_child 80', extra_fn=add_rescuer_profile,
          params=dict(min_child_samples=80), notes='profile v1 + min_child_samples=80')
run_seeds('combo: profile + inverse weights', extra_fn=add_rescuer_profile, weights=W_INV,
          notes='profile v1 + inverse-rescuer-size weights')
run_seeds('combo: profile + eng + min_child 80 + weights',
          extra_fn=combine_extras(add_rescuer_profile, add_engineered),
          params=dict(min_child_samples=80), weights=W_INV,
          notes='profile v1 + engineered + hp + weights')

# --- multi-photo image variants combined with the profile (if the cache from 8.6 is in memory)
HAS_MULTI = ('mX' in globals() and m_have.sum() > 100)

# Self-contained runner with optional sample weights: usable on any kernel state,
# whether or not run_custom() was redefined with the weights argument, and safe to re-run.
def run_custom_w(name, build_fold_fn, seeds=None, params=None, weights=None, notes=''):
    seeds = list(seeds or SCREEN_SEEDS)
    p = {**PARAMS_BASE, **(params or {})}
    aucs, all_trees, rep_oofs, oof_by_seed = [], [], [], {}
    for s in seeds:
        oof = np.zeros(len(y))
        for f, (_, _, i, j) in enumerate(fold_cache[s]):
            Xtr, Xva = build_fold_fn(s, f, i, j)
            n_feat = Xtr.shape[1]
            fit_kw = {'sample_weight': np.asarray(weights)[i]} if weights is not None else {}
            m = lgb.LGBMClassifier(**p, random_state=s).fit(
                Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                callbacks=[lgb.early_stopping(100, verbose=False)], **fit_kw)
            oof[j] = m.predict_proba(Xva)[:, 1]
            all_trees.append(m.best_iteration_)
        aucs.append(roc_auc_score(y, oof))
        rep_oofs.append(oof)
        oof_by_seed[s] = oof
    OOF_STORE[name] = oof_by_seed
    EXP_ROWS[:] = [r for r in EXP_ROWS if r['experiment'] != name]
    record_result(name, seeds, aucs, all_trees, n_feat, notes)
    return np.mean(rep_oofs, axis=0), aucs

if HAS_MULTI:
    def build_multi_profile(rp=None, eng=None):
        def build(seed, f, i, j):
            Xtr0, Xva0, _, _ = fold_cache[seed][f]
            cols_no_img = cols_without('img_pc')
            first_cols = [c for c in CACHED_COLS if c.startswith('img_pc')]
            pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(mX[i[m_have[i]]])
            cols = [f'img_m{k}' for k in range(N_IMAGE_PCS)]
            A = pca.transform(np.nan_to_num(mX[i], nan=0.0)) * m_have[i, None]
            B = pca.transform(np.nan_to_num(mX[j], nan=0.0)) * m_have[j, None]
            tr = [Xtr0[cols_no_img].reset_index(drop=True), Xtr0[first_cols].reset_index(drop=True)]
            va = [Xva0[cols_no_img].reset_index(drop=True), Xva0[first_cols].reset_index(drop=True)]
            if rp is not None:
                tr.append(rp.iloc[i].reset_index(drop=True))
                va.append(rp.iloc[j].reset_index(drop=True))
            if eng is not None:
                tr.append(eng.iloc[i].reset_index(drop=True))
                va.append(eng.iloc[j].reset_index(drop=True))
            tr.append(pd.DataFrame(A, columns=cols, dtype=np.float32))
            va.append(pd.DataFrame(B, columns=cols, dtype=np.float32))
            return pd.concat(tr, axis=1), pd.concat(va, axis=1)
        return build

    run_custom_w('combo: profile + multi-photo', build_multi_profile(rp=rp_all), seeds=EXP_SEEDS,
                 notes='profile v1 + first-photo + mean4 photos, PCA32')
    run_custom_w('combo: profile + eng + hp80 + weights + multi-photo',
                 build_multi_profile(rp=rp_all, eng=eng_all), seeds=EXP_SEEDS,
                 params=dict(min_child_samples=80), weights=W_INV,
                 notes='all confirmed pieces together')
else:
    print('multi-photo cache not in memory - run Section 8.6 first to test the multi-photo combo')
''')

code(r'''
def run_xgb_custom(name, build_fold_fn, seeds=None, params=None, notes=''):
    try:
        import xgboost as xgb
    except Exception as e:
        print('xgboost not available:', e)
        return
    seeds = list(seeds or SCREEN_SEEDS)
    p = dict(n_estimators=2000, learning_rate=0.02, max_depth=5, min_child_weight=5,
             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist',
             enable_categorical=True, eval_metric='auc', early_stopping_rounds=100, n_jobs=-1)
    if params:
        p.update(params)
    aucs, all_trees, rep_oofs, oof_by_seed = [], [], [], {}
    for s in seeds:
        oof = np.zeros(len(y))
        for f, (_, _, i, j) in enumerate(fold_cache[s]):
            Xtr, Xva = build_fold_fn(s, f, i, j)
            m = xgb.XGBClassifier(**p, random_state=s)
            m.fit(Xtr, y[i], eval_set=[(Xva, y[j])], verbose=False)
            oof[j] = m.predict_proba(Xva)[:, 1]
            all_trees.append(getattr(m, 'best_iteration', 0) + 1)
            n_feat = Xtr.shape[1]
        aucs.append(roc_auc_score(y, oof))
        rep_oofs.append(oof)
        oof_by_seed[s] = oof
    OOF_STORE[name] = oof_by_seed
    record_result(name, seeds, aucs, all_trees, n_feat, notes or 'XGBoost hist')

def _profile_folds(seed, f, i, j):
    Xtr0, Xva0, _, _ = fold_cache[seed][f]
    return (pd.concat([Xtr0, rp_all.iloc[i].reset_index(drop=True)], axis=1),
            pd.concat([Xva0, rp_all.iloc[j].reset_index(drop=True)], axis=1))

run_xgb_custom('combo: profile + XGBoost', _profile_folds, seeds=EXP_SEEDS,
               notes='profile v1 + XGBoost hist depth 5')

def blend_scores(keys, seeds):
    out = []
    for s in seeds:
        if not all(k in OOF_STORE and s in OOF_STORE[k] for k in keys):
            return None
        parts = [pd.Series(OOF_STORE[k][s]).rank(pct=True).values for k in keys]
        out.append(roc_auc_score(y, np.mean(parts, axis=0)))
    return out

blend_specs = {
    'blend: profile-LGBM + profile-XGB': [
        'combo: profile + eng + min_child 80 + weights', 'combo: profile + XGBoost'],
    'blend: profile-LGBM + profile-XGB + base-LGBM': [
        'combo: profile + eng + min_child 80 + weights', 'combo: profile + XGBoost',
        'baseline 108 features (cached)'],
}
for bname, keys in blend_specs.items():
    b_aucs = blend_scores(keys, EXP_SEEDS)
    if b_aucs:
        record_result(bname, EXP_SEEDS, b_aucs, [0], 0, 'rank-average blend of 3-seed OOFs')
''')

md(r'''
### 8.10 Final confirmation: clean combinations and blends

Section 8.9 pinned down what genuinely helps once the rescuer profile is in the model:

* **profile + engineered** — 0.7995 ± 0.0018; paired vs profile **+0.0050 ± 0.0012**, positive on all
  three seeds. (37 listing/description features, no labels, computable from the listing alone.)
* **profile + multi-photo** — 0.7973 ± 0.0015; paired **+0.0028 ± 0.0012**, positive on all three seeds.
* **profile + XGBoost** — 0.7962 ± 0.0015; paired **+0.0017 ± 0.0010** (two seeds clearly positive).
* **not additive**: `min_child_samples=80` (+0.0003), inverse-rescuer weights (−0.0059), profile v2
  (−0.0004, sd 0.0005). Leave them out.
* the best blend so far (`profile-LGBM + profile-XGB`, 0.8019 ± 0.0013) used the *weaker* LGBM
  (`profile + eng + hp80 + weights`, 0.7943), so it has not yet been tried with the stronger
  `profile + engineered` member or with XGBoost trained on the same enriched features.

This section runs the missing clean fits on all three seeds (LGBM: `profile+engineered+multi-photo`;
XGBoost: `profile+engineered` and `profile+engineered+multi-photo`) and then sweeps blends of the
stored OOFs, scored two ways: **rank-average** (what §Sections 8.8/8.9 used) and **probability-average**.
Probability averaging is computed row-by-row, so it can be served as the average of two model
outputs; rank averaging depends on the rest of the scoring batch. Treat the two as separate
candidates — a blend is only worth shipping if it beats its best single member on *every* seed.

Short names: `p` = rescuer profile, `e` = engineered listing/description features, `m` = multi-photo
image PCs (mean of up to 4 photos).
''')

code(r'''
HAS_MULTI = ('mX' in globals() and m_have.sum() > 100)

def build_multi_fold(extra_fns=()):
    """Cached 108 features + multi-photo PCA32 (+ extra feature fns), same column layout as 8.9."""
    def build(seed, f, i, j):
        Xtr0, Xva0, _, _ = fold_cache[seed][f]
        cols_no_img = cols_without('img_pc')
        first_cols = [c for c in CACHED_COLS if c.startswith('img_pc')]
        pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(mX[i[m_have[i]]])
        cols = [f'img_m{k}' for k in range(N_IMAGE_PCS)]
        A = pca.transform(np.nan_to_num(mX[i], nan=0.0)) * m_have[i, None]
        B = pca.transform(np.nan_to_num(mX[j], nan=0.0)) * m_have[j, None]
        Xtr = pd.concat([Xtr0[cols_no_img].reset_index(drop=True),
                         Xtr0[first_cols].reset_index(drop=True)], axis=1)
        Xva = pd.concat([Xva0[cols_no_img].reset_index(drop=True),
                         Xva0[first_cols].reset_index(drop=True)], axis=1)
        for fn in extra_fns:
            Xtr, Xva = fn(Xtr, Xva, i, j)
        Xtr = pd.concat([Xtr, pd.DataFrame(A, columns=cols, dtype=np.float32)], axis=1)
        Xva = pd.concat([Xva, pd.DataFrame(B, columns=cols, dtype=np.float32)], axis=1)
        return Xtr, Xva
    return build

def _xgb_profile_eng_folds(seed, f, i, j):
    Xtr0, Xva0, _, _ = fold_cache[seed][f]
    return combine_extras(add_rescuer_profile, add_engineered)(Xtr0, Xva0, i, j)

# --- clean single models, all three seeds
run_xgb_custom('combo: profile + engineered + XGBoost', _xgb_profile_eng_folds, seeds=EXP_SEEDS,
               notes='profile v1 + 37 engineered + XGBoost hist depth 5')
if HAS_MULTI:
    run_custom_w('combo: profile + engineered + multi-photo',
                 build_multi_fold((add_rescuer_profile, add_engineered)), seeds=EXP_SEEDS,
                 notes='profile v1 + 37 engineered + mean4 photos, PCA32')
    run_xgb_custom('combo: profile + engineered + multi-photo + XGBoost',
                   build_multi_fold((add_rescuer_profile, add_engineered)), seeds=EXP_SEEDS,
                   notes='profile v1 + 37 engineered + mean4 photos, PCA32, XGBoost hist depth 5')
else:
    print('multi-photo cache not in memory - skipping the multi-photo single-model fits')
''')

code(r'''
# --- blend sweep over stored 3-seed OOFs: rank-average vs probability-average (no new fits)
def blend_auc_mode(keys, seeds=None, mode='rank'):
    seeds = list(seeds or EXP_SEEDS)
    out = []
    for s in seeds:
        if not all(k in OOF_STORE and s in OOF_STORE[k] for k in keys):
            return None
        parts = [np.asarray(OOF_STORE[k][s], dtype=float) for k in keys]
        if mode == 'rank':
            parts = [pd.Series(p).rank(pct=True).values for p in parts]
        out.append(roc_auc_score(y, np.mean(parts, axis=0)))
    return out

_KEYS = {
    'LGBM(pe)': 'combo: profile + engineered',
    'LGBM(pem)': 'combo: profile + engineered + multi-photo',
    'XGB(p)': 'combo: profile + XGBoost',
    'XGB(pe)': 'combo: profile + engineered + XGBoost',
    'XGB(pem)': 'combo: profile + engineered + multi-photo + XGBoost',
    'base-LGBM': 'baseline 108 features (cached)',
}
BLEND_GRID = [
    ('LGBM(pe)+XGB(p)', ['LGBM(pe)', 'XGB(p)']),
    ('LGBM(pe)+XGB(pe)', ['LGBM(pe)', 'XGB(pe)']),
    ('LGBM(pem)+XGB(p)', ['LGBM(pem)', 'XGB(p)']),
    ('LGBM(pem)+XGB(pe)', ['LGBM(pem)', 'XGB(pe)']),
    ('LGBM(pem)+XGB(pem)', ['LGBM(pem)', 'XGB(pem)']),
    ('LGBM(pem)+XGB(p)+XGB(pe)', ['LGBM(pem)', 'XGB(p)', 'XGB(pe)']),
    ('LGBM(pe)+XGB(p)+base-LGBM', ['LGBM(pe)', 'XGB(p)', 'base-LGBM']),
]

blend_rows = []
for label, short_keys in BLEND_GRID:
    keys = [_KEYS[k] for k in short_keys]
    for mode in ('rank', 'prob'):
        aucs = blend_auc_mode(keys, EXP_SEEDS, mode=mode)
        if aucs is None:
            print(f'skip blend({mode}): {label} (member OOF missing)')
            continue
        bname = f'blend({mode}): {label}'
        EXP_ROWS[:] = [r for r in EXP_ROWS if r['experiment'] != bname]
        record_result(bname, EXP_SEEDS, aucs, [0], 0, f'{mode}-average blend of 3-seed OOFs')
        blend_rows.append({'blend': label, 'mode': mode,
                           'mean_auc': round(float(np.mean(aucs)), 4),
                           'sd_auc': round(float(np.std(aucs)), 4),
                           'delta_vs_baseline': round(float(np.mean(aucs) - 0.7836), 4),
                           'seed_aucs': ', '.join(f'{a:.4f}' for a in aucs)})

if blend_rows:
    display(pd.DataFrame(blend_rows).sort_values('mean_auc', ascending=False)
            .style.hide(axis='index')
            .format({'mean_auc': '{:.4f}', 'sd_auc': '{:.4f}', 'delta_vs_baseline': '{:+.4f}'})
            .set_caption('Blend sweep (baseline this run = 0.7836)'))
''')

code(r'''
# paired per-seed comparison against the rescuer-profile reference (same seeds / same folds)
_now = pd.DataFrame(EXP_ROWS).drop_duplicates('experiment', keep='last')
_conf = _now[_now.seeds == '+'.join(map(str, EXP_SEEDS))].sort_values('mean_auc', ascending=False)
_ref_key = 'feat: + rescuer snapshot profile [confirmed]'
if _ref_key not in OOF_STORE and len(_conf):
    _ref_key = _conf.experiment.iloc[0]
rows = []
if _ref_key in OOF_STORE:
    for nm in _conf.experiment:
        if nm == _ref_key or nm not in OOF_STORE:
            continue
        if not all(s in OOF_STORE[nm] and s in OOF_STORE[_ref_key] for s in EXP_SEEDS):
            continue
        d = [roc_auc_score(y, OOF_STORE[nm][s]) - roc_auc_score(y, OOF_STORE[_ref_key][s])
             for s in EXP_SEEDS]
        rows.append({'experiment': nm,
                     'mean_auc': float(_conf.loc[_conf.experiment == nm, 'mean_auc'].iloc[0]),
                     'paired_delta_vs_ref': round(float(np.mean(d)), 4),
                     'paired_sd': round(float(np.std(d)), 4),
                     'seed_deltas': ', '.join(f'{v:+.4f}' for v in d)})
    print('Paired comparison against:', _ref_key)
    if rows:
        display(pd.DataFrame(rows).style.hide(axis='index').format(
            {'mean_auc': '{:.4f}', 'paired_delta_vs_ref': '{:+.4f}', 'paired_sd': '{:.4f}'}))
    else:
        print('no other 3-seed experiments to compare yet')
else:
    print('reference model not found in OOF_STORE')
''')

code(r'''
res_df = pd.DataFrame(EXP_ROWS).drop_duplicates('experiment', keep='last')
res_df = res_df.sort_values(['seeds', 'mean_auc'], ascending=[True, False]).reset_index(drop=True)
res_df.to_csv(RESULTS_PATH, index=False)
print('\nAll experiments (saved to ' + RESULTS_PATH + '):')
display(res_df.style.hide(axis='index').format(
    {'mean_auc': '{:.4f}', 'sd_auc': '{:.4f}', 'delta_vs_base': '{:+.4f}'}, na_rep=''))

_conf = res_df[res_df.seeds == '+'.join(map(str, EXP_SEEDS))].sort_values('mean_auc', ascending=False)
_single = _conf[~_conf.experiment.str.startswith('blend(')]
if len(_single) and _single.mean_auc.iloc[0] > BASELINE_REF[0] + BASELINE_REF[1]:
    _best = _single.iloc[0]
    print(f'Best confirmed single model: {_best.experiment}  AUC {_best.mean_auc:.4f} +/- '
          f'{_best.sd_auc:.4f}  (delta {_best.delta_vs_base:+.4f})')
    print('If this holds, bring experiments_results.csv back to update app/features.py, refit')
    print('model_bundle/preprocessors.joblib, and regenerate the golden test.')
else:
    print('No confirmed single model beats the baseline by more than one sd yet - inspect the screen rows,')
    print('then call confirm(names=[...]) for any promising ones.')
if len(_conf) and _conf.experiment.iloc[0].startswith('blend('):
    _b = _conf.iloc[0]
    print(f'Best blend (not shipped): {_b.experiment}  AUC {_b.mean_auc:.4f} +/- {_b.sd_auc:.4f} - '
          'keep the single model unless the blend beats it on every seed.')
''')

md(r'''
**Outcome on Kaggle (Tesla T4, seeds 42/43/44):** the best single model is
`combo: profile + engineered + multi-photo + XGBoost` at **0.8024 ± 0.0010** (658 trees, 195
features), +0.0185 vs the 108-feature baseline. The best blends average LGBM(pem) and XGB(pem) for
0.8030 ± 0.0014 — only +0.0006 mean with overlapping sd, at the cost of two boosters and messier
reasons. **Ship the single XGBoost.** The next two sections build the deployable model and the
reason example from that configuration.
''')

md(r'''
## 9. What it costs to run

The deployment representation uses the winning single XGBoost from Section 8.10 on **195 features**:
listing facts, sentiment, Vision labels/colours, TF-IDF/SVD 20, first-photo PCA 32, rescuer snapshot
profile (18), engineered listing/description features (37) and mean-of-up-to-4-photos PCA 32. The
unsupervised transforms (TF-IDF/SVD, image PCA, multi-photo PCA) and frequency maps are fit on all
training data (no labels involved); the rescuer profile is aggregated from the snapshot's listing
content. The saved model is one XGBoost JSON file (~2 MB); scoring is a small histogram booster on CPU.
This cell selects the best confirmed single model (falling back to the next best if the multi-photo
cache is unavailable), refits the transforms on all training rows, trains with the tree count from
grouped CV, and prints the monthly inference budget for 1,000 active users.
''')

code(r'''
# ---- deployment representation: fit unsupervised transforms on all training data
import xgboost as xgb

_res = pd.DataFrame(EXP_ROWS).drop_duplicates('experiment', keep='last')
_conf3 = _res[_res.seeds == '+'.join(map(str, EXP_SEEDS))]
FINAL_EXP = 'combo: profile + engineered + multi-photo + XGBoost'
if FINAL_EXP not in set(_conf3.experiment) or FINAL_EXP not in OOF_STORE:
    FINAL_EXP = 'combo: profile + engineered + XGBoost'
if FINAL_EXP not in set(_conf3.experiment) or FINAL_EXP not in OOF_STORE:
    FINAL_EXP = 'combo: profile + XGBoost'
assert FINAL_EXP in OOF_STORE, 'run the Section 8.10 XGBoost experiments first'
use_multi = FINAL_EXP.endswith('multi-photo + XGBoost')
_final_row = _conf3.loc[_conf3.experiment == FINAL_EXP].iloc[0]
_final_oofs = [OOF_STORE[FINAL_EXP][s] for s in EXP_SEEDS]
_final_aucs = [roc_auc_score(y, o) for o in _final_oofs]
final_oof = np.mean(_final_oofs, axis=0)
final_auc, final_sd = float(np.mean(_final_aucs)), float(np.std(_final_aucs))
n_trees = int(round(_final_row.mean_trees))
print(f'deploying: {FINAL_EXP}  |  AUC {final_auc:.4f} +/- {final_sd:.4f}  |  trees {n_trees}')

# text representation
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
A = vec.fit_transform(texts)
svd_full = TruncatedSVD(n_components=N_TEXT_SVDS, random_state=SEED).fit(A)
parts = [base.reset_index(drop=True), sent.reset_index(drop=True), meta.reset_index(drop=True),
         pd.DataFrame(svd_full.transform(A), columns=[f'txt_svd{k}' for k in range(N_TEXT_SVDS)])]

# first-photo embedding PCA
if img_have.sum() > 100:
    pca_full = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(img_X[img_have])
    PCs = pca_full.transform(np.nan_to_num(img_X, nan=0.0)) * img_have[:, None]
    parts.append(pd.DataFrame(PCs, columns=[f'img_pc{k}' for k in range(N_IMAGE_PCS)]))

# rescuer snapshot profile + engineered features (already computed in Sections 8.2/8.3)
parts += [rp_all.reset_index(drop=True), eng_all.reset_index(drop=True)]

# multi-photo embedding PCA (mean of up to 4 photos)
if use_multi:
    assert HAS_MULTI, 'multi-photo embeddings are needed for the final configuration'
    pca_multi = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(mX[m_have])
    M = pca_multi.transform(np.nan_to_num(mX, nan=0.0)) * m_have[:, None]
    parts.append(pd.DataFrame(M, columns=[f'img_m{k}' for k in range(N_IMAGE_PCS)], dtype=np.float32))

X_full = pd.concat(parts, axis=1)
_expected_cols = 76 + (32 if img_have.sum() > 100 else 0) + 18 + 37 + (32 if use_multi else 0)
assert X_full.shape[1] == _expected_cols, (X_full.shape, _expected_cols)
print('full-train feature matrix:', X_full.shape)

# train final model on all rows with fixed tree count from grouped CV
XGB_FINAL_PARAMS = dict(n_estimators=n_trees, learning_rate=0.02, max_depth=5, min_child_weight=5,
                        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist',
                        enable_categorical=True, eval_metric='auc', n_jobs=-1)
final = xgb.XGBClassifier(**XGB_FINAL_PARAMS, random_state=SEED).fit(X_full, y, verbose=False)
booster = final.get_booster()
assert booster.num_boosted_rounds() == n_trees
model_path = os.path.join(WORK, 'long_stay_model.json')
booster.save_model(model_path)
size_kb = os.path.getsize(model_path) / 1024

# out-of-fold ranking for the artifact (same listing order as train)
pd.DataFrame({'PetID': train.PetID, 'long_stay': y, 'risk_oof': final_oof}).to_csv(
    os.path.join(WORK, 'long_stay_risk_oof.csv'), index=False)

# calibration deciles from the final grouped OOF
dec = pd.qcut(final_oof, 10, labels=False, duplicates='drop')
final_dec = (pd.DataFrame({'decile': dec + 1, 'actual': y, 'predicted': final_oof})
             .groupby('decile').agg(listings=('actual', 'size'), actual=('actual', 'mean'),
                                    predicted=('predicted', 'mean')))
final_dec[['actual', 'predicted']] *= 100

# latency: same path as serving (DMatrix build + predict on 1,000 rows)
sample = X_full.sample(1000, random_state=0)
def _score_sample(X):
    return booster.predict(xgb.DMatrix(X, enable_categorical=True))
_score_sample(sample)
t0 = time.perf_counter()
for _ in range(20):
    _score_sample(sample)
per_1000_ms = (time.perf_counter() - t0) / 20 * 1000
per_listing_ms = per_1000_ms / 1000

print(f'model: XGBoost {n_trees} trees, {size_kb:.0f} KB on disk')
print(f'scoring 1,000 listings: {per_1000_ms:.1f} ms  ({per_listing_ms * 1000:.0f} microseconds per listing)')

# monthly budget: 1,000 active users, each triggering 20 scorings a month
scores_per_month = 1000 * 20
print(f'1,000 active users x 20 scorings/month = {scores_per_month:,} scorings '
      f'= {scores_per_month * per_listing_ms / 1000:.1f} s of CPU per month')

gain = booster.get_score(importance_type='total_gain')
gain_pct = pd.Series({c: float(gain.get(c, 0.0)) for c in X_full.columns})
gain_pct = (gain_pct / gain_pct.sum() * 100).sort_values(ascending=False)
print('\nmost useful features (share of total split gain):')
print(gain_pct.head(10).round(1).to_string())

bundle = {
    'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'model_file': os.path.basename(model_path),
    'model_type': 'xgboost.XGBClassifier (hist, categorical state)',
    'features': X_full.columns.tolist(),
    'params': {k: v for k, v in XGB_FINAL_PARAMS.items() if k not in ('n_jobs',)},
    'n_trees': n_trees,
    'grouped_cv_auc': round(final_auc, 4),
    'grouped_cv_auc_sd': round(final_sd, 4),
    'repeats': [int(s) for s in REPEAT_SEEDS],
    'random_cv_auc': float(auc_random),
    'calibration_deciles': {str(int(k)): {'listings': int(v['listings']),
                                           'actual': round(float(v['actual']), 3),
                                           'predicted': round(float(v['predicted']), 3)}
                            for k, v in final_dec.iterrows()},
    'latency_ms_per_1000': round(per_1000_ms, 2),
    'size_kb': round(size_kb, 1),
    'note': 'Single XGBoost on 195 features (listing + sentiment + Vision + TF-IDF SVD + first-photo PCA + rescuer profile + engineered + mean4-photo PCA). Rank listings by risk; show reasons; do not treat the score as a precise probability.',
}
with open(os.path.join(WORK, 'risk_bundle.json'), 'w') as f:
    json.dump(bundle, f, indent=2, default=str)
print('\nsaved', os.path.join(WORK, 'risk_bundle.json'))
''')

md(r'''
## 10. Why a listing is high risk (what the app shows)

TreeSHAP contributions come free from XGBoost's booster (`pred_contribs=True`): the 195 feature
contributions (plus the bias) sum to the model margin for that listing. The app turns the largest
contributions into short reasons next to the score, so a rescuer sees *why* a pet is flagged instead
of an unexplained number. Below is the riskiest listing under the final model's grouped out-of-fold
scores (using the same `booster` trained in Section 9).
''')

code(r'''
REASON_LABELS = {
    'dog': 'dog', 'age_months': 'age in months', 'mixed_breed': 'mixed breed',
    'two_breeds': 'two breeds listed', 'gender': 'gender code', 'maturity_size': 'maturity size',
    'fur_length': 'fur length', 'vaccinated': 'vaccinated flag', 'dewormed': 'dewormed flag',
    'sterilized': 'sterilised flag', 'health': 'health code', 'quantity': 'animals in the listing',
    'fee': 'adoption fee (RM)', 'state': 'state', 'photos': 'photos in the listing',
    'videos': 'videos in the listing', 'n_colors': 'number of colours', 'has_name': 'has a name',
    'desc_words': 'description length (words)', 'rescuer_listings': 'listings posted by this rescuer',
    'mentions_spay_neuter': 'description mentions spay/neuter', 'mentions_vet': 'description mentions vet care',
    'sent_has_sentiment': 'sentiment available', 'sent_doc_score': 'description sentiment score',
    'sent_doc_magnitude': 'sentiment strength', 'sent_n_sentences': 'sentences in description',
    'sent_min_sentence_score': 'most negative sentence', 'sent_mean_sentence_score': 'mean sentence sentiment',
    'sent_max_sentence_score': 'most positive sentence',
    'sent_mean_sentence_magnitude': 'mean sentence sentiment strength',
    'sent_n_entities': 'named entities in description', 'sent_mean_entity_salience': 'mean entity salience',
    'sent_n_entity_types': 'entity types', 'sent_is_english': 'description detected as English',
    'meta_n_labels': 'Vision labels count', 'meta_sum_label_score': 'sum Vision label scores',
    'meta_max_label_score': 'top Vision label score', 'meta_n_labels_hi': 'high-confidence Vision labels',
    'meta_has_dog_label': 'photo looks like a dog', 'meta_has_cat_label': 'photo looks like a cat',
    'meta_n_colors': 'dominant colours count', 'meta_color_red': 'average red',
    'meta_color_green': 'average green', 'meta_color_blue': 'average blue',
    'meta_color_brightness': 'photo brightness', 'meta_dom_red': 'dominant red',
    'meta_dom_green': 'dominant green', 'meta_dom_blue': 'dominant blue',
    'meta_dom_color_score': 'dominant colour confidence', 'meta_dom_pixel_fraction': 'dominant colour area',
    'meta_n_crop_hints': 'crop hints count', 'meta_crop_confidence': 'crop hint confidence',
    'meta_crop_importance': 'crop hint importance', 'meta_crop_width': 'crop hint width',
    'meta_crop_height': 'crop hint height', 'meta_crop_area': 'crop hint area',
    'rp_n': 'listings by this rescuer in the snapshot',
    'rp_mean_has_photo': "rescuer's share of listings with a photo",
    'rp_mean_PhotoAmt': "rescuer's average photo count",
    'rp_mean_Age': "rescuer's average pet age",
    'rp_mean_is_dog': "rescuer's share of dogs",
    'rp_mean_mixed': "rescuer's share of mixed breeds",
    'rp_mean_Fee': "rescuer's average fee (RM)",
    'rp_mean_Quantity': "rescuer's average animals per listing",
    'rp_mean_desc_words': "rescuer's average description length",
    'rp_mean_steril_yes': "rescuer's share sterilised",
    'rp_mean_vacc_yes': "rescuer's share vaccinated",
    'rp_mean_has_name': "rescuer's share with a name",
    'rp_max_age': 'oldest pet age for this rescuer',
    'rp_min_photos': 'fewest photos on a rescuer listing',
    'rp_n_states': 'states this rescuer lists in',
    'rp_age_minus_mean': "this pet's age vs rescuer average",
    'rp_photos_minus_mean': "this listing's photos vs rescuer average",
    'rp_desc_minus_mean': 'this description length vs rescuer average',
    'e_is_free': 'free adoption', 'e_is_group': 'group listing',
    'e_fee_per_animal': 'fee per animal', 'e_photos_per_animal': 'photos per animal',
    'e_no_photo': 'no photos', 'e_one_photo': 'exactly one photo', 'e_log_age': 'log age',
    'e_log_rescuer_listings': 'log listings by rescuer', 'e_rescuer_single': 'rescuer has one listing',
    'e_care_yes': 'number of care flags yes', 'e_care_unknown': 'care flags unknown',
    'e_not_vaccinated': 'not vaccinated', 'e_not_dewormed': 'not dewormed',
    'e_not_sterilized': 'not sterilised', 'e_health_issue': 'health issue noted',
    'e_state_freq': 'frequency of this state in training',
    'e_breed_freq': 'frequency of this breed in training', 'e_name_len': 'name length',
    'e_desc_chars': 'description characters', 'e_desc_words_calc': 'description words',
    'e_desc_avg_word_len': 'average word length', 'e_desc_digits': 'digits in description',
    'e_desc_exclaim': 'exclamation marks', 'e_desc_question': 'question marks',
    'e_desc_newlines': 'line breaks', 'e_desc_upper_ratio': 'uppercase ratio',
    'e_desc_non_ascii': 'non-ASCII characters', 'e_kw_contact': 'contact details in description',
    'e_kw_urgent': 'urgent wording', 'e_kw_free': 'mentions "free"', 'e_kw_adopt': 'mentions "adopt"',
    'e_kw_kitten': 'mentions "kitten"', 'e_kw_puppy': 'mentions "puppy"',
    'e_kw_kids': 'mentions kids/family', 'e_kw_litter': 'mentions litter/siblings',
    'e_kw_indoor': 'mentions indoor/apartment', 'e_kw_pure': 'mentions pure breed/pedigree',
}
for _k in range(N_TEXT_SVDS):
    REASON_LABELS[f'txt_svd{_k}'] = f'description text pattern {_k}'
for _k in range(N_IMAGE_PCS):
    REASON_LABELS[f'img_pc{_k}'] = f'first-photo appearance pattern {_k}'
    REASON_LABELS[f'img_m{_k}'] = f'multi-photo appearance pattern {_k}'

idx = int(np.argmax(final_oof))
contrib = booster.predict(xgb.DMatrix(X_full.iloc[[idx]], enable_categorical=True), pred_contribs=True)[0]
values = X_full.iloc[idx]
order = np.argsort(-np.abs(contrib[:-1]))[:6]
print(f'listing {train.PetID.iloc[idx]}  |  risk score {final_oof[idx]:.2f}  |  long-stay {y[idx]}')
for k in order:
    name = X_full.columns[k]
    print(f'  {REASON_LABELS.get(name, name):<46} value {values[k]!s:>8}   contribution {contrib[k]:+.3f}')
''')

md(r'''
## 11. What the product does with this

The model output is a **risk ranking with reasons**, not an adoption verdict:

* **Donor side** — the sponsorship feed orders pets by predicted risk, so a donation goes to the
  animals most likely to wait. Top-decile pets are long-stay roughly twice as often as the base rate,
  which is the whole value of the ranking.
* **Rescuer side** — a to-do queue sorted by risk, with the reasons above: fix the missing photo, add
  a description, note that the rescuer has few listings. One-off rescuers, who need the most help,
  get the simplest flow.
* **Shelter partners** — aggregate risk by state or account to target campaigns where the need is
  concentrated.
* **Attention** — the photo embedding, not the 12 flags, is what relates to how much attention a
  photo gets, so photo feedback needs an image model.

**Honest limits** to state in the writeup: the score is a ranking first and a probability second; it
is weakest for one-off rescuers, older pets and no-photo listings; and the associations are from
2018–19 Malaysian listings, so the product should present them as guidance, not causal claims.

**Artifacts in `/kaggle/working`**: `long_stay_model.json`, `risk_bundle.json`, `long_stay_risk_oof.csv`,
`train_json_features.csv`, photo embedding caches.
''')

code(r'''
saved = ['long_stay_model.json', 'risk_bundle.json', 'long_stay_risk_oof.csv', 'train_json_features.csv']
print('artifacts in', WORK + ':')
for name in saved:
    path = os.path.join(WORK, name)
    if os.path.exists(path):
        print(f'  {name:<32} {os.path.getsize(path) / 1024:>8.0f} KB')
print('\nablation summary:')
print(ablation_df.round(4).to_string(index=False))
''')

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(c) if kind == 'md' else nbf.v4.new_code_cell(c) for kind, c in cells]
nb.metadata = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.11'},
}
with open(OUT, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f'wrote {OUT} with {len(cells)} cells')
