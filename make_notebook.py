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
    print('compute      :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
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
Vision metadata file per photo (98% of listings have the first photo's). Parsing takes a couple of
minutes once; the result is cached to CSV.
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

def first_metadata_path(meta_dir, pet_id):
    first = os.path.join(meta_dir, f'{pet_id}-1.json')
    if os.path.exists(first):
        return first
    cands = sorted(glob.glob(os.path.join(meta_dir, f'{pet_id}-*.json')))
    return cands[0] if cands else None

if os.path.exists(JSON_CACHE) and not RECOMPUTE:
    jf = pd.read_csv(JSON_CACHE)
    print('loaded cached JSON features:', jf.shape)
elif os.path.isdir(SENT_DIR) and os.path.isdir(META_DIR):
    t0 = time.time()
    rows = []
    for k, pet_id in enumerate(train.PetID):
        s = sentiment_features(os.path.join(SENT_DIR, f'{pet_id}.json')) or {'sent_has_sentiment': 0}
        mpath = first_metadata_path(META_DIR, pet_id)
        m = metadata_features(mpath) if mpath else {'meta_has_metadata': 0}
        row = {'PetID': pet_id}
        row.update(s)
        row.update(m)
        rows.append(row)
        if (k + 1) % 3000 == 0:
            print(f'  parsed {k + 1:,}/{len(train):,} listings ({time.time() - t0:.0f}s)', flush=True)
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
    from PIL import Image
    from torchvision import transforms
    try:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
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
    for p in model.parameters():
        p.requires_grad_(False)
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return model, transform, device

def embed_photos(items, batch=64):
    """items: list of (id, image_path). Returns (ids, float32 [n, 1280])."""
    import torch
    from PIL import Image
    loaded = _load_backbone()
    if loaded is None:
        return [], np.zeros((0, 1280), np.float32)
    model, transform, device = loaded
    ids, out, buf_ids, buf = [], [], [], []
    t0 = time.time()

    def flush():
        nonlocal buf, buf_ids
        if not buf:
            return
        with torch.inference_mode():
            emb = model(torch.stack(buf).to(device)).cpu().numpy().astype(np.float32)
        out.append(emb)
        ids.extend(buf_ids)
        buf, buf_ids = [], []

    for k, (item_id, path) in enumerate(items):
        try:
            with Image.open(path) as im:
                buf.append(transform(im.convert('RGB')))
        except Exception:
            continue
        buf_ids.append(item_id)
        if len(buf) >= batch:
            flush()
        if (k + 1) % 2000 == 0:
            print(f'  {k + 1:,}/{len(items):,} photos, {(k + 1) / max(time.time() - t0, 1e-6):.1f}/s', flush=True)
    flush()
    X = np.concatenate(out) if out else np.zeros((0, 1280), np.float32)
    print(f'  embedded {len(ids):,}/{len(items):,} in {time.time() - t0:.0f}s on {device}')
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
## 6. What it costs to run

The deployment representation uses the same features with the unsupervised transforms fit on all
training data (no labels involved). The saved model is a single text file; scoring is a handful of
small trees per listing on a CPU. The cell also prints the monthly inference budget for 1,000
active users, which is what the hackathon's cost criterion asks for.
''')

code(r'''
# ---- deployment representation (fit TF-IDF/SVD and image PCA on all training data)
X_full = pd.concat([base.reset_index(drop=True), sent.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
A = vec.fit_transform(texts)
svd_full = TruncatedSVD(n_components=N_TEXT_SVDS, random_state=SEED).fit(A)
X_full = pd.concat([X_full, pd.DataFrame(svd_full.transform(A), columns=[f'txt_svd{k}' for k in range(N_TEXT_SVDS)])], axis=1)

if img_have.sum() > 100:
    pca_full = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(img_X[img_have])
    PCs = np.zeros((len(train), N_IMAGE_PCS), np.float32)
    PCs[img_have] = pca_full.transform(np.nan_to_num(img_X[img_have], nan=0.0))
    X_full = pd.concat([X_full, pd.DataFrame(PCs, columns=[f'img_pc{k}' for k in range(N_IMAGE_PCS)])], axis=1)

n_trees = int(round(tree_counts[best_name]))
final = lgb.LGBMClassifier(**{**PARAMS, 'n_estimators': n_trees}, random_state=SEED).fit(X_full, y)
model_path = os.path.join(WORK, 'long_stay_model.txt')
final.booster_.save_model(model_path)
size_kb = os.path.getsize(model_path) / 1024

sample = X_full.sample(1000, random_state=0)
t0 = time.perf_counter()
for _ in range(20):
    final.predict_proba(sample)
per_1000_ms = (time.perf_counter() - t0) / 20 * 1000
per_listing_ms = per_1000_ms / 1000

print(f'model: {n_trees} trees, {size_kb:.0f} KB on disk')
print(f'scoring 1,000 listings: {per_1000_ms:.1f} ms  ({per_listing_ms * 1000:.0f} microseconds per listing)')

# monthly budget: 1,000 active users, each triggering 20 scorings a month
scores_per_month = 1000 * 20
print(f'1,000 active users x 20 scorings/month = {scores_per_month:,} scorings '
      f'= {scores_per_month * per_listing_ms / 1000:.1f} s of CPU per month')

imp = pd.Series(final.booster_.feature_importance('gain'), index=X_full.columns)
print('\nmost useful features (share of split gain):')
print((imp / imp.sum() * 100).sort_values(ascending=False).head(10).round(1).to_string())
''')

md(r'''
## 7. Why a listing is high risk (what the app shows)

TreeSHAP contributions come free from LightGBM (`pred_contrib=True`). The app turns the top
contributions into short reasons next to the score, so a rescuer sees *why* a pet is flagged instead
of an unexplained number. Below is the riskiest listing in the training data.
''')

code(r'''
REASON_LABELS = {
    'age_months': 'age in months', 'rescuer_listings': 'listings posted by this rescuer',
    'photos': 'photos in the listing', 'desc_words': 'description length (words)',
    'mixed_breed': 'mixed breed', 'sterilized': 'sterilised flag', 'vaccinated': 'vaccinated flag',
    'fee': 'adoption fee (RM)', 'quantity': 'animals in the listing', 'videos': 'videos in the listing',
    'mentions_vet': 'description mentions vet care', 'mentions_spay_neuter': 'description mentions spay/neuter',
    'has_name': 'has a name', 'n_colors': 'number of colours', 'state': 'state',
}

idx = int(np.argmax(best_oof))
contrib = final.booster_.predict(X_full.iloc[[idx]], pred_contrib=True)[0]
values = X_full.iloc[idx]
order = np.argsort(-np.abs(contrib[:-1]))[:6]
print(f'listing {train.PetID.iloc[idx]}  |  risk score {best_oof[idx]:.2f}  |  long-stay {y[idx]}')
for k in order:
    name = X_full.columns[k]
    print(f'  {REASON_LABELS.get(name, name):<38} value {values[k]!s:>8}   contribution {contrib[k]:+.3f}')

bundle = {
    'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'model_file': os.path.basename(model_path),
    'features': X_full.columns.tolist(),
    'params': {k: v for k, v in PARAMS.items() if k != 'verbose'},
    'n_trees': n_trees,
    'grouped_cv_auc': float(best_auc),
    'grouped_cv_auc_sd': float(best_sd),
    'repeats': REPEAT_SEEDS,
    'random_cv_auc': float(auc_random),
    'calibration_deciles': d.round(3).to_dict(orient='index'),
    'latency_ms_per_1000': round(per_1000_ms, 2),
    'size_kb': round(size_kb, 1),
    'note': 'Rank listings by risk; show reasons; do not treat the score as a precise probability.',
}
with open(os.path.join(WORK, 'risk_bundle.json'), 'w') as f:
    json.dump(bundle, f, indent=2, default=str)
print('\nsaved', os.path.join(WORK, 'risk_bundle.json'))
''')

md(r'''
## 8. Does the photo predict attention? (Pawpularity)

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
## 9. What the product does with this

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

**Artifacts in `/kaggle/working`**: `long_stay_model.txt`, `risk_bundle.json`, `long_stay_risk_oof.csv`,
`train_json_features.csv`, photo embedding caches.
''')

code(r'''
saved = ['long_stay_model.txt', 'risk_bundle.json', 'long_stay_risk_oof.csv', 'train_json_features.csv']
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
