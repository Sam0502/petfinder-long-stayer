"""Feature engineering shared by the bundle-export script and the serving app.

Everything here mirrors the Kaggle notebook ``petfinder-long-stay-model.ipynb``
(cells 7, 9, 11, 15 and 20):

* base listing + rescuer features (`build_base` in the notebook)
* sentiment + first-photo Vision JSON features (parsed from the competition JSONs)
* description TF-IDF (1-2 grams, min_df=5, max_features=20000, sublinear) -> SVD 20
* first-photo EfficientNet-B0 embedding (1280-d) -> PCA 32 (zeros when no photo)

The fitted text/image transforms live in ``model_bundle/preprocessors.joblib``
and are fit on the training split only (unsupervised, no labels involved).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

SEED = 42
N_FOLDS = 5
N_IMAGE_PCS = 32
N_TEXT_SVDS = 20

# LightGBM Booster stores the pandas category list it was trained with.
STATE_CATEGORIES = [41324, 41325, 41326, 41327, 41330, 41332, 41335, 41336,
                    41342, 41345, 41361, 41367, 41401, 41415]

BASE_COLUMNS = [
    'dog', 'age_months', 'mixed_breed', 'two_breeds', 'gender', 'maturity_size',
    'fur_length', 'vaccinated', 'dewormed', 'sterilized', 'health', 'quantity',
    'fee', 'state', 'photos', 'videos', 'n_colors', 'has_name', 'desc_words',
    'rescuer_listings', 'mentions_spay_neuter', 'mentions_vet',
]
SENT_COLUMNS = [
    'sent_has_sentiment', 'sent_doc_score', 'sent_doc_magnitude', 'sent_n_sentences',
    'sent_min_sentence_score', 'sent_mean_sentence_score', 'sent_max_sentence_score',
    'sent_mean_sentence_magnitude', 'sent_n_entities', 'sent_mean_entity_salience',
    'sent_n_entity_types', 'sent_is_english',
]
META_COLUMNS = [
    'meta_n_labels', 'meta_sum_label_score', 'meta_max_label_score', 'meta_n_labels_hi',
    'meta_has_dog_label', 'meta_has_cat_label', 'meta_n_colors', 'meta_color_red',
    'meta_color_green', 'meta_color_blue', 'meta_color_brightness', 'meta_dom_red',
    'meta_dom_green', 'meta_dom_blue', 'meta_dom_color_score', 'meta_dom_pixel_fraction',
    'meta_n_crop_hints', 'meta_crop_confidence', 'meta_crop_importance', 'meta_crop_width',
    'meta_crop_height', 'meta_crop_area',
]
TEXT_SVD_COLUMNS = [f'txt_svd{k}' for k in range(N_TEXT_SVDS)]
IMAGE_PC_COLUMNS = [f'img_pc{k}' for k in range(N_IMAGE_PCS)]
FEATURE_COLUMNS = BASE_COLUMNS + SENT_COLUMNS + META_COLUMNS + TEXT_SVD_COLUMNS + IMAGE_PC_COLUMNS

# Raw listing columns needed to build features (same schema as the competition CSVs).
LISTING_COLUMNS = [
    'Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3',
    'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health',
    'Quantity', 'Fee', 'State', 'RescuerID', 'VideoAmt', 'Description', 'Name', 'PhotoAmt',
]

# ImageNet normalisation used for the EfficientNet-B0 embedding.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EMBED_INPUT_SIZE = 224
EMBED_RESIZE_SHORT = 256


# --------------------------------------------------------------------------- JSON parsers
def sentiment_features(path):
    """Features from one Google NLP sentiment JSON; None if unreadable (notebook cell 9)."""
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
    """Features from one Google Vision metadata JSON (first photo); None if unreadable."""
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
        'meta_n_labels': len(labels),
        'meta_sum_label_score': float(np.sum(scores)),
        'meta_max_label_score': max(scores) if scores else np.nan,
        'meta_n_labels_hi': int(sum(1 for s in scores if s >= 0.9)),
        'meta_has_dog_label': int('dog' in text),
        'meta_has_cat_label': int('cat' in text),
        'meta_n_colors': len(colors),
        'meta_color_red': r, 'meta_color_green': g, 'meta_color_blue': b,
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


def json_feature_frames(pet_ids, sent_dir, meta_dir, progress_every=0):
    """Return (sent_df, meta_df) aligned to ``pet_ids`` with notebook-identical NaNs.

    Missing sentiment -> sent_has_sentiment = 0 and the rest NaN.
    Missing metadata  -> every meta_* value NaN.
    """
    sent_rows, meta_rows = [], []
    for k, pet_id in enumerate(pet_ids):
        s = sentiment_features(os.path.join(sent_dir, f'{pet_id}.json'))
        sent_rows.append(s if s is not None else {'sent_has_sentiment': 0})
        mpath = first_metadata_path(meta_dir, pet_id)
        m = metadata_features(mpath) if mpath else None
        meta_rows.append(m if m is not None else {})
        if progress_every and (k + 1) % progress_every == 0:
            print(f'  parsed {k + 1:,}/{len(pet_ids):,} listings', flush=True)
    sent_df = pd.DataFrame(sent_rows).reindex(columns=SENT_COLUMNS)
    meta_df = pd.DataFrame(meta_rows).reindex(columns=META_COLUMNS)
    return sent_df, meta_df


# --------------------------------------------------------------------------- base features
def build_base_frame(df, rescuer_counts):
    """Notebook cell 7 `build_base`: listing fields + rescuer load."""
    text = df.Description.fillna('').str.lower()
    return pd.DataFrame({
        'dog': (df.Type == 1).astype(int),
        'age_months': df.Age,
        'mixed_breed': (df.Breed1 == 307).astype(int),
        'two_breeds': (df.Breed2 > 0).astype(int),
        'gender': df.Gender,
        'maturity_size': df.MaturitySize,
        'fur_length': df.FurLength,
        'vaccinated': df.Vaccinated,
        'dewormed': df.Dewormed,
        'sterilized': df.Sterilized,
        'health': df.Health,
        'quantity': df.Quantity,
        'fee': df.Fee,
        'state': df.State,
        'photos': df.PhotoAmt,
        'videos': df.VideoAmt,
        'n_colors': (df[['Color1', 'Color2', 'Color3']] > 0).sum(axis=1),
        'has_name': df.Name.notna().astype(int),
        'desc_words': text.str.split().str.len(),
        'rescuer_listings': df.RescuerID.map(rescuer_counts).fillna(1).astype(float),
        'mentions_spay_neuter': text.str.contains(r'neuter|spay|steril').astype(int),
        'mentions_vet': text.str.contains(r'\bvet|medical|treatment').astype(int),
    })[BASE_COLUMNS]


# --------------------------------------------------------------------------- preprocessors
def fit_preprocessors(descriptions_lower, embeddings, have_photo, state_categories=STATE_CATEGORIES):
    """Fit TF-IDF+SVD(20) on lowercased descriptions and PCA(32) on train photo embeddings."""
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
    A = vec.fit_transform(descriptions_lower)
    svd = TruncatedSVD(n_components=N_TEXT_SVDS, random_state=SEED).fit(A)
    have_photo = np.asarray(have_photo, dtype=bool)
    pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(np.nan_to_num(embeddings[have_photo], nan=0.0))
    return {
        'tfidf': vec,
        'svd': svd,
        'pca_img': pca,
        'state_categories': [int(c) for c in state_categories],
        'seed': SEED,
        'n_text_svds': N_TEXT_SVDS,
        'n_image_pcs': N_IMAGE_PCS,
    }


def transform_text(prep, descriptions):
    """Descriptions (raw or lowercased) -> (n, 20) SVD components."""
    vals = pd.Series(descriptions).fillna('').str.lower().values
    A = prep['tfidf'].transform(vals)
    return np.asarray(prep['svd'].transform(A), dtype=np.float32)


def transform_images(prep, embeddings, have_photo):
    """1280-d embeddings + mask -> (n, 32) PCA scores, zeros where no photo."""
    n = len(have_photo)
    out = np.zeros((n, prep['n_image_pcs']), dtype=np.float32)
    have = np.asarray(have_photo, dtype=bool)
    if have.any():
        X = np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0)
        out[have] = prep['pca_img'].transform(X[have]).astype(np.float32)
    return out


def assemble_feature_frame(base_df, sent_df, meta_df, txt_svd, img_pcs, state_categories=STATE_CATEGORIES):
    """Concatenate all feature groups in the exact notebook / booster order."""
    base = base_df[BASE_COLUMNS].copy()
    base['state'] = pd.Categorical(base['state'], categories=state_categories)
    parts = [
        base.reset_index(drop=True),
        sent_df.reindex(columns=SENT_COLUMNS).reset_index(drop=True),
        meta_df.reindex(columns=META_COLUMNS).reset_index(drop=True),
        pd.DataFrame(np.asarray(txt_svd), columns=TEXT_SVD_COLUMNS),
        pd.DataFrame(np.asarray(img_pcs), columns=IMAGE_PC_COLUMNS),
    ]
    X = pd.concat(parts, axis=1)
    return X[FEATURE_COLUMNS]


def build_feature_matrix(listings_df, sent_df, meta_df, prep, embeddings=None, have_photo=None,
                         rescuer_counts=None):
    """Raw listings + JSON feature frames + optional embeddings -> model matrix (n, 108)."""
    listings_df = listings_df.reset_index(drop=True)
    if rescuer_counts is None:
        rescuer_counts = listings_df.RescuerID.value_counts()
    n = len(listings_df)
    if embeddings is None or have_photo is None:
        have = np.zeros(n, dtype=bool)
        emb = None
    else:
        have = np.asarray(have_photo, dtype=bool)
        emb = embeddings
    base_df = build_base_frame(listings_df, rescuer_counts)
    txt = transform_text(prep, listings_df.Description.fillna('').str.lower().values)
    img = transform_images(prep, emb, have)
    return assemble_feature_frame(base_df, sent_df, meta_df, txt, img, prep['state_categories'])


# --------------------------------------------------------------------------- folds
def rescuer_folds(df, n_folds=N_FOLDS, seed=SEED):
    """Rescuer-grouped folds, identical to the notebook / starter split construction."""
    rescuers = np.sort(df.RescuerID.unique())
    fold_of = pd.Series(np.random.RandomState(seed).permutation(len(rescuers)) % n_folds, index=rescuers)
    g = df.RescuerID.map(fold_of).values
    return [(np.where(g != f)[0], np.where(g == f)[0]) for f in range(n_folds)]


# --------------------------------------------------------------------------- image input
def preprocess_pil_for_embed(img):
    """PIL image -> float32 (3, 224, 224) matching torchvision Resize(256)/CenterCrop(224)/Normalize."""
    from PIL import Image

    img = img.convert('RGB')
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError('empty image')
    if w < h:
        # torchvision Resize(int) floors the long side: int(size * long / short)
        new_w, new_h = EMBED_RESIZE_SHORT, int(EMBED_RESIZE_SHORT * h / w)
    else:
        new_h, new_w = EMBED_RESIZE_SHORT, int(EMBED_RESIZE_SHORT * w / h)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.BILINEAR)
    s = EMBED_INPUT_SIZE
    left = int(round((new_w - s) / 2.0))
    top = int(round((new_h - s) / 2.0))
    img = img.crop((left, top, left + s, top + s))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def embed_batch_onnx(sess, imgs_preprocessed):
    """Run the ONNX encoder on a list/array of (3,224,224) float32 arrays -> (n, 1280)."""
    if len(imgs_preprocessed) == 0:
        return np.zeros((0, 1280), dtype=np.float32)
    x = np.stack(imgs_preprocessed).astype(np.float32)
    return np.asarray(sess.run(None, {'input': x})[0], dtype=np.float32)
