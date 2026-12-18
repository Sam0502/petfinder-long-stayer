"""Feature engineering shared by the bundle-export script and the serving app.

Everything here mirrors the Kaggle notebook ``petfinder-long-stay-model.ipynb``
(cells 7, 9, 11, 15, 20 and Section 10):

* base listing + rescuer features (`build_base` in the notebook)
* sentiment + first-photo Vision JSON features (parsed from the competition JSONs)
* description TF-IDF (1-2 grams, min_df=5, max_features=20000, sublinear) -> SVD 20
* first-photo EfficientNet-B0 embedding (1280-d) -> PCA 32 (zeros when no photo)
* rescuer snapshot profile (18 features, aggregated from the listings snapshot)
* engineered listing + description features (37 features, row content only)
* mean of up to 4 photos per listing -> PCA 32 (zeros when no photo)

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
N_MULTI_PCS = 32
N_TEXT_SVDS = 20

# State category list shared by preprocessors.joblib and the XGBoost booster
# (trained with enable_categorical=True).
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
PROFILE_COLUMNS = [
    'rp_n', 'rp_mean_has_photo', 'rp_mean_PhotoAmt', 'rp_mean_Age', 'rp_mean_is_dog',
    'rp_mean_mixed', 'rp_mean_Fee', 'rp_mean_Quantity', 'rp_mean_desc_words',
    'rp_mean_steril_yes', 'rp_mean_vacc_yes', 'rp_mean_has_name',
    'rp_max_age', 'rp_min_photos', 'rp_n_states',
    'rp_age_minus_mean', 'rp_photos_minus_mean', 'rp_desc_minus_mean',
]
ENGINEERED_COLUMNS = [
    'e_is_free', 'e_is_group', 'e_fee_per_animal', 'e_photos_per_animal', 'e_no_photo',
    'e_one_photo', 'e_log_age', 'e_log_rescuer_listings', 'e_rescuer_single', 'e_care_yes',
    'e_care_unknown', 'e_not_vaccinated', 'e_not_dewormed', 'e_not_sterilized',
    'e_health_issue', 'e_state_freq', 'e_breed_freq', 'e_name_len', 'e_desc_chars',
    'e_desc_words_calc', 'e_desc_avg_word_len', 'e_desc_digits', 'e_desc_exclaim',
    'e_desc_question', 'e_desc_newlines', 'e_desc_upper_ratio', 'e_desc_non_ascii',
    'e_kw_contact', 'e_kw_urgent', 'e_kw_free', 'e_kw_adopt', 'e_kw_kitten', 'e_kw_puppy',
    'e_kw_kids', 'e_kw_litter', 'e_kw_indoor', 'e_kw_pure',
]
MULTI_PC_COLUMNS = [f'img_m{k}' for k in range(N_MULTI_PCS)]
FEATURE_COLUMNS = (BASE_COLUMNS + SENT_COLUMNS + META_COLUMNS + TEXT_SVD_COLUMNS
                   + IMAGE_PC_COLUMNS + PROFILE_COLUMNS + ENGINEERED_COLUMNS + MULTI_PC_COLUMNS)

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


# --------------------------------------------------------------------------- snapshot profile
def rescuer_profile_features(frame):
    """Aggregate listing attributes per rescuer across the snapshot (no labels; notebook §10.3)."""
    f = frame.reset_index(drop=True)
    words = f.Description.fillna('').astype(str).str.split().str.len().astype(float)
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
    return out[PROFILE_COLUMNS]


_NON_MEAN_PROFILE_COLUMNS = [
    'rp_n', 'rp_mean_has_photo', 'rp_mean_PhotoAmt', 'rp_mean_Age', 'rp_mean_is_dog',
    'rp_mean_mixed', 'rp_mean_Fee', 'rp_mean_Quantity', 'rp_mean_desc_words',
    'rp_mean_steril_yes', 'rp_mean_vacc_yes', 'rp_mean_has_name',
    'rp_max_age', 'rp_min_photos', 'rp_n_states',
]


def profile_from_snapshot(listings_df, snapshot_df=None):
    """Rescuer profile for ``listings_df`` using all listings in ``snapshot_df``.

    When no separate snapshot is supplied the rows themselves are the snapshot
    (the training/evaluation and catalog-batch case). The rescuer-level aggregates
    come from the snapshot; the three "this listing minus rescuer mean" columns
    use each listing's own values.
    """
    if snapshot_df is None:
        return rescuer_profile_features(listings_df)
    snap = snapshot_df.reset_index(drop=True)
    snap_rp = rescuer_profile_features(snap)
    table = pd.DataFrame({'RescuerID': snap.RescuerID.values})
    for c in _NON_MEAN_PROFILE_COLUMNS:
        table[c] = snap_rp[c].values
    table = table.drop_duplicates('RescuerID').set_index('RescuerID')
    rescuers = listings_df.RescuerID.values
    out = pd.DataFrame(index=np.arange(len(listings_df)), dtype=float)
    for c in _NON_MEAN_PROFILE_COLUMNS:
        out[c] = table[c].reindex(rescuers).to_numpy(dtype=float)
    missing = out['rp_n'].isna().to_numpy()
    if missing.any():
        sub = listings_df.loc[missing].reset_index(drop=True)
        sub_rp = rescuer_profile_features(sub)
        for c in PROFILE_COLUMNS:
            out.loc[missing, c] = sub_rp[c].to_numpy(dtype=float)
    words = listings_df.Description.fillna('').astype(str).str.split().str.len().astype(float).values
    out['rp_age_minus_mean'] = listings_df.Age.astype(float).values - out['rp_mean_Age'].to_numpy(dtype=float)
    out['rp_photos_minus_mean'] = listings_df.PhotoAmt.astype(float).values - out['rp_mean_PhotoAmt'].to_numpy(dtype=float)
    out['rp_desc_minus_mean'] = words - out['rp_mean_desc_words'].to_numpy(dtype=float)
    out.index = listings_df.index
    return out[PROFILE_COLUMNS]


# --------------------------------------------------------------------------- engineered features
def engineered_features(df, rescuer_counts, state_freq, breed_freq):
    """Listing/description features from row content only (notebook §10.2)."""
    df = df.reset_index(drop=True)
    t = df.Description.fillna('').astype(str).str.lower()
    raw = df.Description.fillna('').astype(str)
    words = t.str.split()
    rc = df.RescuerID.map(rescuer_counts).fillna(1)
    state_map = state_freq if isinstance(state_freq, pd.Series) else pd.Series(state_freq or {})
    breed_map = breed_freq if isinstance(breed_freq, pd.Series) else pd.Series(breed_freq or {})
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
    out['e_state_freq'] = df.State.map(state_map).fillna(0)
    out['e_breed_freq'] = df.Breed1.map(breed_map).fillna(0)
    out['e_name_len'] = df.Name.fillna('').astype(str).str.len()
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
    return out[ENGINEERED_COLUMNS]


# --------------------------------------------------------------------------- preprocessors
def fit_preprocessors(descriptions_lower, embeddings, have_photo,
                      multi_embeddings=None, multi_have=None,
                      listings_df=None, state_categories=STATE_CATEGORIES):
    """Fit TF-IDF+SVD(20), photo PCA(32) x2 (first photo, mean of up to 4 photos) and
    the state/breed frequency tables used by the engineered features."""
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
    A = vec.fit_transform(descriptions_lower)
    svd = TruncatedSVD(n_components=N_TEXT_SVDS, random_state=SEED).fit(A)
    have_photo = np.asarray(have_photo, dtype=bool)
    pca = PCA(n_components=N_IMAGE_PCS, random_state=SEED).fit(
        np.nan_to_num(np.asarray(embeddings, dtype=np.float32)[have_photo], nan=0.0))
    pca_multi = None
    if multi_embeddings is not None and multi_have is not None:
        mh = np.asarray(multi_have, dtype=bool)
        if mh.any():
            pca_multi = PCA(n_components=N_MULTI_PCS, random_state=SEED).fit(
                np.nan_to_num(np.asarray(multi_embeddings, dtype=np.float32)[mh], nan=0.0))
    state_freq, breed_freq = {}, {}
    if listings_df is not None:
        state_freq = {int(k): int(v) for k, v in listings_df.State.value_counts().items()}
        breed_freq = {int(k): int(v) for k, v in listings_df.Breed1.value_counts().items()}
    return {
        'tfidf': vec,
        'svd': svd,
        'pca_img': pca,
        'pca_multi': pca_multi,
        'state_freq': state_freq,
        'breed_freq': breed_freq,
        'state_categories': [int(c) for c in state_categories],
        'seed': SEED,
        'n_text_svds': N_TEXT_SVDS,
        'n_image_pcs': N_IMAGE_PCS,
        'n_multi_pcs': N_MULTI_PCS,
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


def transform_multi_images(prep, embeddings, have_photo):
    """1280-d mean-of-up-to-4-photo embeddings + mask -> (n, 32) PCA scores, zeros where no photo."""
    n = len(have_photo)
    n_pcs = prep.get('n_multi_pcs', N_MULTI_PCS)
    mask = np.asarray(have_photo, dtype=bool)
    out = np.zeros((n, n_pcs), dtype=np.float32)
    pca = prep.get('pca_multi')
    if pca is not None and mask.any():
        X = np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0)
        out = (pca.transform(X).astype(np.float32) * mask[:, None]).astype(np.float32)
    return out


def assemble_feature_frame(base_df, sent_df, meta_df, txt_svd, img_pcs,
                           rp_df=None, eng_df=None, multi_pcs=None,
                           state_categories=STATE_CATEGORIES):
    """Concatenate all feature groups in the exact notebook / booster order (195 columns)."""
    base = base_df[BASE_COLUMNS].copy()
    base['state'] = pd.Categorical(base['state'], categories=state_categories)
    if rp_df is None:
        rp_df = pd.DataFrame(0.0, index=np.arange(len(base)), columns=PROFILE_COLUMNS)
    if eng_df is None:
        eng_df = pd.DataFrame(0.0, index=np.arange(len(base)), columns=ENGINEERED_COLUMNS)
    if multi_pcs is None:
        multi_pcs = np.zeros((len(base), N_MULTI_PCS), dtype=np.float32)
    parts = [
        base.reset_index(drop=True),
        sent_df.reindex(columns=SENT_COLUMNS).reset_index(drop=True),
        meta_df.reindex(columns=META_COLUMNS).reset_index(drop=True),
        pd.DataFrame(np.asarray(txt_svd), columns=TEXT_SVD_COLUMNS),
        pd.DataFrame(np.asarray(img_pcs), columns=IMAGE_PC_COLUMNS),
        rp_df.reindex(columns=PROFILE_COLUMNS).reset_index(drop=True),
        eng_df.reindex(columns=ENGINEERED_COLUMNS).reset_index(drop=True),
        pd.DataFrame(np.asarray(multi_pcs), columns=MULTI_PC_COLUMNS),
    ]
    X = pd.concat(parts, axis=1)
    return X[FEATURE_COLUMNS]


def build_feature_matrix(listings_df, sent_df, meta_df, prep, embeddings=None, have_photo=None,
                         rescuer_counts=None, multi_embeddings=None, multi_have=None,
                         snapshot_df=None, profile_df=None):
    """Raw listings + JSON feature frames + embeddings -> model matrix (n, 195).

    ``embeddings``/``have_photo`` are the first-photo 1280-d embeddings;
    ``multi_embeddings``/``multi_have`` are the mean-of-up-to-4-photos embeddings
    (falling back to the first-photo values when omitted, e.g. one uploaded photo).
    ``snapshot_df`` is the rescuer catalog snapshot used to build the profile
    (defaults to ``listings_df``). ``profile_df`` can supply precomputed profile
    columns (used by the golden set to replay a snapshot profile for one row).
    """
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
    if profile_df is not None:
        rp_df = pd.DataFrame(profile_df).reindex(columns=PROFILE_COLUMNS).reset_index(drop=True)
        if len(rp_df) != n:
            raise ValueError('profile_df must have the same number of rows as listings_df')
    else:
        rp_df = profile_from_snapshot(listings_df, snapshot_df)
        if snapshot_df is None:
            # A single-row fresh score cannot see the rescuer's other listings; keep
            # rp_n consistent with the rescuer_listings count supplied by the caller.
            rp_df['rp_n'] = listings_df.RescuerID.map(rescuer_counts).fillna(1).to_numpy(dtype=float)
    eng_df = engineered_features(listings_df, rescuer_counts,
                                 prep.get('state_freq') or {}, prep.get('breed_freq') or {})
    txt = transform_text(prep, listings_df.Description.fillna('').astype(str).str.lower().values)
    img = transform_images(prep, emb, have)
    if multi_embeddings is None or multi_have is None:
        m_emb, m_have = emb, have
    else:
        m_emb = multi_embeddings
        m_have = np.asarray(multi_have, dtype=bool)
    if m_emb is None:
        img_m = np.zeros((n, prep.get('n_multi_pcs', N_MULTI_PCS)), dtype=np.float32)
    else:
        img_m = transform_multi_images(prep, m_emb, m_have)
    return assemble_feature_frame(base_df, sent_df, meta_df, txt, img,
                                  rp_df, eng_df, img_m, prep['state_categories'])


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
