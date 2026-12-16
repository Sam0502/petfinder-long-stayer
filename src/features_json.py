"""Build tabular features from the Google sentiment and Vision JSON files.

Inputs (from the petfinder-ai-fur-good competition dataset):
    data/adoption/train_sentiment/{PetID}.json     -> document/sentence sentiment, entities, language
    data/adoption/train_metadata/{PetID}-{n}.json  -> Vision labels, dominant colours, crop hints (per photo)

Output:
    data/adoption/train_json_features.csv  (one row per train PetID, columns prefixed sent_ / meta_)

Usage:
    python src/features_json.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADOPT = os.path.join(ROOT, 'data', 'adoption')


def sentiment_features(path):
    """Features from one Google NLP sentiment JSON; None if unreadable."""
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return None
    doc = d.get('documentSentiment') or {}
    sents = d.get('sentences') or []
    ents = d.get('entities') or []
    s_scores = [((s.get('sentiment') or {}).get('score', 0.0)) for s in sents]
    s_mags = [((s.get('sentiment') or {}).get('magnitude', 0.0)) for s in sents]
    e_sal = [(e.get('salience') or 0.0) for e in ents]
    e_scores = [((e.get('sentiment') or {}).get('score', 0.0)) for e in ents]
    lang = str(d.get('language') or '').lower()
    return {
        'has_sentiment': 1,
        'doc_score': doc.get('score', 0.0),
        'doc_magnitude': doc.get('magnitude', 0.0),
        'n_sentences': len(sents),
        'min_sentence_score': min(s_scores) if s_scores else np.nan,
        'mean_sentence_score': float(np.mean(s_scores)) if s_scores else np.nan,
        'max_sentence_score': max(s_scores) if s_scores else np.nan,
        'mean_sentence_magnitude': float(np.mean(s_mags)) if s_mags else np.nan,
        'n_entities': len(ents),
        'mean_entity_salience': float(np.mean(e_sal)) if e_sal else 0.0,
        'mean_entity_score': float(np.mean(e_scores)) if e_scores else 0.0,
        'n_entity_types': len({e.get('type') for e in ents if e.get('type')}),
        'is_english': int(lang == 'en'),
    }


def _weighted_rgb(colors):
    """Score-weighted mean RGB and the dominant colour's RGB, both scaled 0-1."""
    if not colors:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    tot = 0.0
    acc = np.zeros(3)
    for c in colors:
        rgb = c.get('color') or {}
        w = float(c.get('score') or 0.0)
        acc += w * np.array([rgb.get('red', 0.0), rgb.get('green', 0.0), rgb.get('blue', 0.0)])
        tot += w
    mean_rgb = acc / tot if tot > 0 else np.array([np.nan] * 3)
    top = max(colors, key=lambda c: c.get('score') or 0.0)
    top_rgb = top.get('color') or {}
    dom = np.array([top_rgb.get('red', 0.0), top_rgb.get('green', 0.0), top_rgb.get('blue', 0.0)])
    return (mean_rgb[0], mean_rgb[1], mean_rgb[2], dom[0], dom[1], dom[2],
            float(top.get('score') or 0.0), float(top.get('pixelFraction') or 0.0))


def metadata_features(path):
    """Features from one Google Vision metadata JSON (one photo); None if unreadable."""
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return None
    labels = d.get('labelAnnotations') or []
    l_scores = [float(l.get('score') or 0.0) for l in labels]
    l_text = ' '.join(str(l.get('description') or '').lower() for l in labels)
    img_props = d.get('imagePropertiesAnnotation') or {}
    colors = img_props.get('dominantColors', {}).get('colors') or []
    r, g, b, dr, dg, db, dom_score, dom_frac = _weighted_rgb(colors)
    hints = (d.get('cropHintsAnnotation') or {}).get('cropHints') or []
    out = {
        'has_metadata': 1,
        'n_labels': len(labels),
        'sum_label_score': float(np.sum(l_scores)),
        'max_label_score': max(l_scores) if l_scores else np.nan,
        'n_labels_hi': int(sum(1 for s in l_scores if s >= 0.9)),
        'has_dog_label': int('dog' in l_text),
        'has_cat_label': int('cat' in l_text),
        'n_colors': len(colors),
        'color_red': r, 'color_green': g, 'color_blue': b,
        'color_brightness': (r + g + b) / 3 if not np.isnan(r) else np.nan,
        'dom_red': dr, 'dom_green': dg, 'dom_blue': db,
        'dom_color_score': dom_score,
        'dom_pixel_fraction': dom_frac,
        'n_crop_hints': len(hints),
        'crop_confidence': max((float(h.get('confidence') or 0.0) for h in hints), default=np.nan),
        'crop_importance': max((float(h.get('importanceFraction') or 0.0) for h in hints), default=np.nan),
    }
    if hints:
        verts = hints[0].get('boundingPoly', {}).get('vertices') or []
        xs = [v.get('x', 0) for v in verts]
        ys = [v.get('y', 0) for v in verts]
        out['crop_width'] = max(xs) - min(xs)
        out['crop_height'] = max(ys) - min(ys)
        out['crop_area'] = out['crop_width'] * out['crop_height']
    else:
        out['crop_width'] = out['crop_height'] = out['crop_area'] = np.nan
    return out


def pick_first_metadata(meta_dir, pet_id):
    """Prefer the first photo's metadata (-1.json); fall back to the lowest-numbered photo."""
    first = os.path.join(meta_dir, f'{pet_id}-1.json')
    if os.path.exists(first):
        return first
    cands = sorted(glob.glob(os.path.join(meta_dir, f'{pet_id}-*.json')))
    return cands[0] if cands else None


def main():
    train = pd.read_csv(os.path.join(ADOPT, 'train.csv'), usecols=['PetID'])
    sent_dir = os.path.join(ADOPT, 'train_sentiment')
    meta_dir = os.path.join(ADOPT, 'train_metadata')
    print('sentiment dir:', sent_dir, os.path.isdir(sent_dir), 'metadata dir:', meta_dir, os.path.isdir(meta_dir))

    rows = []
    for pet_id in train.PetID:
        s = sentiment_features(os.path.join(sent_dir, f'{pet_id}.json'))
        if s is None:
            s = {'has_sentiment': 0}
        mpath = pick_first_metadata(meta_dir, pet_id)
        m = metadata_features(mpath) if mpath else None
        if m is None:
            m = {'has_metadata': 0}
        row = {'PetID': pet_id}
        row.update({f'sent_{k}': v for k, v in s.items()})
        row.update({f'meta_{k}': v for k, v in m.items()})
        rows.append(row)
    df = pd.DataFrame(rows).set_index('PetID')
    out = os.path.join(ADOPT, 'train_json_features.csv')
    df.to_csv(out)
    print(f'wrote {out}: {df.shape}')
    print(f'coverage: sentiment {df.sent_has_sentiment.mean():.1%}, first-photo metadata {df.meta_has_metadata.mean():.1%}')


if __name__ == '__main__':
    main()
