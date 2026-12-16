"""Plain-language labels for TreeSHAP reason codes shown next to a risk score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.features import BASE_COLUMNS, SENT_COLUMNS, META_COLUMNS, TEXT_SVD_COLUMNS, IMAGE_PC_COLUMNS

STATE_NAMES = {
    41324: 'Melaka', 41325: 'Kedah', 41326: 'Selangor', 41327: 'Pulau Pinang',
    41330: 'Perak', 41332: 'Negeri Sembilan', 41335: 'Pahang', 41336: 'Johor',
    41342: 'Sarawak', 41345: 'Sabah', 41361: 'Terengganu', 41367: 'Kelantan',
    41380: 'Perlis', 41401: 'Kuala Lumpur', 41415: 'Labuan',
}

GROUP_LABELS = {
    'listing': 'Listing facts',
    'rescuer': 'Rescuer load',
    'description': 'Description',
    'photo': 'Photo',
}

_GENDER = {1: 'Male', 2: 'Female', 3: 'Gender not given'}
_MATURITY = {1: 'Small size', 2: 'Medium size', 3: 'Large size', 4: 'Extra large size'}
_FUR = {1: 'Short fur', 2: 'Medium fur', 3: 'Long fur'}
_VAX = {1: 'Vaccinated', 2: 'Not vaccinated', 3: 'Vaccination not stated'}
_DEWORM = {1: 'Dewormed', 2: 'Not dewormed', 3: 'Deworming not stated'}
_STERIL = {1: 'Sterilised', 2: 'Not sterilised', 3: 'Neutering not stated'}
_HEALTH = {1: 'Healthy', 2: 'Minor injury noted', 3: 'Severe injury noted', 4: 'Other health condition'}

_SENT_LABELS = {
    'sent_has_sentiment': 'Description sentiment analysis',
    'sent_doc_score': 'Description sentiment score',
    'sent_doc_magnitude': 'Description sentiment strength',
    'sent_n_sentences': 'Sentences in the description',
    'sent_min_sentence_score': 'Most negative sentence tone',
    'sent_mean_sentence_score': 'Average sentence tone',
    'sent_max_sentence_score': 'Most positive sentence tone',
    'sent_mean_sentence_magnitude': 'Sentence sentiment strength',
    'sent_n_entities': 'Named entities in the description',
    'sent_mean_entity_salience': 'Entity salience in the description',
    'sent_n_entity_types': 'Entity types in the description',
    'sent_is_english': 'English-language description',
}

_META_LABELS = {
    'meta_n_labels': 'Photo labels detected',
    'meta_sum_label_score': 'Photo label confidence (total)',
    'meta_max_label_score': 'Top photo label confidence',
    'meta_n_labels_hi': 'High-confidence photo labels',
    'meta_has_dog_label': 'Photo Vision labels mention a dog',
    'meta_has_cat_label': 'Photo Vision labels mention a cat',
    'meta_n_colors': 'Dominant colours in the photo',
    'meta_color_red': 'Photo colour balance (red)',
    'meta_color_green': 'Photo colour balance (green)',
    'meta_color_blue': 'Photo colour balance (blue)',
    'meta_color_brightness': 'Photo brightness',
    'meta_dom_red': 'Dominant colour (red)',
    'meta_dom_green': 'Dominant colour (green)',
    'meta_dom_blue': 'Dominant colour (blue)',
    'meta_dom_color_score': 'Dominant colour strength',
    'meta_dom_pixel_fraction': 'Dominant colour pixel share',
    'meta_n_crop_hints': 'Photo framing hints',
    'meta_crop_confidence': 'Photo framing confidence',
    'meta_crop_importance': 'Photo framing importance',
    'meta_crop_width': 'Photo crop width',
    'meta_crop_height': 'Photo crop height',
    'meta_crop_area': 'Photo crop area',
}


def group_for(feature):
    if feature == 'rescuer_listings':
        return 'rescuer'
    if feature in SENT_COLUMNS or feature in TEXT_SVD_COLUMNS:
        return 'description'
    if feature in META_COLUMNS or feature in IMAGE_PC_COLUMNS:
        return 'photo'
    return 'listing'


def _missing(value):
    return value is None or (isinstance(value, (float, np.floating)) and np.isnan(value))


def _plural(n, one, many=None):
    return one if int(round(n)) == 1 else (many or one + 's')


def reason_text(feature, value):
    """Human-readable label for one feature and its actual value."""
    if feature in _SENT_LABELS:
        return _SENT_LABELS[feature]
    if feature in _META_LABELS:
        return _META_LABELS[feature]
    if feature.startswith('img_pc'):
        return 'First-photo appearance pattern'
    if feature.startswith('txt_svd'):
        return 'Description wording pattern'
    if _missing(value):
        return 'Value not available'
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    iv = int(round(v))

    if feature == 'dog':
        return 'Species: dog' if iv == 1 else 'Species: cat'
    if feature == 'age_months':
        return f'Age: {iv} {_plural(iv, "month")}'
    if feature == 'mixed_breed':
        return 'Mixed breed' if iv == 1 else 'Single breed'
    if feature == 'two_breeds':
        return 'Two breeds listed' if iv == 1 else 'One breed listed'
    if feature == 'gender':
        return _GENDER.get(iv, f'Gender code {iv}')
    if feature == 'maturity_size':
        return _MATURITY.get(iv, f'Size code {iv}')
    if feature == 'fur_length':
        return _FUR.get(iv, f'Fur code {iv}')
    if feature == 'vaccinated':
        return _VAX.get(iv, f'Vaccination code {iv}')
    if feature == 'dewormed':
        return _DEWORM.get(iv, f'Deworming code {iv}')
    if feature == 'sterilized':
        return _STERIL.get(iv, f'Neutering code {iv}')
    if feature == 'health':
        return _HEALTH.get(iv, f'Health code {iv}')
    if feature == 'quantity':
        return f'Quantity: {iv} {_plural(iv, "animal")} in the listing'
    if feature == 'fee':
        return 'Free adoption (RM 0)' if iv == 0 else f'Adoption fee: RM {iv}'
    if feature == 'state':
        return f'State: {STATE_NAMES.get(iv, iv)}'
    if feature == 'photos':
        return 'No photos in the listing' if iv == 0 else f'Photos: {iv} in the listing'
    if feature == 'videos':
        return 'No videos in the listing' if iv == 0 else f'Videos: {iv} in the listing'
    if feature == 'n_colors':
        return f'Colours listed: {iv}'
    if feature == 'has_name':
        return 'Has a name' if iv == 1 else 'No name given'
    if feature == 'desc_words':
        return f'Description length: {iv} {_plural(iv, "word")}'
    if feature == 'rescuer_listings':
        return f'Rescuer has {iv} {_plural(iv, "listing")} in this snapshot'
    if feature == 'mentions_spay_neuter':
        return 'Description mentions spay/neuter' if iv == 1 else 'No spay/neuter mention'
    if feature == 'mentions_vet':
        return 'Description mentions vet or medical care' if iv == 1 else 'No vet/medical mention'
    return feature.replace('_', ' ')


def make_reason(feature, value, contribution, direction):
    val = value
    if isinstance(val, (np.floating, float)) and np.isnan(val):
        val = None
    elif isinstance(val, (np.integer, np.floating)):
        val = val.item()
    return {
        'feature': feature,
        'group': group_for(feature),
        'text': reason_text(feature, value),
        'direction': direction,
        'contribution': round(float(contribution), 4),
        'value': val if isinstance(val, (int, float, str)) or val is None else str(val),
    }


def build_reasons(feature_names, values, contributions, top_up=4, top_down=2):
    """Pick the largest risk-increasing and risk-decreasing SHAP contributions.

    ``contributions`` is the booster's ``pred_contrib`` vector for one row
    (length n_features + 1; the last value is the bias term).
    """
    c = pd.Series(np.asarray(contributions[:len(feature_names)], dtype=float), index=feature_names)
    vals = pd.Series(values, index=feature_names)
    up = c[c > 0].sort_values(ascending=False).head(top_up)
    down = c[c < 0].sort_values().head(top_down)
    reasons = [make_reason(f, vals[f], v, 'up') for f, v in up.items()]
    reasons += [make_reason(f, vals[f], v, 'down') for f, v in down.items()]
    grouped = c.groupby(group_for).sum()
    grouped_out = {g: round(float(grouped.get(g, 0.0)), 4) for g in GROUP_LABELS}
    bias = float(contributions[-1])
    return reasons, grouped_out, bias
