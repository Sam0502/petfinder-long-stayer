"""Plain-language labels for TreeSHAP reason codes shown next to a risk score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.features import (
    BASE_COLUMNS, SENT_COLUMNS, META_COLUMNS, TEXT_SVD_COLUMNS, IMAGE_PC_COLUMNS,
    PROFILE_COLUMNS, ENGINEERED_COLUMNS, MULTI_PC_COLUMNS,
)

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


def _is_desc_engineered(feature):
    return feature.startswith('e_desc_') or feature.startswith('e_kw_')


def group_for(feature):
    if (feature == 'rescuer_listings' or feature in PROFILE_COLUMNS
            or feature in ('e_log_rescuer_listings', 'e_rescuer_single')):
        return 'rescuer'
    if (feature in SENT_COLUMNS or feature in TEXT_SVD_COLUMNS
            or _is_desc_engineered(feature)):
        return 'description'
    if feature in META_COLUMNS or feature in IMAGE_PC_COLUMNS or feature in MULTI_PC_COLUMNS:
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
    if feature.startswith('img_m'):
        return 'Multi-photo appearance pattern'
    if feature.startswith('txt_svd'):
        return 'Description wording pattern'
    if _missing(value):
        return 'Value not available'
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    iv = int(round(v))

    if feature in _PROFILE_TEXT:
        fmt = _PROFILE_TEXT[feature]
        return fmt(v, iv)
    if feature in _ENGINEERED_TEXT:
        fmt = _ENGINEERED_TEXT[feature]
        return fmt(v, iv)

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


_PROFILE_TEXT = {
    'rp_n': lambda v, iv: f'Rescuer has {iv} {_plural(iv, "listing")} in this snapshot',
    'rp_mean_has_photo': lambda v, iv: f'Share of rescuer listings with a photo: {v:.0%}',
    'rp_mean_PhotoAmt': lambda v, iv: f'Average photos per listing for this rescuer: {v:.1f}',
    'rp_mean_Age': lambda v, iv: f'Average age of this rescuer\'s listings: {v:.1f} months',
    'rp_mean_is_dog': lambda v, iv: f'Share of this rescuer\'s listings that are dogs: {v:.0%}',
    'rp_mean_mixed': lambda v, iv: f'Share of mixed-breed listings for this rescuer: {v:.0%}',
    'rp_mean_Fee': lambda v, iv: f'Average adoption fee for this rescuer: RM {v:.0f}',
    'rp_mean_Quantity': lambda v, iv: f'Average animals per listing for this rescuer: {v:.1f}',
    'rp_mean_desc_words': lambda v, iv: f'Average description length for this rescuer: {v:.0f} words',
    'rp_mean_steril_yes': lambda v, iv: f'Share sterilised among this rescuer\'s listings: {v:.0%}',
    'rp_mean_vacc_yes': lambda v, iv: f'Share vaccinated among this rescuer\'s listings: {v:.0%}',
    'rp_mean_has_name': lambda v, iv: f'Share named among this rescuer\'s listings: {v:.0%}',
    'rp_max_age': lambda v, iv: f'Oldest animal age for this rescuer: {iv} months',
    'rp_min_photos': lambda v, iv: f'Fewest photos on this rescuer\'s listings: {iv}',
    'rp_n_states': lambda v, iv: f'States this rescuer posts in: {iv}',
    'rp_age_minus_mean': lambda v, iv: f'Age vs this rescuer\'s average: {v:+.1f} months',
    'rp_photos_minus_mean': lambda v, iv: f'Photos vs this rescuer\'s average: {v:+.1f}',
    'rp_desc_minus_mean': lambda v, iv: f'Description words vs this rescuer\'s average: {v:+.0f}',
}

_ENGINEERED_TEXT = {
    'e_is_free': lambda v, iv: 'Free adoption (RM 0)' if iv == 1 else 'Adoption fee charged',
    'e_is_group': lambda v, iv: 'Group listing (more than one animal)' if iv == 1 else 'Single-animal listing',
    'e_fee_per_animal': lambda v, iv: f'Adoption fee per animal: RM {v:.1f}',
    'e_photos_per_animal': lambda v, iv: f'Photos per animal in the listing: {v:.1f}',
    'e_no_photo': lambda v, iv: 'No photos in the listing' if iv == 1 else 'Listing has photos',
    'e_one_photo': lambda v, iv: 'Only one photo in the listing' if iv == 1 else 'Not a single-photo listing',
    'e_log_age': lambda v, iv: f'Age (log scale): {v:.2f}',
    'e_log_rescuer_listings': lambda v, iv: f'Rescuer load (log scale): {v:.2f}',
    'e_rescuer_single': lambda v, iv: 'Rescuer has only this listing' if iv == 1 else 'Rescuer has several listings',
    'e_care_yes': lambda v, iv: f'Care flags marked yes: {iv} of 3',
    'e_care_unknown': lambda v, iv: f'Care flags not stated: {iv} of 3',
    'e_not_vaccinated': lambda v, iv: 'Vaccinated: no' if iv == 1 else 'Vaccinated: yes or not stated',
    'e_not_dewormed': lambda v, iv: 'Dewormed: no' if iv == 1 else 'Dewormed: yes or not stated',
    'e_not_sterilized': lambda v, iv: 'Sterilized: no' if iv == 1 else 'Sterilized: yes or not stated',
    'e_health_issue': lambda v, iv: 'Health: not healthy (injury/condition)' if iv == 1 else 'Health: healthy',
    'e_state_freq': lambda v, iv: f'Listings from this state in training: {iv}',
    'e_breed_freq': lambda v, iv: f'Listings of this breed in training: {iv}',
    'e_name_len': lambda v, iv: f'Name length: {iv} characters' if iv > 0 else 'No name given',
    'e_desc_chars': lambda v, iv: f'Description length: {iv} characters',
    'e_desc_words_calc': lambda v, iv: f'Description length: {iv} words',
    'e_desc_avg_word_len': lambda v, iv: f'Average word length: {v:.1f} characters',
    'e_desc_digits': lambda v, iv: f'Digits in description: {iv}',
    'e_desc_exclaim': lambda v, iv: f'Exclamation marks in description: {iv}',
    'e_desc_question': lambda v, iv: f'Question marks in description: {iv}',
    'e_desc_newlines': lambda v, iv: f'Line breaks in description: {iv}',
    'e_desc_upper_ratio': lambda v, iv: f'Uppercase share in description: {v:.0%}',
    'e_desc_non_ascii': lambda v, iv: f'Non-ASCII characters in description: {iv}',
    'e_kw_contact': lambda v, iv: 'Description mentions contact details' if iv == 1 else 'No contact details in description',
    'e_kw_urgent': lambda v, iv: 'Urgent wording in description' if iv == 1 else 'No urgent wording in description',
    'e_kw_free': lambda v, iv: 'Description mentions “free”' if iv == 1 else 'Description does not mention “free”',
    'e_kw_adopt': lambda v, iv: 'Description mentions adoption' if iv == 1 else 'No adoption wording in description',
    'e_kw_kitten': lambda v, iv: 'Description mentions kittens' if iv == 1 else 'No kitten wording in description',
    'e_kw_puppy': lambda v, iv: 'Description mentions puppies' if iv == 1 else 'No puppy wording in description',
    'e_kw_kids': lambda v, iv: 'Description mentions children or family' if iv == 1 else 'No children/family wording',
    'e_kw_litter': lambda v, iv: 'Description mentions litter or siblings' if iv == 1 else 'No litter/siblings wording',
    'e_kw_indoor': lambda v, iv: 'Description mentions indoor or apartment' if iv == 1 else 'No indoor/apartment wording',
    'e_kw_pure': lambda v, iv: 'Description mentions pure breed or pedigree' if iv == 1 else 'No pedigree wording',
}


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
