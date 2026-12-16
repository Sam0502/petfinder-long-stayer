"""Parsing and validation for fresh listing inputs to ``POST /api/score``."""
from __future__ import annotations

import base64
import binascii
import io
import re
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from app.errors import ApiError

# Raw listing fields accepted by the model (colors are coerced to 0/1 flags by the form).
INT_FIELDS: dict[str, tuple[int, int]] = {
    'Type': (1, 2), 'Age': (0, 600), 'Breed1': (0, 400), 'Breed2': (0, 400), 'Gender': (1, 3),
    'Color1': (0, 20), 'Color2': (0, 20), 'Color3': (0, 20), 'MaturitySize': (1, 4), 'FurLength': (1, 3),
    'Vaccinated': (1, 3), 'Dewormed': (1, 3), 'Sterilized': (1, 3), 'Health': (1, 4), 'Quantity': (1, 100),
    'Fee': (0, 100_000), 'State': (0, 99_999), 'VideoAmt': (0, 100), 'PhotoAmt': (0, 100),
}
DEFAULTS: dict[str, Any] = {
    'Type': 1, 'Age': 12, 'Breed1': 0, 'Breed2': 0, 'Gender': 3, 'Color1': 0, 'Color2': 0, 'Color3': 0,
    'MaturitySize': 2, 'FurLength': 2, 'Vaccinated': 3, 'Dewormed': 3, 'Sterilized': 3, 'Health': 1,
    'Quantity': 1, 'Fee': 0, 'VideoAmt': 0, 'PhotoAmt': 0, 'Name': '', 'Description': '',
}
FIELD_LABELS: dict[str, str] = {
    'Type': 'Species', 'Age': 'Age', 'Breed1': 'Breed 1', 'Breed2': 'Breed 2', 'Gender': 'Gender',
    'Color1': 'Color 1', 'Color2': 'Color 2', 'Color3': 'Color 3', 'MaturitySize': 'Size',
    'FurLength': 'Fur length', 'Vaccinated': 'Vaccinated', 'Dewormed': 'Dewormed',
    'Sterilized': 'Sterilised', 'Health': 'Health', 'Quantity': 'Quantity', 'Fee': 'Fee',
    'State': 'State', 'VideoAmt': 'Videos', 'PhotoAmt': 'Photos', 'Name': 'Name',
    'Description': 'Description', 'rescuer_listings': 'Rescuer listings',
}
FORMAT_LABELS = {'JPEG': 'JPEG', 'JPG': 'JPEG', 'PNG': 'PNG', 'WEBP': 'WebP'}
ALLOWED_FORMATS = set(FORMAT_LABELS)

Image.MAX_IMAGE_PIXELS = 40_000_000


def _as_int(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError('bool is not an int')
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if raw != int(raw):
            raise ValueError('not whole')
        return int(raw)
    text = str(raw).strip()
    if not re.fullmatch(r'[+-]?\d+', text):
        raise ValueError('not an integer')
    return int(text)


def parse_listing_fields(data: dict, max_description_len: int) -> tuple[dict, int]:
    """Validate raw form/JSON fields. Returns (listing_dict, rescuer_listings)."""
    fields: dict[str, str] = {}
    listing: dict[str, Any] = {'RescuerID': '__new__'}

    for name, (lo, hi) in INT_FIELDS.items():
        raw = data.get(name)
        if raw is None or (isinstance(raw, str) and raw.strip() == ''):
            if name == 'State':
                listing[name] = None
                continue
            if name in ('Type', 'Age'):
                fields[name] = f"{FIELD_LABELS[name]} is required."
                continue
            listing[name] = DEFAULTS[name]
            continue
        try:
            value = _as_int(raw)
        except (TypeError, ValueError):
            fields[name] = f"Enter a whole number for {FIELD_LABELS[name].lower()} ({lo} to {hi})."
            continue
        if not (lo <= value <= hi):
            fields[name] = f"{FIELD_LABELS[name]} must be between {lo} and {hi}."
            continue
        listing[name] = value
    # Any provided State, even outside the training categories (e.g. Perlis 41380),
    # is passed through: the feature builder maps unseen states to missing.
    if listing.get('State') is not None and 'State' in fields:
        listing['State'] = None
    if 'Breed2' in fields:
        listing['Breed2'] = 0

    name = data.get('Name')
    if name is None:
        name = ''
    if not isinstance(name, str):
        fields['Name'] = 'Name must be text.'
    elif len(name.strip()) > 100:
        fields['Name'] = 'Keep the name under 100 characters.'
    else:
        listing['Name'] = name.strip() or None

    desc = data.get('Description')
    if desc is None:
        desc = ''
    if not isinstance(desc, str):
        fields['Description'] = 'Description must be text.'
    elif len(desc) > max_description_len:
        fields['Description'] = f'Keep the description under {max_description_len:,} characters.'
    else:
        listing['Description'] = desc

    raw_rescuer = data.get('rescuer_listings', 1)
    rescuer_listings = 1
    if raw_rescuer is None or (isinstance(raw_rescuer, str) and raw_rescuer.strip() == ''):
        raw_rescuer = 1
    try:
        rescuer_listings = _as_int(raw_rescuer)
        if not (1 <= rescuer_listings <= 500):
            raise ValueError
    except (TypeError, ValueError):
        fields['rescuer_listings'] = 'Enter a whole number between 1 and 500 for the rescuer’s listing count.'

    if fields:
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.', fields=fields)
    return listing, rescuer_listings


def open_upload_image(raw: bytes, max_bytes: int) -> Image.Image:
    """Validate + safely decode an uploaded image into a stripped RGB PIL image."""
    if not raw:
        raise ApiError(400, 'invalid_photo', 'The uploaded photo was empty. Choose a JPEG, PNG or WebP image.',
                       fields={'photo': 'The uploaded photo was empty.'})
    if len(raw) > max_bytes:
        raise ApiError(413, 'photo_too_large',
                       f'That photo is larger than {max_bytes // (1024 * 1024)} MB. Choose a smaller image.',
                       fields={'photo': f'Photo is larger than {max_bytes // (1024 * 1024)} MB.'})
    msg = 'That file could not be read as a JPEG, PNG or WebP image. Try another photo.'
    try:
        probe = Image.open(io.BytesIO(raw))
        fmt = (probe.format or '').upper()
        probe.verify()
        if fmt not in ALLOWED_FORMATS:
            raise ValueError('format')
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        img.load()
        if img.width < 1 or img.height < 1:
            raise ValueError('empty')
        img = img.convert('RGB')
        img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise ApiError(400, 'invalid_photo', msg, fields={'photo': msg})
    return img


def decode_photo_base64(value: str, max_bytes: int) -> bytes:
    text = str(value or '').strip()
    if text.startswith('data:'):
        text = text.split(',', 1)[1] if ',' in text else ''
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        msg = 'The photo data could not be decoded. Send a JPEG, PNG or WebP image.'
        raise ApiError(400, 'invalid_photo', msg, fields={'photo': msg})
    return raw


def public_listing_from_score(data: dict, listing: dict, rescuer_listings: int) -> dict:
    """Echo of the validated listing for UI/debug (no photo bytes)."""
    return {'listing': {k: v for k, v in listing.items() if k != 'RescuerID'},
            'rescuer_listings': rescuer_listings}


def color_count(listing: dict) -> int:
    return sum(1 for k in ('Color1', 'Color2', 'Color3') if int(listing.get(k) or 0) > 0)
