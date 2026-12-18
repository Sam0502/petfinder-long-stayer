"""FastAPI application: JSON API + static SPA for Sponsor a Long-Stayer."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.datastructures import UploadFile as StarletteUploadFile

from app import abuse
from app.config import STATIC_DIR, settings
from app.db import get_conn, write_tx
from app.errors import (
    ApiError, api_error_handler, display_name, error_payload, human_time_left, iso, mask_bucket,
    mask_email, month_label, month_start_iso, now_dt, parse_iso,
)
from app.features import FEATURE_COLUMNS
from app.model_service import ModelService
from app.payments import gateway, validate_card
from app.schemas import CheckoutIn, FlagActionIn, LoginIn, MatchIn, StatusIn, UpdateIn
from app.score_input import (
    decode_photo_base64, open_upload_image, parse_listing_fields, public_listing_from_score,
)
from app.security import (
    hash_password, ip_hash, make_challenge, make_session, new_reference, read_session,
    verify_challenge, verify_password,
)
from app.seed import seed_database, is_seeded

log = logging.getLogger('app')

# Some minimal containers / Windows registries lack WebP (and occasionally JS/SVG) mappings,
# which matters because static assets are served with X-Content-Type-Options: nosniff.
mimetypes.add_type('image/webp', '.webp')
mimetypes.add_type('image/svg+xml', '.svg')
mimetypes.add_type('text/javascript', '.js')
mimetypes.add_type('text/css', '.css')

EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$')
IDEMPOTENCY_RE = re.compile(r'^[A-Za-z0-9_-]{8,80}$')
BRAND_BY_ID = {b['id']: b for b in settings.brands}
BAND_KEYS = ('critical', 'high', 'watch', 'lower')
BAND_NAMES = {'critical': 'Critical', 'high': 'High', 'watch': 'Watch', 'lower': 'Lower'}
BAND_RANGES = {'critical': 'Riskiest 10%', 'high': '80th–90th percentile', 'watch': '50th–80th percentile',
               'lower': 'Safest half'}
STATUS_LABELS = {'paid': 'Payment pending', 'allocated': 'Allocated to rescuer', 'released': 'Released to rescuer',
                 'refunded': 'Refunded (simulated)', 'failed': 'Payment failed'}
FLAG_KIND_LABELS = {'large_pledge': 'Large pledge review', 'decline_burst': 'Decline burst'}
AVAILABILITY_LABELS = {'available': 'available', 'reserved': 'reserved', 'medical_hold': 'on medical hold'}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    t0 = time.time()
    summary = seed_database()
    svc = None
    model_err = None
    try:
        svc = ModelService(settings.bundle_dir)
    except Exception as exc:  # degrade gracefully: catalog + ledger still work
        model_err = f'{type(exc).__name__}: {exc}'
        log.exception('model bundle failed to load; /api/score disabled')
    rb = _read_json(settings.bundle_dir / 'risk_bundle.json')
    model_path = settings.bundle_dir / rb.get('model_file', 'long_stay_model.json')
    sha = _file_sha256(model_path) if model_path.exists() else 'missing'
    app.state.svc = svc
    app.state.model_sha256 = sha
    app.state.model_error = model_err
    app.state.created_utc = iso(now_dt())
    app.state.bands = _read_json(settings.bundle_dir / 'bands.json')
    app.state.metrics = _read_json(settings.bundle_dir / 'metrics.json')
    log.info('startup model_sha256=%s bundle_version=%s model_loaded=%s seeded=%s boot_ms=%d',
             sha[:16], app.state.metrics.get('bundle_version'), svc is not None, summary.get('seeded'),
             int((time.time() - t0) * 1000))
    yield


app = FastAPI(title='Sponsor a Long-Stayer', version='1.0.0', docs_url=None, redoc_url=None,
              openapi_url=None, lifespan=lifespan)
app.add_exception_handler(ApiError, api_error_handler)


# --------------------------------------------------------------------------- exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, exc: RequestValidationError) -> JSONResponse:
    fields: dict[str, str] = {}
    for err in exc.errors():
        loc = [str(x) for x in err.get('loc', ())]
        if err.get('type') == 'json_invalid':
            return JSONResponse(status_code=400, content=error_payload('invalid_json', 'Send a valid JSON body.'))
        if loc and loc[0] in ('body', 'query', 'path'):
            loc = loc[1:]
        field = '.'.join(loc) or 'body'
        typ = err.get('type', '')
        if typ == 'missing':
            msg = 'This field is required.'
        elif typ in ('int_parsing', 'int_type', 'int_from_float'):
            msg = 'Enter a whole number.'
        elif typ in ('string_type', 'string_type'):
            msg = 'Enter text.'
        else:
            msg = err.get('msg') or 'Invalid value.'
        fields[field] = msg
    return JSONResponse(status_code=422,
                        content=error_payload('validation_error', 'Please check the highlighted fields.', fields))


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_, exc: StarletteHTTPException) -> JSONResponse:
    if exc.status_code == 404:
        code, msg = 'not_found', 'The requested resource was not found.'
    elif exc.status_code == 405:
        code, msg = 'method_not_allowed', 'That method is not allowed for this endpoint.'
    elif exc.status_code == 413:
        code, msg = 'too_large', 'The request is too large.'
    else:
        code, msg = 'http_error', 'The request could not be completed.'
    return JSONResponse(status_code=exc.status_code, content=error_payload(code, msg),
                        headers=getattr(exc, 'headers', None))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception('unhandled error on %s %s', request.method, request.url.path)
    return JSONResponse(status_code=500,
                        content=error_payload('server_error', 'Something went wrong on our side. Please try again.'))


# --------------------------------------------------------------------------- middleware
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
       "form-action 'self'")


@app.middleware('http')
async def security_middleware(request: Request, call_next):
    if request.method in ('POST', 'PUT', 'PATCH', 'DELETE') and request.url.path.startswith('/api/'):
        origin = request.headers.get('origin')
        host = request.headers.get('host', '')
        if origin:
            if urlparse(origin).netloc != host:
                return JSONResponse(status_code=403, content=error_payload(
                    'cross_origin', 'Cross-origin requests are not allowed.'))
        elif request.headers.get('sec-fetch-site') == 'cross-site':
            return JSONResponse(status_code=403, content=error_payload(
                'cross_origin', 'Cross-origin requests are not allowed.'))
    response = await call_next(request)
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('Referrer-Policy', 'no-referrer')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Content-Security-Policy', CSP)
    response.headers.setdefault('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
    response.headers.setdefault('Cross-Origin-Opener-Policy', 'same-origin')
    if request.url.path.startswith('/api/'):
        response.headers.setdefault('Cache-Control', 'no-store')
    return response


# --------------------------------------------------------------------------- request helpers
def client_ip(request: Request) -> str:
    if settings.trust_proxy:
        xff = request.headers.get('x-forwarded-for', '')
        if xff.strip():
            return xff.split(',')[0].strip()
    return request.client.host if request.client else 'unknown'


def ip_bucket(request: Request) -> str:
    return f'ip:{ip_hash(client_ip(request))}'


def public_user(row) -> dict:
    d = dict(row)
    return {
        'id': d['id'], 'email': d['email'], 'display_name': d['display_name'], 'role': d['role'],
        'org_type': d.get('org_type'), 'blurb': d.get('blurb'), 'state_name': d.get('state_name'),
        'verified': bool(d.get('verified', 1)), 'is_demo': bool(d.get('is_demo', 1)),
        'rescuer_id': d['id'] if d['role'] == 'rescuer' else None,
    }


def current_user(request: Request) -> dict | None:
    token = request.cookies.get(settings.cookie_name)
    data = read_session(token)
    if not data:
        return None
    with get_conn() as conn:
        row = conn.execute(
            'SELECT id, display_name, email, role, org_type, blurb, state_name, is_demo, verified '
            'FROM rescuers WHERE id = ?', (data['sub'],)).fetchone()
    return public_user(row) if row else None


def require_user(request: Request) -> dict:
    user = current_user(request)
    if not user:
        raise ApiError(401, 'not_authenticated', 'Please sign in to continue.')
    return user


def require_rescuer(request: Request) -> dict:
    user = require_user(request)
    if user['role'] != 'rescuer':
        raise ApiError(403, 'forbidden', 'This area is for rescuer accounts.')
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user['role'] != 'admin':
        raise ApiError(403, 'forbidden', 'Admin account required.')
    return user


def get_svc(request: Request) -> ModelService:
    svc = getattr(request.app.state, 'svc', None)
    if svc is None:
        raise ApiError(503, 'model_unavailable', 'The scoring model is not loaded right now. The catalog still works.')
    return svc


def _base(meta: dict) -> str:
    return meta['bundle_version']


# --------------------------------------------------------------------------- health / meta / challenge
@app.get('/api/health')
def health(request: Request) -> dict:
    svc = getattr(request.app.state, 'svc', None)
    with get_conn() as conn:
        pets = conn.execute('SELECT COUNT(*) AS c FROM pets').fetchone()['c']
    return {
        'status': 'ok' if svc is not None else 'degraded',
        'model_loaded': svc is not None,
        'model_sha256': request.app.state.model_sha256,
        'bundle_version': request.app.state.metrics.get('bundle_version'),
        'created_utc': request.app.state.created_utc,
        'pets': int(pets),
    }


@app.get('/api/meta')
def meta(request: Request) -> dict:
    bands = request.app.state.bands
    metrics = request.app.state.metrics
    svc = getattr(request.app.state, 'svc', None)
    with get_conn() as conn:
        states = [{'code': r['state_code'], 'name': r['state_name'], 'pets': int(r['c'])}
                  for r in conn.execute('SELECT state_code, state_name, COUNT(*) AS c FROM pets '
                                        'GROUP BY state_code, state_name ORDER BY state_name')]
        counts = {r['availability']: int(r['c']) for r in conn.execute(
            'SELECT availability, COUNT(*) AS c FROM pets GROUP BY availability')}
        cats = {r['species']: int(r['c']) for r in conn.execute(
            'SELECT species, COUNT(*) AS c FROM pets GROUP BY species')}
    return {
        'bundle_version': metrics.get('bundle_version'),
        'model_sha256': request.app.state.model_sha256,
        'model_loaded': svc is not None,
        'bands': {'cutoffs': bands['cutoffs'], 'bands': bands['bands']},
        'cap_cents': settings.cap_cents,
        'min_amount_cents': settings.min_amount_cents,
        'max_amount_cents': settings.max_amount_cents,
        'large_pledge_cents': settings.large_pledge_cents,
        'tiers': {'one_time': settings.one_time_tiers, 'monthly': settings.monthly_tiers},
        'brands': settings.brands,
        'states': states,
        'catalog': {'total': sum(counts.values()), 'by_availability': counts, 'by_species': cats,
                    'month_label': month_label()},
        'limits': {'score_per_window': settings.score_limit, 'score_window_minutes': settings.score_window // 60,
                   'checkout_hourly_per_ip': settings.checkout_hourly, 'checkout_daily_per_ip': settings.checkout_daily,
                   'checkout_hourly_per_email': settings.email_hourly, 'decline_limit': settings.decline_limit,
                   'decline_window_minutes': settings.decline_window // 60},
        'metrics': metrics,
        'links': {'notebook': settings.notebook_url, 'repo': settings.repo_url, 'video': settings.video_url},
    }


@app.get('/api/challenge')
def challenge() -> dict:
    return make_challenge()


# --------------------------------------------------------------------------- feed + pet detail
def _parse_bool_filter(value: str | None, field: str) -> bool | None:
    if value is None or value == '':
        return None
    low = value.strip().lower()
    if low in ('true', '1', 'yes'):
        return True
    if low in ('false', '0', 'no'):
        return False
    raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                   fields={field: "Use 'true' or 'false'."})


def _feed_filters(species, band, state, has_photo, q) -> tuple[list[str], list[Any]]:
    clauses = ["p.availability = 'available'"]
    params: list[Any] = []
    if species is not None and species != '':
        if species not in ('dog', 'cat'):
            raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                           fields={'species': "Choose 'dog' or 'cat'."})
        clauses.append('p.species = ?')
        params.append(species)
    if band is not None and band != '':
        if band not in BAND_KEYS:
            raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                           fields={'band': 'Choose critical, high, watch or lower.'})
        clauses.append('p.band = ?')
        params.append(band)
    if state is not None:
        clauses.append('p.state_code = ?')
        params.append(int(state))
    hp = _parse_bool_filter(has_photo, 'has_photo')
    if hp is not None:
        clauses.append('p.has_photo = ?')
        params.append(1 if hp else 0)
    if q is not None and q.strip():
        needle = '%' + q.strip().lower()[:80] + '%'
        clauses.append("(LOWER(COALESCE(p.name, '')) LIKE ? OR LOWER(p.breed_label) LIKE ? OR "
                       "LOWER(p.description) LIKE ? OR LOWER(p.id) LIKE ? OR LOWER(COALESCE(p.state_name, '')) LIKE ? "
                       "OR LOWER(r.display_name) LIKE ? OR LOWER(p.rescuer_id) LIKE ?)")
        params.extend([needle] * 7)
    return clauses, params


def _top_reasons(reasons: list[dict], k: int = 2) -> list[dict]:
    ordered = sorted(reasons, key=lambda r: -abs(float(r.get('contribution') or 0)))
    return ordered[:k]


def _feed_item(row, cap_cents: int) -> dict:
    d = dict(row)
    reasons = json.loads(d.get('reasons_json') or '[]')
    pledged = int(d.get('pledged_cents') or 0)
    return {
        'id': d['id'], 'name': d['name'], 'display_name': display_name(d['name'], d['species']),
        'species': d['species'], 'age_months': d['age_months'], 'state_name': d['state_name'],
        'state_code': d['state_code'], 'breed': d['breed_label'], 'fee': d['fee'], 'photo_amt': d['photo_amt'],
        'has_photo': bool(d['has_photo']), 'thumb': d['thumb_path'], 'hero': d['hero_path'],
        'risk': d['risk'], 'risk_pct': d['risk_pct'], 'band': d['band'], 'availability': d['availability'],
        'rank_test': d['rank_test'], 'rescuer_id': d['rescuer_id'], 'rescuer_name': d['rescuer_name'],
        'rescuer_verified': bool(d['rescuer_verified']), 'rescuer_listings': d['rescuer_listings'],
        'reasons': _top_reasons(reasons, 2), 'pledged_cents': pledged, 'cap_cents': cap_cents,
        'remaining_cents': max(0, cap_cents - pledged), 'rescored_at': d['rescored_at'],
    }


def _select_pets_sql(where_sql: str, order_sql: str = 'p.risk DESC, p.id ASC LIMIT ? OFFSET ?') -> str:
    return (
        'WITH month AS (SELECT pet_id, COALESCE(SUM(amount_cents), 0) AS pledged FROM pledges '
        "WHERE status IN ('paid', 'allocated', 'released') AND created_at >= ? GROUP BY pet_id) "
        'SELECT p.*, COALESCE(m.pledged, 0) AS pledged_cents, r.display_name AS rescuer_name, '
        'r.org_type AS rescuer_org, r.blurb AS rescuer_blurb, r.state_name AS rescuer_state, '
        'r.verified AS rescuer_verified, r.is_demo AS rescuer_is_demo '
        'FROM pets p JOIN rescuers r ON r.id = p.rescuer_id LEFT JOIN month m ON m.pet_id = p.id '
        f'WHERE {where_sql} ORDER BY {order_sql}'
    )


@app.get('/api/pets')
def list_pets(request: Request, species: str | None = None, band: str | None = None, state: int | None = None,
              has_photo: str | None = None, q: str | None = None, sort: str = 'risk',
              page: int = Query(1, ge=1, le=1000), limit: int = Query(12, ge=1, le=48)) -> dict:
    if sort != 'risk':
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'sort': 'Only sort=risk is supported.'})
    clauses, params = _feed_filters(species, band, state, has_photo, q)
    where_sql = ' AND '.join(clauses)
    month_start = month_start_iso()
    with get_conn() as conn:
        total = int(conn.execute(
            f'SELECT COUNT(*) AS c FROM pets p JOIN rescuers r ON r.id = p.rescuer_id WHERE {where_sql}',
            params).fetchone()['c'])
        rows = conn.execute(_select_pets_sql(where_sql),
                            [month_start, *params, limit, (page - 1) * limit]).fetchall()
    items = [_feed_item(r, settings.cap_cents) for r in rows]
    return {'items': items, 'total': total, 'page': page, 'limit': limit,
            'has_more': page * limit < total}


@app.get('/api/pets/{pet_id}')
def get_pet(pet_id: str, request: Request) -> dict:
    month_start = month_start_iso()
    with get_conn() as conn:
        row = conn.execute(_select_pets_sql('p.id = ?', 'p.id'), [month_start, pet_id]).fetchone()
        if not row:
            raise ApiError(404, 'pet_not_found', 'We couldn’t find that pet in the demo catalog.')
        updates = [dict(r) for r in conn.execute(
            'SELECT id, note, is_example, created_at FROM pet_updates WHERE pet_id = ? '
            'ORDER BY created_at DESC, id DESC', (pet_id,)).fetchall()]
        sim_rows = conn.execute(_select_pets_sql(
            "p.species = ? AND p.id != ? AND p.availability = 'available'", 'p.risk DESC, p.id ASC LIMIT 4'),
            [month_start, row['species'], pet_id]).fetchall()
    item = _feed_item(row, settings.cap_cents)
    d = dict(row)
    reasons = json.loads(d['reasons_json'] or '[]')
    grouped = json.loads(d['grouped_json'] or '{}')
    band_info = request.app.state.bands['bands'][row['band']]
    svc = getattr(request.app.state, 'svc', None)
    state_codes = set(svc.state_categories) if svc is not None else {
        41324, 41325, 41326, 41327, 41330, 41332, 41335, 41336, 41342, 41345, 41361, 41367, 41401, 41415}
    item.update({
        'description': d['description'], 'quantity': d['quantity'], 'video_amt': d['video_amt'],
        'reasons': reasons, 'grouped': grouped,
        'band_info': {'key': row['band'], 'label': BAND_NAMES[row['band']], 'range': BAND_RANGES[row['band']],
                      'oof_rate_pct': band_info['oof_rate_pct'], 'share_pct': band_info['share_pct'],
                      'listings': band_info['listings']},
        'state_seen_in_training': d['state_code'] in state_codes,
        'rank_total': request.app.state.metrics.get('data', {}).get('test_listings'),
        'updates': updates,
        'rescuer': {'id': d['rescuer_id'], 'display_name': d['rescuer_name'], 'org_type': d['rescuer_org'],
                    'blurb': d['rescuer_blurb'], 'state_name': d['rescuer_state'],
                    'verified': bool(d['rescuer_verified']), 'is_demo': bool(d['rescuer_is_demo'])},
        'similar': [_feed_item(r, settings.cap_cents) for r in sim_rows],
        'month_label': month_label(),
    })
    return item


# --------------------------------------------------------------------------- checkout helpers
def _validate_checkout(payload: CheckoutIn, now) -> tuple[dict[str, str], dict]:
    fields: dict[str, str] = {}
    pet_id = (payload.pet_id or '').strip()
    if not pet_id or len(pet_id) > 64:
        fields['pet_id'] = 'Choose a pet to sponsor.'
    amount = payload.amount_cents
    if not isinstance(amount, int) or amount < settings.min_amount_cents:
        fields['amount_cents'] = f'Sponsorship amounts start at RM {settings.min_amount_cents // 100}.'
    elif amount > settings.max_amount_cents:
        fields['amount_cents'] = f'Sponsorships are capped at RM {settings.max_amount_cents // 100} per pledge.'
    cadence = (payload.cadence or '').strip()
    if cadence not in ('one_time', 'monthly'):
        fields['cadence'] = 'Choose one-time or monthly.'
    name = (payload.donor_name or '').strip()
    if len(name) < 2:
        fields['donor_name'] = 'Enter the name for the receipt (at least 2 characters).'
    elif len(name) > 80:
        fields['donor_name'] = 'Keep the name under 80 characters.'
    email = (payload.donor_email or '').strip().lower()
    if not email:
        fields['donor_email'] = 'Enter an email address for the receipt.'
    elif len(email) > 254 or not EMAIL_RE.match(email):
        fields['donor_email'] = 'Enter an email address in the correct format, like name@example.com.'
    message = (payload.donor_message or '').strip()
    if len(message) > settings.max_message_len:
        fields['donor_message'] = f'Keep the message under {settings.max_message_len} characters.'
    idem = (payload.idempotency_key or '').strip()
    if not IDEMPOTENCY_RE.match(idem):
        fields['idempotency_key'] = 'Reload the page to get a fresh checkout key.'
    card_errors, card = validate_card(payload.card.model_dump(), now)
    fields.update(card_errors)
    clean = {'pet_id': pet_id, 'amount_cents': int(amount) if isinstance(amount, int) else 0,
             'cadence': cadence, 'donor_name': name, 'donor_email': email, 'donor_message': message or None,
             'idempotency_key': idem, 'card': card}
    return fields, clean


def _pledge_public(row) -> dict:
    d = dict(row)
    brand = BRAND_BY_ID.get(d.get('brand_match') or '')
    return {
        'reference': d['reference'], 'pet_id': d['pet_id'], 'amount_cents': d['amount_cents'],
        'cadence': d['cadence'], 'status': d['status'], 'status_label': STATUS_LABELS.get(d['status'], d['status']),
        'donor_name': d['donor_name'], 'donor_email_masked': mask_email(d['donor_email']),
        'donor_message': d.get('donor_message'), 'last4': d.get('last4'),
        'brand_match': {'id': brand['id'], 'name': brand['name']} if brand else None,
        'is_example': bool(d.get('is_example')), 'created_at': d['created_at'], 'released_at': d.get('released_at'),
        'closed_at': d.get('closed_at'),
    }


@app.post('/api/checkout', status_code=201)
def checkout(payload: CheckoutIn, request: Request) -> JSONResponse:
    now = now_dt()
    bucket = ip_bucket(request)
    iph = ip_hash(client_ip(request))
    hour_ago = iso(now - timedelta(hours=1))
    month_start = month_start_iso(now)
    email_norm = (payload.donor_email or '').strip().lower()
    key = (payload.idempotency_key or '').strip()

    with get_conn() as conn:
        # 1) Idempotent replay (also catches double-submits that arrive after the pledge was stored).
        if key:
            existing = conn.execute('SELECT * FROM pledges WHERE idempotency_key = ?', (key,)).fetchone()
            if existing:
                same = (existing['pet_id'] == (payload.pet_id or '').strip()
                        and existing['amount_cents'] == payload.amount_cents
                        and existing['cadence'] == (payload.cadence or '').strip()
                        and existing['donor_email'] == email_norm)
                if same:
                    return JSONResponse(status_code=200, content={
                        'reference': existing['reference'], 'status': existing['status'], 'idempotent': True,
                        'receipt_url': f'/receipt/{existing["reference"]}'})
                raise ApiError(409, 'idempotency_conflict',
                               'This submission key was already used for a different sponsorship. '
                               'Reload checkout and try again.')

        # 2) Rate limits: IP hourly + daily, decline pause, then email velocity.
        abuse.check_limit(conn, bucket, 'checkout_attempt', settings.checkout_hourly, 3600,
                          f'Too many checkout attempts from this network. Try again in {{wait}}.')
        abuse.check_limit(conn, bucket, 'checkout_attempt', settings.checkout_daily, 86_400,
                          f'Daily checkout limit reached for this network. Try again in {{wait}}.')
        abuse.check_decline_pause(conn, bucket, now)
        abuse.record_event(conn, bucket, 'checkout_attempt', now)

        if email_norm and EMAIL_RE.match(email_norm) and len(email_norm) <= 254:
            cnt = int(conn.execute(
                'SELECT COUNT(*) AS c FROM pledges WHERE donor_email = ? AND created_at >= ?',
                (email_norm, hour_ago)).fetchone()['c'])
            if cnt >= settings.email_hourly:
                retry = 3600
                raise ApiError(429, 'email_limit',
                               f'This email has already made {cnt} sponsorships in the last hour. '
                               f'Try again in {human_time_left(retry)}.',
                               headers={'Retry-After': str(retry)}, extra={'retry_after_seconds': retry})

        # 3) Honeypot + field validation + challenge.
        if (payload.honeypot or '').strip():
            raise ApiError(400, 'bot_blocked',
                           'Your submission looked automated and was blocked. If you are a person, reload the page and try again.')
        fields, clean = _validate_checkout(payload, now)
        if not verify_challenge(payload.challenge_token, payload.challenge_answer):
            fields['challenge_answer'] = ('That answer didn’t match the security question. '
                                          'Refresh the question and try again.')
        if fields:
            raise ApiError(422, 'validation_error', 'Please check the highlighted fields.', fields=fields)

        # 4) Pet availability + per-pet monthly cap.
        pet = conn.execute(
            'SELECT p.id, p.availability, r.display_name AS rescuer_name FROM pets p '
            'JOIN rescuers r ON r.id = p.rescuer_id WHERE p.id = ?', (clean['pet_id'],)).fetchone()
        if not pet:
            raise ApiError(404, 'pet_not_found', 'We couldn’t find that pet in the demo catalog.')
        if pet['availability'] != 'available':
            raise ApiError(409, 'pet_unavailable',
                           f'This pet is marked {AVAILABILITY_LABELS.get(pet["availability"], pet["availability"])}, '
                           'so sponsorship is paused. Choose another pet from the feed.')
        pledged = abuse.month_pledged(conn, clean['pet_id'], month_start)
        remaining = settings.cap_cents - pledged
        if remaining <= 0:
            raise ApiError(409, 'cap_exceeded',
                           f'This pet has reached its RM {settings.cap_cents // 100} sponsorship cap for {month_label(now)}. '
                           'Choose another pet or come back next month.',
                           extra={'cap_cents': settings.cap_cents, 'pledged_cents': pledged, 'remaining_cents': 0})
        if clean['amount_cents'] > remaining:
            raise ApiError(409, 'cap_exceeded',
                           f'Only RM {remaining / 100:.2f} of this month’s RM {settings.cap_cents // 100} cap is still '
                           f'open for this pet. Lower the amount or choose another pet.',
                           extra={'cap_cents': settings.cap_cents, 'pledged_cents': pledged,
                                  'remaining_cents': remaining})

        # 5) Simulated charge (in memory; card never stored).
        result = gateway.charge(clean['card'], clean['amount_cents'])
        if not result.approved:
            abuse.record_event(conn, bucket, 'checkout_declined', now)
            times = abuse.recent_events(conn, bucket, 'checkout_declined', settings.decline_window, now)
            if len(times) >= settings.decline_limit:
                abuse.open_flag(
                    conn, 'decline_burst', f'ip:{iph[:12]}',
                    f'{len(times)} declined card attempts within {settings.decline_window // 60} minutes from one '
                    'network. Checkout is paused automatically for that network.', now)
            raise ApiError(402, result.decline_code or 'card_declined',
                           result.message or 'The card was declined (simulated). No money moved.',
                           extra={'last4': result.last4})

    # 6) Persist inside a serialised write transaction, re-checking availability and cap (race guard).
    with write_tx() as conn:
        existing = conn.execute('SELECT * FROM pledges WHERE idempotency_key = ?', (key,)).fetchone()
        if existing:
            if (existing['pet_id'] == clean['pet_id'] and existing['amount_cents'] == clean['amount_cents']
                    and existing['donor_email'] == clean['donor_email']):
                return JSONResponse(status_code=200, content={
                    'reference': existing['reference'], 'status': existing['status'], 'idempotent': True,
                    'receipt_url': f'/receipt/{existing["reference"]}'})
            raise ApiError(409, 'idempotency_conflict', 'This submission key was already used for a different sponsorship.')
        pet = conn.execute('SELECT availability FROM pets WHERE id = ?', (clean['pet_id'],)).fetchone()
        if not pet or pet['availability'] != 'available':
            raise ApiError(409, 'pet_unavailable', 'This pet is no longer available for sponsorship. Choose another pet.')
        pledged = abuse.month_pledged(conn, clean['pet_id'], month_start)
        remaining = settings.cap_cents - pledged
        if clean['amount_cents'] > remaining:
            raise ApiError(409, 'cap_exceeded',
                           f'Only RM {max(0, remaining) / 100:.2f} of this month’s RM {settings.cap_cents // 100} cap is still '
                           'open for this pet. Lower the amount or choose another pet.',
                           extra={'cap_cents': settings.cap_cents, 'pledged_cents': pledged,
                                  'remaining_cents': max(0, remaining)})
        ref = new_reference('PL', 10)
        while conn.execute('SELECT 1 FROM pledges WHERE reference = ?', (ref,)).fetchone():
            ref = new_reference('PL', 10)
        now_s = iso(now)
        conn.execute(
            "INSERT INTO pledges (reference, pet_id, donor_name, donor_email, amount_cents, cadence, status, "
            "brand_match, donor_message, last4, ip_hash, idempotency_key, is_example, created_at, released_at, "
            "closed_at) VALUES (?, ?, ?, ?, ?, ?, 'allocated', NULL, ?, ?, ?, ?, 0, ?, NULL, NULL)",
            (ref, clean['pet_id'], clean['donor_name'], clean['donor_email'], clean['amount_cents'],
             clean['cadence'], clean['donor_message'], result.last4, iph, key, now_s))
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES (?, 'pledge.created', 'pledge', ?, ?, ?)",
            (f'donor:{mask_email(clean["donor_email"])}', ref,
             json.dumps({'pet_id': clean['pet_id'], 'amount_cents': clean['amount_cents'],
                         'cadence': clean['cadence'], 'last4': result.last4, 'gateway': gateway.name},
                        separators=(',', ':')), now_s))
        if clean['amount_cents'] > settings.large_pledge_cents:
            abuse.open_flag(
                conn, 'large_pledge', ref,
                f'Sponsorship of RM {clean["amount_cents"] / 100:,.2f} is above the '
                f'RM {settings.large_pledge_cents // 100} review threshold. Approve, dismiss, or refund it (simulated).',
                now)
    return JSONResponse(status_code=201, content={
        'reference': ref, 'status': 'allocated', 'receipt_url': f'/receipt/{ref}',
        'message': 'Simulated payment approved and allocated to the rescuer.'})


@app.get('/api/receipts/{reference}')
def receipt(reference: str, request: Request) -> dict:
    ref = reference.strip()
    with get_conn() as conn:
        row = conn.execute(
            'SELECT pl.*, p.name AS pet_name, p.species AS pet_species, p.thumb_path AS pet_thumb, '
            'p.state_name AS pet_state, p.risk_pct AS pet_risk_pct, p.band AS pet_band, p.availability AS pet_availability, '
            'r.display_name AS rescuer_name, r.org_type AS rescuer_org, r.id AS rescuer_id '
            'FROM pledges pl JOIN pets p ON p.id = pl.pet_id JOIN rescuers r ON r.id = p.rescuer_id '
            'WHERE pl.reference = ?', (ref,)).fetchone()
        if not row:
            raise ApiError(404, 'receipt_not_found', 'We couldn’t find a receipt with that reference. '
                                                     'Check the link or return to the feed.')
        d = dict(row)
        updates = [dict(r) for r in conn.execute(
            'SELECT id, note, is_example, created_at FROM pet_updates WHERE pet_id = ? '
            'ORDER BY created_at DESC, id DESC LIMIT 3', (d['pet_id'],)).fetchall()]
    steps = [
        {'step': 'paid', 'label': 'Payment approved', 'detail': 'Simulated test card' +
         (f' ending {d["last4"]}' if d['last4'] else '') + ' — no real charge.', 'at': d['created_at'], 'done': True},
        {'step': 'allocated', 'label': 'Allocated to the rescuer',
         'detail': f'{d["rescuer_name"]} can see this pledge in their triage queue.', 'at': d['created_at'], 'done': True},
    ]
    if d['status'] in ('paid', 'allocated'):
        steps.append({'step': 'released', 'label': 'Released to the rescuer',
                      'detail': 'Waiting for the rescuer to post an update on this pet.', 'at': None, 'done': False})
    elif d['status'] == 'released':
        steps.append({'step': 'released', 'label': 'Released to the rescuer',
                      'detail': 'The rescuer posted an update, releasing allocated pledges (simulated payout).',
                      'at': d['released_at'], 'done': True})
    elif d['status'] == 'refunded':
        steps.append({'step': 'refunded', 'label': 'Refunded (simulated)',
                      'detail': 'Returned to the donor by the demo admin; no longer counts toward the pet’s cap.',
                      'at': d['closed_at'], 'done': True})
    brand = BRAND_BY_ID.get(d.get('brand_match') or '')
    return {
        'reference': d['reference'], 'status': d['status'], 'status_label': STATUS_LABELS.get(d['status'], d['status']),
        'amount_cents': d['amount_cents'], 'cadence': d['cadence'], 'donor_name': d['donor_name'],
        'donor_email_masked': mask_email(d['donor_email']), 'donor_message': d.get('donor_message'),
        'last4': d.get('last4'), 'brand_match': {'id': brand['id'], 'name': brand['name']} if brand else None,
        'is_example': bool(d.get('is_example')), 'created_at': d['created_at'], 'released_at': d.get('released_at'),
        'closed_at': d.get('closed_at'),
        'pet': {'id': d['pet_id'], 'name': d['pet_name'], 'display_name': display_name(d['pet_name'], d['pet_species']),
                'species': d['pet_species'], 'thumb': d['pet_thumb'], 'state_name': d['pet_state'],
                'risk_pct': d['pet_risk_pct'], 'band': d['pet_band'], 'availability': d['pet_availability']},
        'rescuer': {'id': d['rescuer_id'], 'display_name': d['rescuer_name'], 'org_type': d['rescuer_org']},
        'timeline': steps, 'updates': updates,
        'gateway': {'name': gateway.name, 'mode': 'simulated'},
    }


# --------------------------------------------------------------------------- auth
@app.post('/api/auth/login')
def login(payload: LoginIn, request: Request) -> JSONResponse:
    now = now_dt()
    bucket = ip_bucket(request)
    email = (payload.email or '').strip().lower()[:254]
    pw = payload.password or ''
    with get_conn() as conn:
        abuse.check_limit(conn, bucket, 'login_attempt', settings.login_limit, settings.login_window,
                          'Too many sign-in attempts from this network. Try again in {wait}.')
        abuse.record_event(conn, bucket, 'login_attempt', now)
        row = conn.execute("SELECT * FROM rescuers WHERE email = ? AND password_hash != '!'", (email,)).fetchone()
        ok = bool(row) and verify_password(pw, row['password_hash'])
        if not ok:
            raise ApiError(401, 'invalid_credentials',
                           'Email or password is incorrect. Demo accounts are listed on this page with one-click fill.')
        token = make_session(row['id'], row['role'])
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES (?, 'auth.login', 'rescuer', ?, '{}', ?)", (row['email'], row['id'], iso(now)))
    secure = request.url.scheme == 'https' or request.headers.get('x-forwarded-proto', '').split(',')[0].strip() == 'https'
    resp = JSONResponse({'user': public_user(row)})
    resp.set_cookie(settings.cookie_name, token, max_age=settings.session_hours * 3600, httponly=True,
                    samesite='lax', secure=secure, path='/')
    return resp


@app.post('/api/auth/logout')
def logout(request: Request) -> JSONResponse:
    resp = JSONResponse({'ok': True})
    resp.delete_cookie(settings.cookie_name, path='/')
    return resp


@app.get('/api/auth/me')
def auth_me(request: Request) -> dict:
    return {'user': current_user(request)}


# --------------------------------------------------------------------------- rescuer
def _pledges_for_pets(conn, pet_ids: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {pid: [] for pid in pet_ids}
    if not pet_ids:
        return out
    marks = ','.join('?' for _ in pet_ids)
    rows = conn.execute(
        f'SELECT reference, pet_id, donor_name, amount_cents, cadence, status, brand_match, donor_message, '
        f'last4, is_example, created_at, released_at, closed_at FROM pledges '
        f'WHERE pet_id IN ({marks}) ORDER BY created_at DESC, reference', pet_ids).fetchall()
    for r in rows:
        d = dict(r)
        brand = BRAND_BY_ID.get(d.get('brand_match') or '')
        out[d['pet_id']].append({
            'reference': d['reference'], 'amount_cents': d['amount_cents'], 'cadence': d['cadence'],
            'status': d['status'], 'status_label': STATUS_LABELS.get(d['status'], d['status']),
            'donor_name': d['donor_name'], 'donor_message': d.get('donor_message'), 'last4': d.get('last4'),
            'brand_match': brand['name'] if brand else None, 'is_example': bool(d['is_example']),
            'created_at': d['created_at'], 'released_at': d.get('released_at'), 'closed_at': d.get('closed_at'),
        })
    return out


@app.get('/api/rescuer/queue')
def rescuer_queue(request: Request, user: dict = Depends(require_rescuer)) -> dict:
    with get_conn() as conn:
        rows = conn.execute(
            'SELECT * FROM pets WHERE rescuer_id = ? ORDER BY risk DESC, id ASC', (user['id'],)).fetchall()
        pet_ids = [r['id'] for r in rows]
        pledges = _pledges_for_pets(conn, pet_ids)
        updates: dict[str, list[dict]] = {pid: [] for pid in pet_ids}
        if pet_ids:
            marks = ','.join('?' for _ in pet_ids)
            for r in conn.execute(
                    f'SELECT id, pet_id, note, is_example, created_at FROM pet_updates WHERE pet_id IN ({marks}) '
                    f'ORDER BY created_at DESC, id DESC', pet_ids).fetchall():
                updates[r['pet_id']].append(dict(r))
    pets = []
    summary = {'pets': len(rows), 'critical': 0, 'high': 0, 'watch': 0, 'lower': 0, 'reserved': 0,
               'medical_hold': 0, 'allocated_cents': 0, 'allocated_count': 0, 'released_cents': 0,
               'released_count': 0, 'updates': 0, 'pledges_total': 0}
    for r in rows:
        d = dict(r)
        reasons = json.loads(d['reasons_json'] or '[]')
        grouped = json.loads(d['grouped_json'] or '{}')
        mine = pledges.get(d['id'], [])
        alloc = [p for p in mine if p['status'] == 'allocated']
        rel = [p for p in mine if p['status'] == 'released']
        alloc_cents, rel_cents = sum(p['amount_cents'] for p in alloc), sum(p['amount_cents'] for p in rel)
        summary[d['band']] = summary.get(d['band'], 0) + 1
        if d['availability'] in ('reserved', 'medical_hold'):
            summary[d['availability']] += 1
        summary['allocated_cents'] += alloc_cents
        summary['allocated_count'] += len(alloc)
        summary['released_cents'] += rel_cents
        summary['released_count'] += len(rel)
        summary['updates'] += len(updates.get(d['id'], []))
        summary['pledges_total'] += len([p for p in mine if p['status'] in ('paid', 'allocated', 'released', 'refunded')])
        pets.append({
            'id': d['id'], 'name': d['name'], 'display_name': display_name(d['name'], d['species']),
            'species': d['species'], 'age_months': d['age_months'], 'state_name': d['state_name'],
            'breed': d['breed_label'], 'fee': d['fee'], 'photo_amt': d['photo_amt'], 'has_photo': bool(d['has_photo']),
            'thumb': d['thumb_path'], 'hero': d['hero_path'], 'risk': d['risk'], 'risk_pct': d['risk_pct'],
            'band': d['band'], 'band_info': {'label': BAND_NAMES[d['band']], 'range': BAND_RANGES[d['band']],
                                             'oof_rate_pct': request.app.state.bands['bands'][d['band']]['oof_rate_pct']},
            'reasons': reasons, 'top_reasons': _top_reasons(reasons, 2), 'grouped': grouped,
            'availability': d['availability'], 'description': d['description'], 'rescuer_listings': d['rescuer_listings'],
            'rank_test': d['rank_test'], 'rank_total': request.app.state.metrics.get('data', {}).get('test_listings'),
            'pledges': mine, 'allocated_cents': alloc_cents, 'released_cents': rel_cents,
            'has_pending_pledges': bool(alloc), 'updates': updates.get(d['id'], []),
            'rescored_at': d['rescored_at'],
        })
    return {'rescuer': user, 'pets': pets, 'summary': summary, 'month_label': month_label()}


def _owned_pet(conn, pet_id: str, user: dict):
    row = conn.execute('SELECT id, rescuer_id, availability, name, species, band, risk_pct FROM pets WHERE id = ?',
                       (pet_id,)).fetchone()
    if not row:
        raise ApiError(404, 'pet_not_found', 'We couldn’t find that pet.')
    if row['rescuer_id'] != user['id']:
        raise ApiError(403, 'forbidden', 'You can only change listings that belong to your account.')
    return row


@app.post('/api/rescuer/pets/{pet_id}/status')
def rescuer_set_status(pet_id: str, payload: StatusIn, user: dict = Depends(require_rescuer)) -> dict:
    new_status = (payload.status or '').strip()
    if new_status not in ('available', 'reserved', 'medical_hold'):
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'status': 'Choose available, reserved or medical_hold.'})
    now_s = iso()
    with write_tx() as conn:
        row = _owned_pet(conn, pet_id, user)
        if row['availability'] != new_status:
            conn.execute('UPDATE pets SET availability = ? WHERE id = ?', (new_status, pet_id))
            conn.execute(
                "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
                "VALUES (?, 'pet.status_changed', 'pet', ?, ?, ?)",
                (user['email'], pet_id, json.dumps({'from': row['availability'], 'to': new_status}), now_s))
    return {'pet_id': pet_id, 'availability': new_status, 'message':
            'Saved. Reserved and medical-hold pets are paused and hidden from the donor feed.'}


@app.post('/api/rescuer/pets/{pet_id}/updates', status_code=201)
def rescuer_post_update(pet_id: str, payload: UpdateIn, user: dict = Depends(require_rescuer)) -> dict:
    note = (payload.note or '').strip()
    if len(note) < 5:
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'note': 'Write an update of at least 5 characters.'})
    if len(note) > 500:
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'note': 'Keep the update under 500 characters.'})
    now = now_dt()
    now_s = iso(now)
    with write_tx() as conn:
        _owned_pet(conn, pet_id, user)
        cur = conn.execute(
            'INSERT INTO pet_updates (pet_id, rescuer_id, note, is_example, created_at) VALUES (?, ?, ?, 0, ?)',
            (pet_id, user['id'], note, now_s))
        update_id = int(cur.lastrowid)
        allocated = conn.execute(
            "SELECT reference, amount_cents FROM pledges WHERE pet_id = ? AND status = 'allocated' "
            "ORDER BY created_at", (pet_id,)).fetchall()
        released_cents = sum(int(r['amount_cents']) for r in allocated)
        conn.execute("UPDATE pledges SET status = 'released', released_at = ? WHERE pet_id = ? AND status = 'allocated'",
                     (now_s, pet_id))
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES (?, 'update.created', 'pet', ?, ?, ?)",
            (user['email'], pet_id, json.dumps({'update_id': update_id, 'released_cents': released_cents}),
             now_s))
        for r in allocated:
            conn.execute(
                "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
                "VALUES (?, 'pledge.released', 'pledge', ?, ?, ?)",
                (user['email'], r['reference'], json.dumps({'pet_id': pet_id, 'amount_cents': int(r['amount_cents']),
                                                            'update_id': update_id, 'simulated_payout': True}), now_s))
    msg = (f'Update posted. RM {released_cents / 100:.2f} in allocated pledges marked released (simulated payout).'
           if released_cents else 'Update posted. No allocated pledges were waiting on this pet.')
    return {'update': {'id': update_id, 'pet_id': pet_id, 'note': note, 'created_at': now_s, 'is_example': False},
            'released_count': len(allocated), 'released_cents': released_cents,
            'released_references': [r['reference'] for r in allocated], 'message': msg}


# --------------------------------------------------------------------------- admin
def _flag_public(row, pledge_status: dict[str, str]) -> dict:
    d = dict(row)
    ref = d['entity_ref']
    refundable = bool(d['status'] == 'open' and d['kind'] == 'large_pledge' and pledge_status.get(ref) == 'allocated')
    return {
        'id': d['id'], 'kind': d['kind'], 'kind_label': FLAG_KIND_LABELS.get(d['kind'], d['kind'].replace('_', ' ').title()),
        'entity_ref': ref, 'entity_display': ref if d['kind'] == 'large_pledge' else mask_bucket(ref),
        'detail': d['detail'], 'status': d['status'], 'resolution': d.get('resolution'),
        'created_at': d['created_at'], 'resolved_at': d.get('resolved_at'), 'resolved_by': d.get('resolved_by'),
        'refundable': refundable, 'pledge_status': pledge_status.get(ref),
    }


@app.get('/api/admin/ledger')
def admin_ledger(request: Request, status: str | None = None, q: str | None = None,
                 user: dict = Depends(require_admin)) -> dict:
    status_filter = (status or 'all').strip().lower()
    if status_filter not in ('all', 'paid', 'allocated', 'released', 'refunded', 'failed'):
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'status': 'Choose all, paid, allocated, released, refunded or failed.'})
    now = now_dt()
    month_start = month_start_iso(now)
    with get_conn() as conn:
        clauses, params = [], []
        if status_filter != 'all':
            clauses.append('pl.status = ?')
            params.append(status_filter)
        if q and q.strip():
            needle = '%' + q.strip().lower()[:80] + '%'
            clauses.append("(LOWER(pl.reference) LIKE ? OR LOWER(pl.pet_id) LIKE ? OR LOWER(pl.donor_email) LIKE ? "
                           "OR LOWER(pl.donor_name) LIKE ? OR LOWER(COALESCE(pl.brand_match, '')) LIKE ? "
                           "OR LOWER(COALESCE(p.name, '')) LIKE ? OR LOWER(r.display_name) LIKE ?)")
            params.extend([needle] * 7)
        where_sql = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
        rows = conn.execute(
            'SELECT pl.*, p.name AS pet_name, p.species AS pet_species, p.thumb_path AS pet_thumb, '
            'p.state_name AS pet_state, p.risk_pct AS pet_risk_pct, p.band AS pet_band, p.availability AS pet_availability, '
            'r.display_name AS rescuer_name FROM pledges pl JOIN pets p ON p.id = pl.pet_id '
            f'JOIN rescuers r ON r.id = p.rescuer_id {where_sql} ORDER BY pl.created_at DESC, pl.reference LIMIT 500',
            params).fetchall()
        pledge_status = {r['reference']: r['status'] for r in conn.execute('SELECT reference, status FROM pledges')}
        flag_rows = conn.execute(
            "SELECT * FROM flags ORDER BY CASE WHEN status = 'open' THEN 0 ELSE 1 END, created_at DESC, id DESC LIMIT 40"
        ).fetchall()
        audit_rows = conn.execute(
            'SELECT id, actor, action, entity, entity_id, detail_json, created_at FROM audit_log '
            'ORDER BY id DESC LIMIT 40').fetchall()
        rate_summary = [{'action': r['action'], 'count': int(r['c'])} for r in conn.execute(
            'SELECT action, COUNT(*) AS c FROM rate_events WHERE created_at >= ? GROUP BY action ORDER BY c DESC',
            (iso(now - timedelta(hours=24)),)).fetchall()]
        rate_recent = [{'bucket': mask_bucket(r['bucket_key']), 'action': r['action'], 'created_at': r['created_at']}
                       for r in conn.execute('SELECT bucket_key, action, created_at FROM rate_events '
                                             'ORDER BY id DESC LIMIT 25').fetchall()]
        match_rows = conn.execute(
            'SELECT sm.*, p.name AS pet_name, p.species AS pet_species FROM sponsor_matches sm '
            'LEFT JOIN pets p ON p.id = sm.pet_id ORDER BY sm.id DESC LIMIT 20').fetchall()
        totals = {r['status']: {'count': int(r['c']), 'cents': int(r['s'] or 0)} for r in conn.execute(
            'SELECT status, COUNT(*) AS c, SUM(amount_cents) AS s FROM pledges GROUP BY status').fetchall()}
        open_flags = int(conn.execute("SELECT COUNT(*) AS c FROM flags WHERE status = 'open'").fetchone()['c'])
        month_total = int(conn.execute(
            "SELECT COALESCE(SUM(amount_cents), 0) AS s FROM pledges WHERE status IN ('paid','allocated','released') "
            'AND created_at >= ?', (month_start,)).fetchone()['s'])

    pledges = []
    for r in rows:
        d = dict(r)
        brand = BRAND_BY_ID.get(d.get('brand_match') or '')
        pledges.append({
            'reference': d['reference'], 'pet_id': d['pet_id'], 'pet_name': d['pet_name'],
            'pet_display_name': display_name(d['pet_name'], d['pet_species']), 'pet_species': d['pet_species'],
            'pet_thumb': d['pet_thumb'], 'pet_state': d['pet_state'], 'pet_risk_pct': d['pet_risk_pct'],
            'pet_band': d['pet_band'], 'pet_availability': d['pet_availability'], 'rescuer_name': d['rescuer_name'],
            'donor_name': d['donor_name'], 'donor_email_masked': mask_email(d['donor_email']),
            'amount_cents': d['amount_cents'], 'cadence': d['cadence'], 'status': d['status'],
            'status_label': STATUS_LABELS.get(d['status'], d['status']),
            'brand_match': {'id': brand['id'], 'name': brand['name']} if brand else None,
            'donor_message': d.get('donor_message'), 'last4': d.get('last4'), 'is_example': bool(d['is_example']),
            'created_at': d['created_at'], 'released_at': d.get('released_at'), 'closed_at': d.get('closed_at'),
            'refundable': d['status'] == 'allocated',
        })
    flags = [_flag_public(r, pledge_status) for r in flag_rows]
    return {
        'pledges': pledges, 'flags': flags,
        'summary': {
            'totals_by_status': {k: totals.get(k, {'count': 0, 'cents': 0})
                                 for k in ('paid', 'allocated', 'released', 'refunded', 'failed')},
            'total_pledged_cents': sum(v['cents'] for k, v in totals.items() if k != 'refunded'),
            'allocated_cents': totals.get('allocated', {}).get('cents', 0),
            'released_cents': totals.get('released', {}).get('cents', 0),
            'refunded_cents': totals.get('refunded', {}).get('cents', 0),
            'month_pledged_cents': month_total, 'month_label': month_label(now),
            'open_flags': open_flags, 'pledges_count': sum(v['count'] for v in totals.values()),
            'examples_count': sum(1 for p in pledges if p['is_example']),
        },
        'audit': [{'id': r['id'], 'actor': r['actor'], 'action': r['action'], 'entity': r['entity'],
                   'entity_id': r['entity_id'], 'detail': json.loads(r['detail_json'] or '{}'),
                   'created_at': r['created_at']} for r in audit_rows],
        'rate_limits': {'summary_24h': rate_summary, 'recent': rate_recent},
        'sponsor_matches': [{'id': r['id'], 'brand_id': r['brand_id'],
                             'brand_name': BRAND_BY_ID.get(r['brand_id'], {}).get('name', r['brand_id']),
                             'amount_cents': r['amount_cents'], 'pet_id': r['pet_id'],
                             'pet_display_name': display_name(r['pet_name'], r['pet_species']) if r['pet_id'] else None,
                             'pledge_ref': r['pledge_ref'], 'is_example': bool(r['is_example']),
                             'created_at': r['created_at']} for r in match_rows],
        'user': user, 'generated_at': iso(now),
    }


@app.post('/api/admin/pledges/{reference}/refund')
def admin_refund_pledge(reference: str, user: dict = Depends(require_admin)) -> dict:
    now_s = iso()
    with write_tx() as conn:
        pledge = conn.execute('SELECT reference, pet_id, status, amount_cents FROM pledges WHERE reference = ?',
                              (reference,)).fetchone()
        if not pledge:
            raise ApiError(404, 'pledge_not_found', 'We couldn’t find that pledge.')
        if pledge['status'] == 'released':
            raise ApiError(409, 'already_released',
                           'This pledge was already released to the rescuer, so it cannot be refunded in the demo.')
        if pledge['status'] != 'allocated':
            raise ApiError(409, 'not_refundable', f'Only allocated pledges can be refunded (this one is {pledge["status"]}).')
        conn.execute("UPDATE pledges SET status = 'refunded', closed_at = ? WHERE reference = ? AND status = 'allocated'",
                     (now_s, reference))
        conn.execute(
            "UPDATE flags SET status = 'resolved', resolution = 'refunded', resolved_at = ?, resolved_by = ? "
            "WHERE entity_ref = ? AND status = 'open'", (now_s, user['email'], reference))
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES (?, 'pledge.refunded', 'pledge', ?, ?, ?)",
            (user['email'], reference, json.dumps({'pet_id': pledge['pet_id'], 'amount_cents': pledge['amount_cents'],
                                                   'simulated': True}), now_s))
    return {'reference': reference, 'status': 'refunded', 'closed_at': now_s,
            'message': 'Simulated refund recorded. The amount no longer counts toward the pet’s monthly cap.'}


@app.post('/api/admin/flags/{flag_id}')
def admin_flag_action(flag_id: int, payload: FlagActionIn, user: dict = Depends(require_admin)) -> dict:
    action = (payload.action or '').strip().lower()
    if action not in ('approve', 'resolve', 'dismiss', 'refund'):
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'action': 'Choose approve, resolve, dismiss or refund.'})
    now_s = iso()
    with write_tx() as conn:
        flag = conn.execute('SELECT * FROM flags WHERE id = ?', (flag_id,)).fetchone()
        if not flag:
            raise ApiError(404, 'flag_not_found', 'We couldn’t find that review item.')
        if flag['status'] != 'open':
            raise ApiError(409, 'flag_closed', f'This review item is already {flag["status"]}.')
        resolution = {'approve': 'approved', 'resolve': 'resolved', 'dismiss': 'dismissed', 'refund': 'refunded'}[action]
        message = ''
        if action == 'refund':
            pledge = conn.execute('SELECT reference, pet_id, status, amount_cents FROM pledges WHERE reference = ?',
                                  (flag['entity_ref'],)).fetchone()
            if not pledge:
                raise ApiError(409, 'not_refundable',
                               'This review item is not linked to a pledge, so there is nothing to refund. Dismiss or resolve it instead.')
            if pledge['status'] != 'allocated':
                raise ApiError(409, 'not_refundable',
                               f'Only allocated pledges can be refunded (this one is {pledge["status"]}).')
            conn.execute("UPDATE pledges SET status = 'refunded', closed_at = ? WHERE reference = ? AND status = 'allocated'",
                         (now_s, pledge['reference']))
            conn.execute(
                "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
                "VALUES (?, 'pledge.refunded', 'pledge', ?, ?, ?)",
                (user['email'], pledge['reference'],
                 json.dumps({'pet_id': pledge['pet_id'], 'amount_cents': pledge['amount_cents'], 'flag_id': flag_id,
                             'simulated': True}), now_s))
            message = 'Pledge refunded (simulated) and review item resolved.'
        elif action == 'dismiss':
            message = 'Review item dismissed. The pledge, if any, is unchanged.'
        else:
            message = 'Reviewed and approved. The pledge, if any, stays in place.'
        new_status = 'dismissed' if action == 'dismiss' else 'resolved'
        conn.execute(
            'UPDATE flags SET status = ?, resolution = ?, resolved_at = ?, resolved_by = ? WHERE id = ?',
            (new_status, resolution, now_s, user['email'], flag_id))
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES (?, ?, 'flag', ?, ?, ?)",
            (user['email'], f'flag.{action}', str(flag_id), json.dumps({'kind': flag['kind'], 'entity_ref': flag['entity_ref'],
                                                                       'resolution': resolution}), now_s))
        pledge_map = {r['reference']: r['status'] for r in conn.execute('SELECT reference, status FROM pledges')}
        updated = conn.execute('SELECT * FROM flags WHERE id = ?', (flag_id,)).fetchone()
        out = _flag_public(updated, pledge_map)
    return {'flag': out, 'message': message}


# --------------------------------------------------------------------------- sponsors (mock)
@app.get('/api/sponsors')
def sponsors() -> dict:
    with get_conn() as conn:
        used = {r['brand_id']: {'cents': int(r['s']), 'count': int(r['c'])} for r in conn.execute(
            'SELECT brand_id, COALESCE(SUM(amount_cents), 0) AS s, COUNT(*) AS c FROM sponsor_matches GROUP BY brand_id')}
        recent = conn.execute(
            'SELECT sm.*, p.name AS pet_name, p.species AS pet_species FROM sponsor_matches sm '
            'LEFT JOIN pets p ON p.id = sm.pet_id ORDER BY sm.id DESC LIMIT 8').fetchall()
    brands = []
    for b in settings.brands:
        u = used.get(b['id'], {'cents': 0, 'count': 0})
        brands.append({**b, 'used_cents': u['cents'], 'remaining_cents': max(0, b['pool_cap_cents'] - u['cents']),
                       'match_count': u['count']})
    return {'brands': brands, 'month_label': month_label(),
            'matches': [{'id': r['id'], 'brand_id': r['brand_id'], 'amount_cents': r['amount_cents'],
                         'pet_id': r['pet_id'],
                         'pet_display_name': display_name(r['pet_name'], r['pet_species']) if r['pet_id'] else None,
                         'pledge_ref': r['pledge_ref'], 'is_example': bool(r['is_example']),
                         'created_at': r['created_at']} for r in recent]}


@app.post('/api/sponsors/{brand_id}/match', status_code=201)
def sponsor_match(brand_id: str, payload: MatchIn, request: Request) -> dict:
    brand = BRAND_BY_ID.get(brand_id)
    if not brand:
        raise ApiError(404, 'brand_not_found', 'We couldn’t find that mock sponsor.')
    now = now_dt()
    bucket = ip_bucket(request)
    amount = payload.amount_cents if payload.amount_cents is not None else 5_000
    with get_conn() as conn:
        abuse.check_limit(conn, bucket, 'sponsor_match', settings.sponsor_limit, settings.sponsor_window,
                          'Too many simulated matches from this network. Try again in {wait}.')
        abuse.record_event(conn, bucket, 'sponsor_match', now)
    if not isinstance(amount, int) or amount < settings.min_amount_cents or amount > settings.max_amount_cents:
        raise ApiError(422, 'validation_error', 'Please check the highlighted fields.',
                       fields={'amount_cents': f'Choose a match between RM {settings.min_amount_cents // 100} '
                                               f'and RM {settings.max_amount_cents // 100}.'})
    month_start = month_start_iso(now)
    now_s = iso(now)
    with write_tx() as conn:
        used = int(conn.execute('SELECT COALESCE(SUM(amount_cents), 0) AS s FROM sponsor_matches WHERE brand_id = ?',
                                (brand_id,)).fetchone()['s'])
        remaining_pool = brand['pool_cap_cents'] - used
        if remaining_pool <= 0:
            raise ApiError(409, 'brand_pool_exhausted',
                           f'{brand["name"]} has fully matched its RM {brand["pool_cap_cents"] // 100} pool this month. '
                           'Try another mock sponsor.', extra={'remaining_cents': 0, 'cap_cents': brand['pool_cap_cents']})
        if amount > remaining_pool:
            raise ApiError(409, 'brand_pool_exceeded',
                           f'Only RM {remaining_pool / 100:.2f} is left in {brand["name"]}’s pool. Lower the match amount.',
                           extra={'remaining_cents': remaining_pool, 'cap_cents': brand['pool_cap_cents']})
        candidates = conn.execute(
            'WITH month AS (SELECT pet_id, COALESCE(SUM(amount_cents), 0) AS pledged FROM pledges '
            "WHERE status IN ('paid','allocated','released') AND created_at >= ? GROUP BY pet_id) "
            "SELECT p.id, p.name, p.species, COALESCE(m.pledged, 0) AS pledged FROM pets p "
            "LEFT JOIN month m ON m.pet_id = p.id WHERE p.availability = 'available' "
            'ORDER BY p.risk DESC, p.id ASC', (month_start,)).fetchall()
        target = next((r for r in candidates if settings.cap_cents - int(r['pledged']) >= amount), None)
        if target is None:
            raise ApiError(409, 'no_eligible_pet',
                           'No available pet has enough room under the RM 500 monthly cap for that match amount. '
                           'Try a smaller match.')
        ref = new_reference('SM', 10)
        while conn.execute('SELECT 1 FROM pledges WHERE reference = ?', (ref,)).fetchone():
            ref = new_reference('SM', 10)
        conn.execute(
            "INSERT INTO pledges (reference, pet_id, donor_name, donor_email, amount_cents, cadence, status, "
            "brand_match, donor_message, last4, ip_hash, idempotency_key, is_example, created_at, released_at, "
            "closed_at) VALUES (?, ?, ?, ?, ?, 'one_time', 'allocated', ?, ?, NULL, ?, ?, 0, ?, NULL, NULL)",
            (ref, target['id'], f'{brand["name"]} (mock match)', f'sponsor+{brand_id}@demo.local', amount, brand_id,
             f'Simulated brand match from {brand["name"]}.', ip_hash(client_ip(request)),
             f'sponsor-{uuid.uuid4().hex}', now_s))
        conn.execute(
            'INSERT INTO sponsor_matches (brand_id, amount_cents, pet_id, pledge_ref, is_example, created_at) '
            'VALUES (?, ?, ?, ?, 0, ?)', (brand_id, amount, target['id'], ref, now_s))
        conn.execute(
            "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) "
            "VALUES ('public', 'sponsor.match.created', 'pledge', ?, ?, ?)",
            (ref, json.dumps({'brand_id': brand_id, 'amount_cents': amount, 'pet_id': target['id'],
                              'simulated': True}), now_s))
        if amount > settings.large_pledge_cents:
            abuse.open_flag(
                conn, 'large_pledge', ref,
                f'Simulated brand match of RM {amount / 100:,.2f} is above the RM '
                f'{settings.large_pledge_cents // 100} review threshold. Approve, dismiss, or refund it (simulated).', now)
        new_used = used + amount
    return {
        'match': {'brand_id': brand_id, 'brand_name': brand['name'], 'amount_cents': amount,
                  'pet_id': target['id'], 'pet_display_name': display_name(target['name'], target['species']),
                  'reference': ref, 'receipt_url': f'/receipt/{ref}'},
        'pool': {'cap_cents': brand['pool_cap_cents'], 'used_cents': new_used,
                 'remaining_cents': brand['pool_cap_cents'] - new_used},
        'message': f'Simulated {brand["name"]} match of RM {amount // 100} added to the ledger for '
                   f'{display_name(target["name"], target["species"])}.',
    }


# --------------------------------------------------------------------------- /api/score fresh inputs
@app.get('/api/score/example')
def score_example() -> dict:
    with get_conn() as conn:
        picks: list[dict] = []
        pick_queries = [
            ("SELECT id FROM pets WHERE availability = 'available' AND has_photo = 1 AND species = 'dog' "
             "ORDER BY CASE WHEN band = 'critical' THEN 0 ELSE 1 END, risk DESC, id ASC LIMIT 1", ()),
            ("SELECT id FROM pets WHERE availability = 'available' AND has_photo = 1 AND species = 'cat' "
             "ORDER BY CASE WHEN band = 'critical' THEN 0 ELSE 1 END, risk DESC, id ASC LIMIT 1", ()),
            ("SELECT id FROM pets WHERE availability = 'available' AND has_photo = 0 "
             'ORDER BY risk DESC, id ASC LIMIT 1', ()),
            ("SELECT id FROM pets WHERE availability = 'available' ORDER BY risk DESC, id ASC LIMIT 6", ()),
            ('SELECT id FROM pets ORDER BY risk DESC, id ASC LIMIT 6', ()),
        ]
        for sql, params in pick_queries:
            for r in conn.execute(sql, params).fetchall():
                if len(picks) >= 3:
                    break
                if all(p['id'] != r['id'] for p in picks):
                    picks.append(dict(r))
            if len(picks) >= 3:
                break
        if not picks:
            return {'examples': []}
        examples = []
        labels = ['High-risk dog with a photo', 'Cat with a photo', 'Listing without a photo']
        for k, pick in enumerate(picks):
            row = conn.execute(
                'SELECT id, name, species, listing_json, rescuer_listings, thumb_path, hero_path, has_photo, '
                'band, risk_pct FROM pets WHERE id = ?', (pick['id'],)).fetchone()
            listing = json.loads(row['listing_json'] or '{}')
            example_pet = {
                'Type': listing.get('Type', 1), 'Age': listing.get('Age', 12), 'Breed1': listing.get('Breed1', 0),
                'Breed2': listing.get('Breed2', 0), 'Gender': listing.get('Gender', 3),
                'n_colors': sum(1 for c in ('Color1', 'Color2', 'Color3') if int(listing.get(c) or 0) > 0),
                'MaturitySize': listing.get('MaturitySize', 2), 'FurLength': listing.get('FurLength', 2),
                'Vaccinated': listing.get('Vaccinated', 3), 'Dewormed': listing.get('Dewormed', 3),
                'Sterilized': listing.get('Sterilized', 3), 'Health': listing.get('Health', 1),
                'Quantity': listing.get('Quantity', 1), 'Fee': listing.get('Fee', 0), 'State': listing.get('State'),
                'VideoAmt': listing.get('VideoAmt', 0), 'PhotoAmt': listing.get('PhotoAmt', 0),
                'Name': listing.get('Name') if isinstance(listing.get('Name'), str) else '',
                'Description': listing.get('Description') if isinstance(listing.get('Description'), str) else '',
            }
            photo = None
            if row['has_photo'] and row['thumb_path']:
                photo = {'url': row['thumb_path'], 'pet_id': row['id'],
                         'alt': f'Photo of {display_name(row["name"], row["species"])}'}
            examples.append({'label': labels[k], 'pet_id': row['id'], 'band': row['band'],
                             'risk_pct': row['risk_pct'], 'listing': example_pet,
                             'rescuer_listings': row['rescuer_listings'], 'photo': photo})
    return {'examples': examples}


@app.post('/api/score')
async def score_listing(request: Request) -> dict:
    svc = get_svc(request)
    now = now_dt()
    bucket = ip_bucket(request)
    with get_conn() as conn:
        abuse.check_limit(conn, bucket, 'score', settings.score_limit, settings.score_window,
                          f"You’ve reached the demo limit of {settings.score_limit} scores per "
                          f"{max(1, settings.score_window // 60)} minutes. Try again in {{wait}}.")
        abuse.record_event(conn, bucket, 'score', now)

    content_type = (request.headers.get('content-type') or '').lower()
    raw_photo: bytes | None = None
    if content_type.startswith('multipart/form-data'):
        try:
            form = await request.form()
        except Exception:
            raise ApiError(400, 'invalid_form', 'The form data could not be read. Try submitting again.')
        data: dict[str, Any] = {k: v for k, v in form.multi_items() if not isinstance(v, StarletteUploadFile)}
        upload = form.get('photo')
        if isinstance(upload, StarletteUploadFile):
            raw_photo = await upload.read(settings.max_photo_bytes + 1)
            if len(raw_photo) > settings.max_photo_bytes:
                mb = settings.max_photo_bytes // (1024 * 1024)
                raise ApiError(413, 'photo_too_large', f'That photo is larger than {mb} MB. Choose a smaller image.',
                               fields={'photo': f'Photo is larger than {mb} MB.'})
    else:
        try:
            body = await request.json()
        except Exception:
            raise ApiError(400, 'invalid_json', 'Send a valid JSON body.')
        if not isinstance(body, dict):
            raise ApiError(422, 'validation_error', 'Send the listing as a JSON object.')
        data = dict(body)
        photo_b64 = data.pop('photo_base64', None)
        if photo_b64:
            raw_photo = decode_photo_base64(photo_b64, settings.max_photo_bytes)

    listing, rescuer_listings = parse_listing_fields(data, settings.max_description_len)
    photo_img = open_upload_image(raw_photo, settings.max_photo_bytes) if raw_photo is not None else None
    try:
        rc = pd.Series({'__new__': float(rescuer_listings)})
        out = await asyncio.to_thread(svc.score_single, listing, photo_img, rc)
    except ApiError:
        raise
    except Exception:
        log.exception('scoring failed')
        raise ApiError(500, 'scoring_failed', 'The listing could not be scored. Check the inputs and try again.')
    out['bundle_version'] = request.app.state.metrics.get('bundle_version')
    out['feature_count'] = len(FEATURE_COLUMNS)
    out['echo'] = public_listing_from_score(data, listing, rescuer_listings)['listing']
    out['rescuer_listings'] = rescuer_listings
    out['photo_used'] = photo_img is not None
    return out


# --------------------------------------------------------------------------- API 404 + static SPA
@app.api_route('/api/{rest:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE'])
def api_not_found(rest: str) -> JSONResponse:
    return JSONResponse(status_code=404, content=error_payload('not_found', 'That API endpoint does not exist.'))


if (STATIC_DIR / 'assets').exists():
    app.mount('/assets', StaticFiles(directory=STATIC_DIR / 'assets'), name='assets')
if STATIC_DIR.exists():
    app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


@app.get('/favicon.ico', include_in_schema=False)
def favicon() -> RedirectResponse:
    return RedirectResponse('/static/favicon.svg', status_code=307)


@app.api_route('/{full_path:path}', methods=['GET', 'HEAD'], include_in_schema=False)
def spa_index(full_path: str) -> Response:
    if full_path.startswith('api/'):
        return JSONResponse(status_code=404, content=error_payload('not_found', 'That API endpoint does not exist.'))
    index = STATIC_DIR / 'index.html'
    if not index.exists():
        return JSONResponse(status_code=503, content=error_payload(
            'frontend_missing', 'The frontend has not been built yet.'))
    return FileResponse(index, media_type='text/html', headers={'Cache-Control': 'no-cache'})
