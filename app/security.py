"""Password hashing, signed session cookies, math challenges and references."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from app.config import settings

PBKDF2_ITERATIONS = 120_000
_REF_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'


# --------------------------------------------------------------------------- passwords
def hash_password(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, iterations)
    return f'pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(dk)}'


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iters, salt_b64, hash_b64 = stored.split('$')
        if scheme != 'pbkdf2_sha256':
            return False
        salt, expected = _b64d(salt_b64), _b64d(hash_b64)
        dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, int(iters))
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def _sign(purpose: str, payload: str) -> str:
    key = settings.secret_key.encode('utf-8')
    return hmac.new(key, f'{purpose}|{payload}'.encode('utf-8'), hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------- sessions
def make_session(user_id: str, role: str, hours: int | None = None) -> str:
    exp = int(time.time()) + int((hours or settings.session_hours) * 3600)
    payload = _b64e(json.dumps({'sub': user_id, 'role': role, 'exp': exp}, separators=(',', ':')).encode('utf-8'))
    return f'{payload}.{_sign("session", payload)}'


def read_session(token: str | None) -> dict | None:
    if not token or '.' not in token:
        return None
    payload, sig = token.rsplit('.', 1)
    if not hmac.compare_digest(sig, _sign('session', payload)):
        return None
    try:
        data = json.loads(_b64d(payload))
    except Exception:
        return None
    if not isinstance(data, dict) or int(data.get('exp', 0)) < int(time.time()):
        return None
    if not data.get('sub') or data.get('role') not in ('rescuer', 'admin'):
        return None
    return data


# --------------------------------------------------------------------------- challenge
def make_challenge(ttl: int = 900) -> dict:
    a, b = secrets.randbelow(8) + 2, secrets.randbelow(8) + 2
    exp = int(time.time()) + ttl
    payload = _b64e(json.dumps({'a': a, 'b': b, 'exp': exp}, separators=(',', ':')).encode('utf-8'))
    token = f'{payload}.{_sign("challenge", payload)}'
    return {'token': token, 'prompt': f'What is {a} + {b}?', 'expires_in': ttl}


def verify_challenge(token: str, answer: str) -> bool:
    if not token or '.' not in token or answer is None:
        return False
    payload, sig = token.rsplit('.', 1)
    if not hmac.compare_digest(sig, _sign('challenge', payload)):
        return False
    try:
        data = json.loads(_b64d(payload))
    except Exception:
        return False
    if int(data.get('exp', 0)) < int(time.time()):
        return False
    try:
        given = int(str(answer).strip())
    except (TypeError, ValueError):
        return False
    return given == int(data.get('a', 0)) + int(data.get('b', 0))


# --------------------------------------------------------------------------- ids / hashes
def new_reference(prefix: str = 'PL', length: int = 10) -> str:
    body = ''.join(secrets.choice(_REF_ALPHABET) for _ in range(length))
    return f'{prefix}-{body}'


def auth_code() -> str:
    return ''.join(secrets.choice('0123456789') for _ in range(6))


def ip_hash(ip: str) -> str:
    return hashlib.sha256(f'{settings.rate_salt}|{ip}'.encode('utf-8')).hexdigest()[:24]
