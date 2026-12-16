"""API errors and time / formatting helpers."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Domain error rendered as ``{error: {code, message, fields?}}``."""

    def __init__(self, status: int, code: str, message: str, fields: dict | None = None,
                 headers: dict | None = None, extra: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.fields = fields
        self.headers = headers or {}
        self.extra = extra or {}


def error_payload(code: str, message: str, fields: dict | None = None, extra: dict | None = None) -> dict:
    body = {'code': code, 'message': message}
    if fields:
        body['fields'] = fields
    if extra:
        body.update(extra)
    return {'error': body}


async def api_error_handler(_, exc: ApiError) -> JSONResponse:
    headers = dict(exc.headers)
    if exc.status == 429 and 'Retry-After' not in headers:
        headers['Retry-After'] = '60'
    return JSONResponse(status_code=exc.status,
                        content=error_payload(exc.code, exc.message, exc.fields, exc.extra),
                        headers=headers)


# --------------------------------------------------------------------------- time
def now_dt() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    dt = dt or now_dt()
    return dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_iso(value: str) -> datetime:
    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def month_start_iso(now: datetime | None = None) -> str:
    now = now or now_dt()
    return now.strftime('%Y-%m-01T00:00:00Z')


def month_label(now: datetime | None = None) -> str:
    now = now or now_dt()
    return now.strftime('%B %Y')


def minutes_until(seconds: float) -> int:
    return max(1, int((seconds + 59) // 60))


def human_time_left(seconds: float) -> str:
    seconds = max(1, int(seconds))
    if seconds < 60:
        return f'{seconds} seconds'
    minutes = int((seconds + 59) // 60)
    if minutes < 60:
        return f'{minutes} minute' + ('' if minutes == 1 else 's')
    hours = int((minutes + 59) // 60)
    return f'{hours} hour' + ('' if hours == 1 else 's')


# --------------------------------------------------------------------------- formatting
def mask_email(email: str) -> str:
    try:
        local, domain = email.split('@', 1)
    except ValueError:
        return '***'
    shown = local[:2] if len(local) > 2 else local[:1]
    return f'{shown}***@{domain}'


def mask_bucket(bucket: str) -> str:
    if ':' in bucket:
        kind, value = bucket.split(':', 1)
        return f'{kind}:{value[:6]}…'
    return bucket[:8] + '…'


def display_name(name, species: str) -> str:
    if name and str(name).strip():
        return str(name).strip()
    return 'Unnamed dog' if species == 'dog' else 'Unnamed cat'
