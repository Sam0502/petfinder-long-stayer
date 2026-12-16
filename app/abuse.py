"""Anti-abuse primitives: rate events, cooldowns, decline pauses, flags and caps."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

from app.config import settings
from app.errors import ApiError, iso, now_dt, parse_iso, human_time_left


# --------------------------------------------------------------------------- rate events
def recent_events(conn, bucket: str, action: str, window: int, now: datetime | None = None) -> list[str]:
    now = now or now_dt()
    cutoff = iso(now - timedelta(seconds=window))
    rows = conn.execute(
        'SELECT created_at FROM rate_events WHERE bucket_key = ? AND action = ? AND created_at >= ? '
        'ORDER BY created_at ASC, id ASC', (bucket, action, cutoff)).fetchall()
    return [r['created_at'] for r in rows]


def record_event(conn, bucket: str, action: str, now: datetime | None = None) -> None:
    now = now or now_dt()
    conn.execute('INSERT INTO rate_events (bucket_key, action, created_at) VALUES (?, ?, ?)',
                 (bucket, action, iso(now)))
    # Keep the demo table small; windows are at most one day.
    conn.execute('DELETE FROM rate_events WHERE created_at < ?', (iso(now - timedelta(hours=48)),))


def retry_after(times: list[str], window: int, now: datetime) -> int:
    if not times:
        return max(1, window)
    oldest = parse_iso(times[0])
    return max(1, math.ceil((oldest + timedelta(seconds=window) - now).total_seconds()))


def check_limit(conn, bucket: str, action: str, limit: int, window: int, message: str,
                code: str = 'rate_limited', now: datetime | None = None) -> int:
    """Raise 429 when ``limit`` events already exist in the window. Returns current count."""
    now = now or now_dt()
    times = recent_events(conn, bucket, action, window, now)
    if len(times) >= limit:
        retry = retry_after(times, window, now)
        raise ApiError(429, code, message.format(wait=human_time_left(retry)),
                       headers={'Retry-After': str(retry)},
                       extra={'retry_after_seconds': retry})
    return len(times)


def open_flag(conn, kind: str, entity_ref: str, detail: str, now: datetime | None = None,
              actor: str = 'system') -> int | None:
    """Open a review flag unless an open one already exists for this kind + entity."""
    now = now or now_dt()
    existing = conn.execute("SELECT id FROM flags WHERE kind = ? AND entity_ref = ? AND status = 'open'",
                            (kind, entity_ref)).fetchone()
    if existing:
        return None
    cur = conn.execute(
        "INSERT INTO flags (kind, entity_ref, detail, status, created_at) VALUES (?, ?, ?, 'open', ?)",
        (kind, entity_ref, detail, iso(now)))
    flag_id = int(cur.lastrowid)
    conn.execute(
        "INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (actor, 'flag.opened', 'flag', str(flag_id), f'{{"kind": "{kind}"}}', iso(now)))
    return flag_id


# --------------------------------------------------------------------------- decline pause
def decline_state(conn, bucket: str, now: datetime | None = None) -> tuple[int, int | None]:
    """(declines in window, seconds until checkout un-pauses or None)."""
    now = now or now_dt()
    times = recent_events(conn, bucket, 'checkout_declined', settings.decline_window, now)
    if len(times) >= settings.decline_limit:
        return len(times), retry_after(times, settings.decline_window, now)
    return len(times), None


def check_decline_pause(conn, bucket: str, now: datetime | None = None) -> None:
    count, retry = decline_state(conn, bucket, now)
    if retry is not None:
        raise ApiError(
            429, 'declines_paused',
            f'Checkout is paused for this network after {count} declined cards. Try again in {human_time_left(retry)}.',
            headers={'Retry-After': str(retry)}, extra={'retry_after_seconds': retry})


# --------------------------------------------------------------------------- caps
def month_pledged(conn, pet_id: str, month_start: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(SUM(amount_cents), 0) AS total FROM pledges "
        "WHERE pet_id = ? AND status IN ('paid', 'allocated', 'released') AND created_at >= ?",
        (pet_id, month_start)).fetchone()
    return int(row['total'] or 0)


def month_pledged_by_pet(conn, month_start: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT pet_id, COALESCE(SUM(amount_cents), 0) AS total FROM pledges "
        "WHERE status IN ('paid', 'allocated', 'released') AND created_at >= ? GROUP BY pet_id",
        (month_start,)).fetchall()
    return {r['pet_id']: int(r['total']) for r in rows}
