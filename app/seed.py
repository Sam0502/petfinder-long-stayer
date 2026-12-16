"""Seed SQLite from model_bundle/catalog.json (idempotent; runs on boot if empty)."""
from __future__ import annotations

import json
import logging
from datetime import timedelta

from app import abuse
from app.config import settings
from app.db import init_db, write_tx
from app.errors import display_name, iso, now_dt
from app.security import hash_password, new_reference

log = logging.getLogger('app.seed')

SEED_ACTOR = 'seed (example)'


def _catalog() -> dict:
    return json.loads((settings.bundle_dir / 'catalog.json').read_text(encoding='utf-8'))


def is_seeded(conn) -> bool:
    row = conn.execute('SELECT COUNT(*) AS c FROM pets').fetchone()
    return int(row['c']) > 0


def _clear(conn) -> None:
    for table in ('rate_events', 'audit_log', 'flags', 'sponsor_matches', 'pet_updates',
                  'pledges', 'pets', 'rescuers'):
        conn.execute(f'DELETE FROM {table}')
    conn.execute("DELETE FROM sqlite_sequence")


def _audit(conn, actor, action, entity, entity_id, detail, at):
    conn.execute(
        'INSERT INTO audit_log (actor, action, entity, entity_id, detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?)',
        (actor, action, entity, str(entity_id), json.dumps(detail, separators=(',', ':')), at))


def seed_database(force: bool = False) -> dict:
    """Create schema and, if empty (or ``force``), insert demo rescuers, pets and example activity."""
    init_db()
    now = now_dt()
    catalog = _catalog()
    with write_tx() as conn:
        if is_seeded(conn) and not force:
            return {'seeded': False}
        if force:
            _clear(conn)

        # ------------------------------------------------------------------ rescuers
        created = iso(now)
        admin_hash = hash_password(settings.demo_admin_password)
        conn.execute(
            "INSERT INTO rescuers (id, display_name, email, password_hash, role, verified, org_type, blurb, "
            "avatar_seed, state_name, is_demo, created_at) VALUES (?, ?, ?, ?, 'admin', 1, ?, ?, ?, ?, 1, ?)",
            ('admin-ops', 'PetFinder.my Ops (demo admin)', settings.admin_email, admin_hash,
             'Platform team', 'Demo operations account for the pledge ledger and review queue.',
             'ops', 'Kuala Lumpur', created))

        demo_hash = hash_password(settings.demo_rescuer_password)
        profiles = catalog['demo_rescuers']
        demo_ids = set()
        for rec in profiles:
            demo_ids.add(rec['id'])
            conn.execute(
                "INSERT INTO rescuers (id, display_name, email, password_hash, role, verified, org_type, blurb, "
                "avatar_seed, state_name, is_demo, created_at) VALUES (?, ?, ?, ?, 'rescuer', 1, ?, ?, ?, ?, 1, ?)",
                (rec['id'], rec['display_name'], rec['email'], demo_hash, rec['org_type'], rec['blurb'],
                 rec['id'][:4], rec['state_name'], created))

        other_rescuers = {}
        for p in catalog['pets']:
            rid = p['rescuer_id']
            if rid in demo_ids or rid in other_rescuers:
                continue
            other_rescuers[rid] = p['state_name']
        for rid, state_name in other_rescuers.items():
            conn.execute(
                "INSERT INTO rescuers (id, display_name, email, password_hash, role, verified, org_type, blurb, "
                "avatar_seed, state_name, is_demo, created_at) VALUES (?, ?, ?, '!', 'rescuer', 1, ?, ?, ?, ?, 0, ?)",
                (rid, f'Verified rescuer {rid[:6].upper()}', f'rescuer+{rid}@demo.local',
                 'Independent rescuer or shelter', 'Verified rescuer in the test snapshot. Detailed demo '
                 'profiles are shown for the eight featured rescuer accounts.', rid[:4], state_name, created))

        # ------------------------------------------------------------------ pets
        for p in catalog['pets']:
            listing = dict(p.get('listing') or {})
            thumb = '/' + p['thumb'] if p.get('thumb') else None
            hero = '/' + p['hero'] if p.get('hero') else None
            conn.execute(
                "INSERT INTO pets (id, source, name, species, age_months, state_code, state_name, fee, quantity, "
                "photo_amt, video_amt, description, breed_label, rescuer_id, rescuer_listings, rank_test, thumb_path, "
                "hero_path, has_photo, risk, risk_pct, band, reasons_json, grouped_json, listing_json, availability, "
                "created_at, rescored_at) "
                "VALUES (?, 'test', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'available', ?, ?)",
                (p['id'], p.get('name'), p['species'], int(p['age_months']), p.get('state_code'),
                 p.get('state_name'), int(p.get('fee') or 0), int(p.get('quantity') or 1),
                 int(p.get('photo_amt') or 0), int(p.get('video_amt') or 0), p.get('description') or '',
                 p.get('breed') or '', p['rescuer_id'], int(p.get('rescuer_listings') or 1),
                 int(p['rank']) if p.get('rank') is not None else None, thumb, hero,
                 1 if p.get('has_photo') else 0,
                 float(p['risk']), float(p['risk_pct']), p['band'],
                 json.dumps(p.get('reasons') or [], ensure_ascii=False, separators=(',', ':')),
                 json.dumps(p.get('grouped') or {}, separators=(',', ':')),
                 json.dumps(listing, ensure_ascii=False, separators=(',', ':')),
                 created, iso(now)))

        # ------------------------------------------------------------------ example activity
        pet_ids_by_rescuer = {}
        pets_by_id = {p['id']: p for p in catalog['pets']}
        for p in catalog['pets']:
            pet_ids_by_rescuer.setdefault(p['rescuer_id'], []).append(p['id'])

        def by_risk(rid: str) -> list[str]:
            return sorted(pet_ids_by_rescuer.get(rid, []), key=lambda pid: -float(pets_by_id[pid]['risk']))

        def add_pledge(pet_id, donor_name, donor_email, amount, cadence, status, created_ago, *,
                       released_ago=None, brand=None, message=None, reference=None):
            ref = reference or new_reference('EX', 8)
            created_at = iso(now - created_ago)
            released_at = iso(now - released_ago) if (released_ago is not None and status == 'released') else None
            closed_at = iso(now - released_ago) if (released_ago is not None and status == 'refunded') else None
            conn.execute(
                "INSERT INTO pledges (reference, pet_id, donor_name, donor_email, amount_cents, cadence, status, "
                "brand_match, donor_message, last4, ip_hash, idempotency_key, is_example, created_at, released_at, "
                "closed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, 1, ?, ?, ?)",
                (ref, pet_id, donor_name, donor_email, amount, cadence, status, brand, message,
                 f'seed-{ref}', created_at, released_at, closed_at))
            _audit(conn, SEED_ACTOR, 'pledge.created', 'pledge', ref,
                   {'pet_id': pet_id, 'amount_cents': amount, 'status_at_creation': 'allocated', 'example': True},
                   created_at)
            if status == 'released' and released_at:
                _audit(conn, SEED_ACTOR, 'pledge.released', 'pledge', ref,
                       {'pet_id': pet_id, 'amount_cents': amount, 'example': True}, released_at)
            if status == 'refunded' and closed_at:
                _audit(conn, SEED_ACTOR, 'pledge.refunded', 'pledge', ref,
                       {'pet_id': pet_id, 'amount_cents': amount, 'example': True}, closed_at)
            return ref

        def add_update(pet_id, rid, note, ago):
            at = iso(now - ago)
            cur = conn.execute(
                'INSERT INTO pet_updates (pet_id, rescuer_id, note, is_example, created_at) VALUES (?, ?, ?, 1, ?)',
                (pet_id, rid, note, at))
            _audit(conn, SEED_ACTOR, 'update.created', 'pet', pet_id,
                   {'update_id': cur.lastrowid, 'released_cents': 0, 'example': True}, at)

        roles = {rec['id']: rec['role'] for rec in profiles}
        for rec in profiles:
            rid, role = rec['id'], roles[rec['id']]
            pets = by_risk(rid)
            if not pets:
                continue
            if role == 'large':
                p0, p1, p2, p3 = pets[:4]
                add_pledge(p0, 'Example donor — Aisyah', 'aisyah@example.test', 2500, 'one_time', 'allocated',
                           timedelta(days=1), message='Example activity: hoping this one gets noticed.')
                add_pledge(p1, 'Example donor — Daniel', 'daniel@example.test', 5000, 'one_time',
                           'released', timedelta(days=6), released_ago=timedelta(days=3))
                add_update(p1, rid, f'Example update: {display_name(pets_by_id[p1]["name"], pets_by_id[p1]["species"])} '
                                    'had a vet check and a family has booked a meet-and-greet.', timedelta(days=3))
                add_pledge(p2, 'Example donor — Priya', 'priya@example.test', 1000, 'monthly', 'allocated',
                           timedelta(days=2))
                add_pledge(p3, 'Example donor — Hafiz', 'hafiz@example.test', 2500, 'monthly', 'released',
                           timedelta(days=9), released_ago=timedelta(days=5))
                add_update(p3, rid, 'Example update: vaccination card is up to date and the pet is eating well.',
                           timedelta(days=5))
            elif role == 'medium':
                p0, p1 = pets[:2]
                add_pledge(p0, 'Example donor — Nurul', 'nurul@example.test', 2500, 'one_time', 'allocated',
                           timedelta(days=1), message='Example activity: good luck, little one.')
                add_pledge(p1, 'Example donor — Arjun', 'arjun@example.test', 1000, 'one_time', 'released',
                           timedelta(days=5), released_ago=timedelta(days=2))
                add_update(p1, rid, 'Example update: recovered from a mild skin issue and is ready for visits.',
                           timedelta(days=2))
            else:
                p0 = pets[0]
                if rid == profiles[6]['id']:
                    add_pledge(p0, 'Example donor — Mei Ling', 'meiling@example.test', 2500, 'one_time', 'allocated',
                               timedelta(days=1), message='Example activity: sponsored after reading the reasons.')
                else:
                    add_pledge(p0, 'Example donor — Farah', 'farah@example.test', 1500, 'one_time', 'allocated',
                               timedelta(days=1))
                    add_pledge(p0, 'Example donor — Jason', 'jason@example.test', 1000, 'one_time', 'released',
                               timedelta(days=4), released_ago=timedelta(days=2))
                    add_update(p0, rid, 'Example update: first vaccinations done; sleeping and eating normally.',
                               timedelta(days=2))

        # One refunded example (pet without other seed pledges).
        large_rids = [r['id'] for r in profiles if r['role'] == 'large']
        refund_pet = by_risk(large_rids[0])[5]
        add_pledge(refund_pet, 'Example donor — Siew', 'siew@example.test', 2500, 'one_time', 'refunded',
                   timedelta(days=8), released_ago=timedelta(days=7),
                   message='Example activity: refunded at the donor’s request.')

        # One large pledge (> RM 400) that opens a review flag.
        large_pet = by_risk(large_rids[1])[6]
        large_ref = add_pledge(large_pet, 'Example donor — Wei Ming', 'weiming@example.test', 42_000, 'one_time',
                               'allocated', timedelta(hours=3),
                               message='Example activity: an above-threshold pledge for the review queue.')
        abuse.open_flag(conn, 'large_pledge', large_ref,
                        'Sponsorship of RM 420.00 is above the RM 400 review threshold. Approve, dismiss, or refund it '
                        '(simulated).', now - timedelta(hours=3), actor=SEED_ACTOR)

        # One simulated brand match so the sponsor pool shows activity from the start.
        match_brand = settings.brands[0]
        match_pet = by_risk(large_rids[2])[7]
        match_ref = 'SM-' + new_reference('', 9).lstrip('-')
        add_pledge(match_pet, f'{match_brand["name"]} (mock match)', f'sponsor+{match_brand["id"]}@demo.local',
                   10_000, 'one_time', 'allocated', timedelta(days=2), brand=match_brand['id'],
                   message='Example activity: simulated brand matching pledge.', reference=match_ref)
        conn.execute(
            'INSERT INTO sponsor_matches (brand_id, amount_cents, pet_id, pledge_ref, is_example, created_at) '
            'VALUES (?, ?, ?, ?, 1, ?)',
            (match_brand['id'], 10_000, match_pet, match_ref, iso(now - timedelta(days=2))))

        # One decline-burst example flag (no pledge attached).
        abuse.open_flag(conn, 'decline_burst', 'ip:demo-burst',
                        '3 declined card attempts in 10 minutes from one network (example flag). No pledge was '
                        'created; checkout pauses for that network automatically.', now - timedelta(hours=1),
                        actor=SEED_ACTOR)

        _audit(conn, SEED_ACTOR, 'demo.seeded', 'system', 'seed',
               {'pets': len(catalog['pets']), 'rescuer_profiles': len(profiles)}, created)
    log.info('seeded database: %d pets, %d rescuer profiles', len(catalog['pets']), len(profiles))
    return {'seeded': True, 'pets': len(catalog['pets']), 'rescuers': len(profiles)}


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    print(seed_database(force='--force' in __import__('sys').argv))
