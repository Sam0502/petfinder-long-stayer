"""End-to-end API tests for the Sponsor a Long-Stayer demo backend.

These exercise the real seeded SQLite database, the real serving bundle
(LightGBM + ONNX photo encoder) and the simulated payment gateway. No network
access is needed. Every test that touches anti-abuse limits uses its own
synthetic client IP (``X-Forwarded-For``; TRUST_PROXY=1 in conftest).
"""
from __future__ import annotations

import base64
import io
import re
import uuid
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PET_ASSETS = ROOT / 'app' / 'static' / 'assets' / 'pets'

ADMIN = ('admin@demo.local', 'demo-admin')
RESCUER1 = ('rescuer1@demo.local', 'demo-rescuer')
RESCUER5 = ('rescuer5@demo.local', 'demo-rescuer')
RESCUER7 = ('rescuer7@demo.local', 'demo-rescuer')

GOOD_CARD = '4242 4242 4242 4242'
DECLINE_CARD = '4000 0000 0000 0002'
INSUFFICIENT_CARD = '4000 0000 0000 9995'

_state = {'ip': 0}
_claimed_pets: set[str] = set()


# --------------------------------------------------------------------------- helpers
def fresh_ip() -> str:
    _state['ip'] += 1
    n = _state['ip']
    return f'10.{(n >> 16) & 255}.{(n >> 8) & 255}.{n & 255}'


def h(ip: str) -> dict:
    return {'X-Forwarded-For': ip}


def fresh_email() -> str:
    return f'donor-{uuid.uuid4().hex[:10]}@example.com'


def err(resp) -> dict:
    body = resp.json()
    assert 'error' in body, f'expected an error envelope, got {body}'
    return body['error']


def claim_pet(client, min_remaining: int = 10_000) -> str:
    """Return an available catalog pet id with enough monthly cap room, unused by earlier tests."""
    for page in range(1, 10):
        r = client.get('/api/pets', params={'limit': 48, 'page': page})
        assert r.status_code == 200
        for it in r.json()['items']:
            if it['id'] not in _claimed_pets and it['remaining_cents'] >= min_remaining:
                _claimed_pets.add(it['id'])
                return it['id']
    raise AssertionError('ran out of suitable unclaimed pets')


def fetch_challenge(client, ip: str) -> tuple[str, str]:
    r = client.get('/api/challenge', headers=h(ip))
    assert r.status_code == 200
    d = r.json()
    m = re.search(r'(\d+)\s*\+\s*(\d+)', d['prompt'])
    assert m, d
    return d['token'], str(int(m.group(1)) + int(m.group(2)))


def checkout_body(client, pet_id: str, ip: str, *, amount: int = 1000, cadence: str = 'one_time',
                  card: str = GOOD_CARD, donor_name: str = 'Test Donor', email: str | None = None,
                  exp: str = '12/34', cvc: str = '123', message: str = 'Wishing you a home soon.',
                  key: str | None = None, challenge_answer: str | None = None,
                  honeypot: str = '') -> dict:
    token, answer = fetch_challenge(client, ip)
    return {
        'pet_id': pet_id,
        'amount_cents': amount,
        'cadence': cadence,
        'donor_name': donor_name,
        'donor_email': email or fresh_email(),
        'donor_message': message,
        'idempotency_key': key or str(uuid.uuid4()),
        'card': {'number': card, 'exp': exp, 'cvc': cvc, 'name': donor_name},
        'challenge_token': token,
        'challenge_answer': answer if challenge_answer is None else challenge_answer,
        'honeypot': honeypot,
    }


def do_checkout(client, pet_id: str, ip: str, **kw):
    return client.post('/api/checkout', json=checkout_body(client, pet_id, ip, **kw), headers=h(ip))


def login(client, creds: tuple[str, str], ip: str | None = None):
    email, password = creds
    return client.post('/api/auth/login', json={'email': email, 'password': password},
                       headers=h(ip or fresh_ip()))


def login_ok(client, creds: tuple[str, str]) -> dict:
    r = login(client, creds)
    assert r.status_code == 200, r.text
    user = r.json()['user']
    assert user['email'] == creds[0]
    return user


def ledger(client, **params) -> dict:
    r = client.get('/api/admin/ledger', params=params)
    assert r.status_code == 200, r.text
    return r.json()


def admin_client(new_client):
    c = new_client()
    login_ok(c, ADMIN)
    return c


def rescuer_client(new_client, creds=RESCUER1):
    c = new_client()
    login_ok(c, creds)
    return c


def is_png_or_jpeg_bytes(buf: io.BytesIO) -> bool:
    return len(buf.getvalue()) > 100


# --------------------------------------------------------------------------- health / meta
def test_health_and_meta(client):
    r = client.get('/api/health')
    assert r.status_code == 200
    health = r.json()
    assert health['status'] == 'ok' and health['model_loaded'] is True
    assert health['pets'] == 600
    assert health['bundle_version'] == 'long-stay-v1.0'
    assert len(health['model_sha256']) == 64

    meta = client.get('/api/meta').json()
    for key in ('bundle_version', 'model_sha256', 'model_loaded', 'bands', 'cap_cents', 'min_amount_cents',
                'max_amount_cents', 'large_pledge_cents', 'tiers', 'brands', 'states', 'catalog', 'limits',
                'metrics', 'links'):
        assert key in meta, key
    assert meta['min_amount_cents'] == 1000
    assert meta['max_amount_cents'] == 50000
    assert meta['cap_cents'] == 50000
    assert meta['large_pledge_cents'] == 40000
    assert meta['tiers'] == {'one_time': [1000, 2500, 5000], 'monthly': [1000, 2500]}
    assert [b['id'] for b in meta['brands']] == ['meowtain', 'kopitiam', 'rimba']
    assert set(meta['bands']['cutoffs']) == {'critical', 'high', 'watch'}
    assert meta['catalog']['total'] == 600
    assert meta['catalog']['by_species'] == {'dog': 355, 'cat': 245}
    assert meta['metrics']['validation']['grouped_auc'] == pytest.approx(0.7839, abs=1e-4)
    assert meta['links'] == {'notebook': '', 'repo': '', 'video': ''}
    assert len(meta['states']) == 13


def test_challenge_shape(client):
    d = client.get('/api/challenge').json()
    assert re.fullmatch(r'What is \d+ \+ \d+\?', d['prompt'])
    assert d['token'] and d['expires_in'] > 0


# --------------------------------------------------------------------------- feed
def test_feed_pagination_and_ordering(client):
    p1 = client.get('/api/pets', params={'limit': 5, 'page': 1}).json()
    assert set(p1) == {'items', 'total', 'page', 'limit', 'has_more'}
    assert p1['total'] == 600 and len(p1['items']) == 5 and p1['has_more'] is True
    risks = [it['risk'] for it in p1['items']]
    assert risks == sorted(risks, reverse=True), 'feed must be highest modelled risk first'
    for it in p1['items']:
        assert it['availability'] == 'available'
        assert {'id', 'name', 'display_name', 'species', 'thumb', 'risk', 'risk_pct', 'band', 'reasons',
                'pledged_cents', 'cap_cents', 'remaining_cents', 'rank_test', 'rescuer_name'} <= set(it)
        assert len(it['reasons']) <= 2
        assert it['cap_cents'] - it['pledged_cents'] == it['remaining_cents']

    p2 = client.get('/api/pets', params={'limit': 5, 'page': 2}).json()
    assert p2['page'] == 2
    assert not ({i['id'] for i in p1['items']} & {i['id'] for i in p2['items']})

    last = client.get('/api/pets', params={'limit': 48, 'page': 13}).json()
    assert len(last['items']) == 24 and last['has_more'] is False


def test_feed_filters(client):
    crit_all = []
    for page in (1, 2, 3):
        part = client.get('/api/pets', params={'band': 'critical', 'limit': 48, 'page': page}).json()
        assert part['total'] == 122
        assert all(it['band'] == 'critical' for it in part['items'])
        crit_all += part['items']
    assert len(crit_all) == 122

    cats = client.get('/api/pets', params={'species': 'cat', 'limit': 48}).json()
    assert cats['total'] == 245 and all(it['species'] == 'cat' for it in cats['items'])

    nophoto = client.get('/api/pets', params={'has_photo': 'false', 'limit': 48}).json()
    assert nophoto['total'] == 114 and all(it['has_photo'] is False for it in nophoto['items'])
    withphoto = client.get('/api/pets', params={'has_photo': 'true', 'limit': 1}).json()
    assert withphoto['total'] == 486

    perlis = client.get('/api/pets', params={'state': 41380, 'limit': 48}).json()
    assert perlis['total'] == 3 and all(it['state_code'] == 41380 for it in perlis['items'])

    combo = client.get('/api/pets',
                       params={'species': 'cat', 'band': 'lower', 'has_photo': '1', 'limit': 48}).json()
    assert combo['total'] > 0
    assert all(it['species'] == 'cat' and it['band'] == 'lower' and it['has_photo'] for it in combo['items'])

    search = client.get('/api/pets', params={'q': 'Pulau', 'limit': 48}).json()
    assert 0 < search['total'] < 600
    for it in search['items']:
        hay = ' '.join(str(it.get(k) or '') for k in
                       ('name', 'display_name', 'breed', 'state_name', 'rescuer_name')).lower()
        assert 'pulau' in hay, hay


def test_feed_validation(client):
    cases = [
        ({'sort': 'relevance'}, 'sort'),
        ({'band': 'extreme'}, 'band'),
        ({'species': 'rabbit'}, 'species'),
        ({'has_photo': 'maybe'}, 'has_photo'),
        ({'limit': 100}, 'limit'),
        ({'page': 0}, 'page'),
    ]
    for params, field in cases:
        r = client.get('/api/pets', params=params)
        assert r.status_code == 422, (params, r.text)
        e = err(r)
        assert e['code'] == 'validation_error'
        assert field in e['fields'], (params, e)


def test_pet_detail_and_404(client):
    pid = client.get('/api/pets', params={'limit': 1}).json()['items'][0]['id']
    r = client.get(f'/api/pets/{pid}')
    assert r.status_code == 200
    pet = r.json()
    assert pet['id'] == pid
    for key in ('description', 'quantity', 'reasons', 'grouped', 'band_info', 'state_seen_in_training',
                'rank_total', 'updates', 'rescuer', 'similar', 'month_label', 'pledged_cents', 'remaining_cents',
                'availability'):
        assert key in pet, key
    assert pet['band_info']['key'] == pet['band']
    assert pet['rank_total'] == 3972
    assert pet['rescuer']['id'] and pet['rescuer']['display_name']
    assert isinstance(pet['similar'], list) and len(pet['similar']) <= 4
    assert all(s['species'] == pet['species'] and s['id'] != pid for s in pet['similar'])
    assert isinstance(pet['reasons'], list) and isinstance(pet['grouped'], dict)

    r = client.get('/api/pets/does-not-exist')
    assert r.status_code == 404
    assert err(r)['code'] == 'pet_not_found'


# --------------------------------------------------------------------------- checkout
def test_checkout_approve_and_receipt(client, new_client):
    pid = claim_pet(client)
    ip = fresh_ip()
    email = fresh_email()
    r = do_checkout(client, pid, ip, amount=2500, cadence='monthly', email=email,
                    message='Get well soon, friend.')
    assert r.status_code == 201, r.text
    body = r.json()
    ref = body['reference']
    assert re.fullmatch(r'PL-[A-Z0-9]{10}', ref)
    assert body['status'] == 'allocated'
    assert body['receipt_url'] == f'/receipt/{ref}'
    assert 'allocated to the rescuer' in body['message']

    rc = client.get(f'/api/receipts/{ref}')
    assert rc.status_code == 200
    rec = rc.json()
    assert rec['reference'] == ref and rec['status'] == 'allocated'
    assert rec['amount_cents'] == 2500 and rec['cadence'] == 'monthly'
    assert rec['donor_name'] == 'Test Donor'
    assert rec['donor_email_masked'].startswith('do') and '@example.com' in rec['donor_email_masked']
    assert '***' in rec['donor_email_masked']
    assert rec['donor_message'] == 'Get well soon, friend.'
    assert rec['last4'] == '4242'
    assert rec['is_example'] is False
    assert rec['brand_match'] is None
    assert rec['pet']['id'] == pid
    assert rec['rescuer']['display_name']
    assert rec['gateway'] == {'name': 'Simulated test-mode gateway', 'mode': 'simulated'}
    steps = [s['step'] for s in rec['timeline']]
    assert steps == ['paid', 'allocated', 'released']
    assert rec['timeline'][0]['done'] and rec['timeline'][1]['done'] and rec['timeline'][2]['done'] is False
    assert 'ending 4242' in rec['timeline'][0]['detail']
    assert 'no real charge' in rec['timeline'][0]['detail'].lower()

    # card data is never persisted or echoed: only last4 appears anywhere
    assert '4242424242424242' not in rc.text
    assert '4242 4242 4242 4242' not in rc.text

    # the pledge shows up on the pet detail and lowers the remaining cap
    pet = client.get(f'/api/pets/{pid}').json()
    assert pet['pledged_cents'] >= 2500
    assert pet['remaining_cents'] == 50000 - pet['pledged_cents']

    # unknown receipt
    r = client.get('/api/receipts/PL-NOPE000000')
    assert r.status_code == 404 and err(r)['code'] == 'receipt_not_found'

    # example receipts are public too
    adm = admin_client(new_client)
    example_ref = next(p['reference'] for p in ledger(adm)['pledges'] if p['is_example'])
    rex = client.get(f'/api/receipts/{example_ref}')
    assert rex.status_code == 200 and rex.json()['is_example'] is True


def test_checkout_is_idempotent_and_conflicts(client, new_client):
    pid = claim_pet(client)
    other_pid = claim_pet(client)
    base_pid = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    base_other = client.get(f'/api/pets/{other_pid}').json()['pledged_cents']
    ip = fresh_ip()
    email = fresh_email()
    key = str(uuid.uuid4())
    body = checkout_body(client, pid, ip, amount=1500, email=email, key=key)
    r1 = client.post('/api/checkout', json=body, headers=h(ip))
    assert r1.status_code == 201, r1.text
    ref = r1.json()['reference']

    # same key + same payload -> 200 replay of the same pledge, no second row
    r2 = client.post('/api/checkout', json=body, headers=h(ip))
    assert r2.status_code == 200, r2.text
    assert r2.json() == {'reference': ref, 'status': 'allocated', 'idempotent': True,
                         'receipt_url': f'/receipt/{ref}'}
    adm = admin_client(new_client)
    assert len(ledger(adm, q=ref)['pledges']) == 1

    # same key, different amount -> 409 conflict, nothing new created
    conflict = dict(body)
    conflict['amount_cents'] = 2000
    r3 = client.post('/api/checkout', json=conflict, headers=h(ip))
    assert r3.status_code == 409
    assert err(r3)['code'] == 'idempotency_conflict'

    conflict2 = checkout_body(client, other_pid, ip, amount=1500, email=email, key=key)
    r4 = client.post('/api/checkout', json=conflict2, headers=h(ip))
    assert r4.status_code == 409
    assert err(r4)['code'] == 'idempotency_conflict'
    assert client.get(f'/api/pets/{other_pid}').json()['pledged_cents'] == base_other
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base_pid + 1500


def test_checkout_validation_fields(client):
    pid = claim_pet(client)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    ip = fresh_ip()
    body = checkout_body(client, pid, ip)
    body.update({
        'pet_id': '',
        'amount_cents': 500,
        'cadence': 'weekly',
        'donor_name': 'A',
        'donor_email': 'not-an-email',
        'donor_message': 'x' * 400,
        'idempotency_key': 'short',
        'challenge_answer': 'wrong',
    })
    body['card'] = {'number': '4242 4242 4242 4241', 'exp': '01/20', 'cvc': '12', 'name': 'x' * 100}
    r = client.post('/api/checkout', json=body, headers=h(ip))
    assert r.status_code == 422, r.text
    e = err(r)
    assert e['code'] == 'validation_error'
    fields = e['fields']
    for key in ('pet_id', 'amount_cents', 'cadence', 'donor_name', 'donor_email', 'donor_message',
                'idempotency_key', 'card.number', 'card.exp', 'card.cvc', 'card.name', 'challenge_answer'):
        assert key in fields, (key, fields)
    assert 'look right' in fields['card.number']
    assert 'expired' in fields['card.exp'].lower()
    # nothing was persisted for the invalid attempt
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base

    # amount too large for one pledge
    r = do_checkout(client, pid, fresh_ip(), amount=50001)
    assert r.status_code == 422 and 'amount_cents' in err(r)['fields']

    # too many digits
    r = do_checkout(client, pid, fresh_ip(), card='4242 4242 4242 4242 4242')
    assert r.status_code == 422 and 'card.number' in err(r)['fields']

    # bad Luhn is rejected before any charge
    r = do_checkout(client, pid, fresh_ip(), card='4242 4242 4242 4240')
    assert r.status_code == 422 and 'card.number' in err(r)['fields']

    # expired expiry and malformed expiry
    for exp in ('01/20', '13/30', 'soon'):
        r = do_checkout(client, pid, fresh_ip(), exp=exp)
        assert r.status_code == 422 and 'card.exp' in err(r)['fields'], exp

    # malformed JSON body
    r = client.post('/api/checkout', content=b'{oops', headers={**h(fresh_ip()), 'Content-Type': 'application/json'})
    assert r.status_code == 400 and err(r)['code'] == 'invalid_json'
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base


def test_checkout_challenge_and_honeypot(client):
    pid = claim_pet(client)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    ip = fresh_ip()
    r = do_checkout(client, pid, ip, challenge_answer='9999')
    assert r.status_code == 422
    e = err(r)
    assert 'challenge_answer' in e['fields']
    assert 'refresh the question' in e['fields']['challenge_answer'].lower()

    # garbage token is rejected the same way
    body = checkout_body(client, pid, fresh_ip())
    body['challenge_token'] = 'garbage.token'
    r = client.post('/api/checkout', json=body, headers=h(fresh_ip()))
    assert r.status_code == 422 and 'challenge_answer' in err(r)['fields']

    # honeypot -> 400 bot_blocked, no pledge
    r = do_checkout(client, pid, fresh_ip(), honeypot='i-am-a-bot')
    assert r.status_code == 400
    assert err(r)['code'] == 'bot_blocked'
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base
    # rescuer chat text in the honeypot is fine
    r = do_checkout(client, pid, fresh_ip(), honeypot='', amount=1000)
    assert r.status_code == 201


def test_checkout_declined_and_insufficient(client, new_client):
    pid = claim_pet(client)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    r = do_checkout(client, pid, fresh_ip(), card=DECLINE_CARD)
    assert r.status_code == 402
    e = err(r)
    assert e['code'] == 'card_declined'
    assert 'No money moved' in e['message']
    assert e['last4'] == '0002'

    r = do_checkout(client, pid, fresh_ip(), card=INSUFFICIENT_CARD)
    assert r.status_code == 402
    e = err(r)
    assert e['code'] == 'insufficient_funds'
    assert 'insufficient funds' in e['message'].lower()
    assert e['last4'] == '9995'

    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base

    # declined attempts are not recorded as pledges (and not stored as failed rows)
    adm = admin_client(new_client)
    assert ledger(adm, status='failed')['pledges'] == []


def test_decline_burst_pauses_checkout_and_opens_flag(client, new_client):
    pid = claim_pet(client)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    ip = fresh_ip()
    for i in range(3):
        r = do_checkout(client, pid, ip, card=DECLINE_CARD)
        assert r.status_code == 402, (i, r.text)

    # the next attempt from the same network is paused before validation/charge
    r = do_checkout(client, pid, ip, card=GOOD_CARD)
    assert r.status_code == 429, r.text
    e = err(r)
    assert e['code'] == 'declines_paused'
    assert int(r.headers['Retry-After']) > 0
    assert 'paused' in e['message'].lower()
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base

    # a different network is unaffected
    r = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert r.status_code == 201, r.text

    # the burst opened a decline_burst review flag
    adm = admin_client(new_client)
    burst = [f for f in ledger(adm)['flags'] if f['kind'] == 'decline_burst' and f['status'] == 'open']
    assert burst, 'expected an open decline_burst flag'
    flag = max(burst, key=lambda f: f['id'])
    assert flag['refundable'] is False
    assert flag['entity_display'].startswith('ip:')
    assert 'declined card attempts' in flag['detail']


def test_checkout_cap_enforced(client, new_client):
    pid = claim_pet(client, min_remaining=50_000)
    # RM 450 approved (also above the RM 400 review threshold)
    r = do_checkout(client, pid, fresh_ip(), amount=45000)
    assert r.status_code == 201, r.text
    ref = r.json()['reference']

    # RM 60 would exceed the remaining RM 50 room
    r = do_checkout(client, pid, fresh_ip(), amount=6000)
    assert r.status_code == 409, r.text
    e = err(r)
    assert e['code'] == 'cap_exceeded'
    assert e['cap_cents'] == 50000 and e['remaining_cents'] == 5000 and e['pledged_cents'] == 45000

    # exactly the remaining RM 50 is accepted, then the pet is full
    r = do_checkout(client, pid, fresh_ip(), amount=5000)
    assert r.status_code == 201, r.text
    second_ref = r.json()['reference']

    r = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert r.status_code == 409 and err(r)['code'] == 'cap_exceeded'
    assert err(r)['remaining_cents'] == 0

    pet = client.get(f'/api/pets/{pid}').json()
    assert pet['pledged_cents'] == 50000 and pet['remaining_cents'] == 0

    # the RM 450 pledge opened a large_pledge flag; the RM 50 pledge did not
    adm = admin_client(new_client)
    data = ledger(adm, q=ref)
    assert any(f['kind'] == 'large_pledge' and f['entity_ref'] == ref for f in data['flags'])
    data2 = ledger(adm, q=second_ref)
    assert not any(f['entity_ref'] == second_ref for f in data2['flags'])


def test_checkout_email_velocity(client):
    email = fresh_email()
    ip = fresh_ip()  # seven attempts from one IP is fine (hourly limit is 10)
    pid = claim_pet(client, min_remaining=10_000)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    for i in range(5):
        r = do_checkout(client, pid, ip, amount=1000, email=email)
        assert r.status_code == 201, (i, r.text)
        assert r.json()['status'] == 'allocated'

    r = do_checkout(client, pid, ip, amount=1000, email=email)
    assert r.status_code == 429, r.text
    e = err(r)
    assert e['code'] == 'email_limit'
    assert int(r.headers['Retry-After']) > 0
    assert 'already made 5 sponsorships' in e['message']
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base + 5000

    # a different email from the same network still works
    r = do_checkout(client, claim_pet(client), ip, amount=1000, email=fresh_email())
    assert r.status_code == 201, r.text


def test_checkout_ip_hourly_limit(client):
    pid = claim_pet(client)
    ip = fresh_ip()
    # ten invalid attempts still count as checkout attempts for this network
    for i in range(10):
        r = client.post('/api/checkout', json={}, headers=h(ip))
        assert r.status_code == 422, (i, r.text)

    r = do_checkout(client, pid, ip, amount=1000)
    assert r.status_code == 429, r.text
    e = err(r)
    assert e['code'] == 'rate_limited'
    assert int(r.headers['Retry-After']) > 0
    assert 'checkout attempts' in e['message'].lower()

    # another network is not affected
    r = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert r.status_code == 201, r.text


def test_checkout_rejects_unknown_pet(client):
    r = do_checkout(client, 'missing-pet-id', fresh_ip(), amount=1000)
    assert r.status_code == 404
    assert err(r)['code'] == 'pet_not_found'


# --------------------------------------------------------------------------- auth + rescuer
def test_auth_login_logout_and_roles(client, new_client):
    # wrong password is rejected and leaves no session
    c = new_client()
    r = login(c, (RESCUER1[0], 'not-the-password'))
    assert r.status_code == 401
    assert err(r)['code'] == 'invalid_credentials'
    assert c.get('/api/auth/me').json() == {'user': None}

    # unknown / non-demo accounts cannot sign in
    r = login(c, ('rescuer-other@example.invalid', 'demo-rescuer'))
    assert r.status_code == 401

    # demo rescuer signs in; cookie is HttpOnly + SameSite=Lax + Path=/
    r = login(c, RESCUER1)
    assert r.status_code == 200
    user = r.json()['user']
    assert user['role'] == 'rescuer' and user['is_demo'] is True
    assert user['display_name'] == 'Riverside Paws Rescue'
    set_cookie = r.headers.get('set-cookie', '').lower()
    assert 'sl_session=' in set_cookie and 'httponly' in set_cookie and 'samesite=lax' in set_cookie
    assert 'path=/' in set_cookie
    assert c.get('/api/auth/me').json()['user']['id'] == user['id']

    # unauthenticated access to protected endpoints
    anon = new_client()
    assert anon.get('/api/rescuer/queue').status_code == 401
    assert anon.get('/api/admin/ledger').status_code == 401
    assert anon.post('/api/admin/pledges/PL-X/refund').status_code == 401
    assert err(anon.get('/api/admin/ledger'))['code'] == 'not_authenticated'

    # rescuer cannot use admin endpoints
    r = c.get('/api/admin/ledger')
    assert r.status_code == 403 and err(r)['code'] == 'forbidden'
    assert c.post('/api/admin/pledges/PL-X/refund').status_code == 403
    assert c.post('/api/admin/flags/1', json={'action': 'approve'}).status_code == 403

    # admin cannot use rescuer endpoints
    adm = new_client()
    login_ok(adm, ADMIN)
    assert adm.get('/api/admin/ledger').status_code == 200
    r = adm.get('/api/rescuer/queue')
    assert r.status_code == 403
    adm_user = adm.get('/api/auth/me').json()['user']
    assert adm_user['email'] == 'admin@demo.local' and adm_user['role'] == 'admin'

    # logout clears the session cookie
    r = c.post('/api/auth/logout')
    assert r.status_code == 200 and r.json() == {'ok': True}
    assert c.get('/api/auth/me').json() == {'user': None}
    assert c.get('/api/rescuer/queue').status_code == 401


def test_login_rate_limit(new_client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, 'login_limit', 3)
    c = new_client()
    ip = fresh_ip()
    for _ in range(3):
        r = login(c, (RESCUER1[0], 'wrong-password'), ip=ip)
        assert r.status_code == 401
    r = login(c, RESCUER1, ip=ip)
    assert r.status_code == 429
    assert err(r)['code'] == 'rate_limited'
    assert int(r.headers['Retry-After']) > 0
    # valid credentials from another network still work
    assert login(new_client(), RESCUER1).status_code == 200


def test_rescuer_queue_and_ownership(client, new_client):
    c = rescuer_client(new_client, RESCUER1)
    q = c.get('/api/rescuer/queue')
    assert q.status_code == 200
    data = q.json()
    assert data['rescuer']['email'] == RESCUER1[0]
    assert len(data['pets']) == 21
    summary = data['summary']
    assert summary['pets'] == 21
    assert summary['critical'] + summary['high'] + summary['watch'] + summary['lower'] == 21
    pet = data['pets'][0]
    for key in ('id', 'display_name', 'species', 'age_months', 'risk', 'risk_pct', 'band', 'band_info',
                'reasons', 'top_reasons', 'grouped', 'availability', 'description', 'rescuer_listings',
                'rank_test', 'pledges', 'allocated_cents', 'released_cents', 'updates', 'rescored_at'):
        assert key in pet, key
    # brand_match on rescuer pledges is a brand name string (or None)
    for p in (pl for pet_ in data['pets'] for pl in pet_['pledges']):
        assert p['brand_match'] is None or isinstance(p['brand_match'], str)
    # highest modelled risk first
    risks = [p['risk'] for p in data['pets']]
    assert risks == sorted(risks, reverse=True)

    # another rescuer sees a different queue (8 pets for rescuer5, 1 for rescuer7)
    c5 = rescuer_client(new_client, RESCUER5)
    q5 = c5.get('/api/rescuer/queue').json()
    assert len(q5['pets']) == 8
    mine = {p['id'] for p in data['pets']}
    assert not (mine & {p['id'] for p in q5['pets']}), 'rescuer queues must be disjoint'

    c7 = rescuer_client(new_client, RESCUER7)
    assert len(c7.get('/api/rescuer/queue').json()['pets']) == 1

    # ownership: rescuer5 cannot change rescuer1's pet
    victim = next(p for p in data['pets'] if p['availability'] == 'available')
    r = c5.post(f"/api/rescuer/pets/{victim['id']}/updates", json={'note': 'Not my listing at all.'})
    assert r.status_code == 403 and err(r)['code'] == 'forbidden'
    r = c5.post(f"/api/rescuer/pets/{victim['id']}/status", json={'status': 'reserved'})
    assert r.status_code == 403 and err(r)['code'] == 'forbidden'
    assert client.get(f"/api/pets/{victim['id']}").json()['availability'] == 'available'

    # unknown pet -> 404
    r = c.post('/api/rescuer/pets/nope/updates', json={'note': 'Still not my listing.'})
    assert r.status_code == 404 and err(r)['code'] == 'pet_not_found'

    # validation
    r = c.post(f"/api/rescuer/pets/{victim['id']}/updates", json={'note': 'abc'})
    assert r.status_code == 422 and 'note' in err(r)['fields']
    r = c.post(f"/api/rescuer/pets/{victim['id']}/updates", json={'note': 'x' * 501})
    assert r.status_code == 422 and 'note' in err(r)['fields']
    r = c.post(f"/api/rescuer/pets/{victim['id']}/status", json={'status': 'gone'})
    assert r.status_code == 422 and 'status' in err(r)['fields']


def test_rescuer_update_releases_allocated_pledges(client, new_client):
    rescuer = rescuer_client(new_client, RESCUER1)
    queue = rescuer.get('/api/rescuer/queue').json()
    pet = next(p for p in queue['pets'] if p['availability'] == 'available')
    pid = pet['id']

    # sponsor RM 25 + RM 10 on the pet (allocated, waiting for an update)
    r1 = do_checkout(client, pid, fresh_ip(), amount=2500, donor_name='Nurul Demo',
                     message='Rooting for you.')
    assert r1.status_code == 201, r1.text
    r2 = do_checkout(client, pid, fresh_ip(), amount=1000, donor_name='Second Donor')
    assert r2.status_code == 201, r2.text
    ref1, ref2 = r1.json()['reference'], r2.json()['reference']

    before = rescuer.get('/api/rescuer/queue').json()
    pet_before = next(p for p in before['pets'] if p['id'] == pid)
    assert {ref1, ref2} <= {p['reference'] for p in pet_before['pledges']}
    assert pet_before['allocated_cents'] >= 3500
    assert pet_before['has_pending_pledges'] is True
    assert all(p['status'] == 'allocated' for p in pet_before['pledges'] if p['reference'] in (ref1, ref2))
    mine_before = next(p for p in pet_before['pledges'] if p['reference'] == ref1)
    assert mine_before['donor_name'] == 'Nurul Demo' and mine_before['amount_cents'] == 2500
    assert mine_before['last4'] == '4242'

    # posting an update releases every allocated pledge on the pet
    note = 'Vet check passed and vaccination card is ready for the adopter.'
    r = rescuer.post(f'/api/rescuer/pets/{pid}/updates', json={'note': note})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body['update']['note'] == note and body['update']['is_example'] is False
    assert {ref1, ref2} <= set(body['released_references'])
    assert body['released_count'] >= 2
    assert body['released_cents'] >= 3500
    assert 'simulated payout' in body['message']

    # receipt timeline shows released and the update is attached
    rec = client.get(f'/api/receipts/{ref1}').json()
    assert rec['status'] == 'released' and rec['released_at']
    assert rec['timeline'][-1]['step'] == 'released' and rec['timeline'][-1]['done'] is True
    assert any(u['note'] == note for u in rec['updates'])
    assert any(u['note'] == note for u in client.get(f'/api/pets/{pid}').json()['updates'])

    after = rescuer.get('/api/rescuer/queue').json()
    pet_after = next(p for p in after['pets'] if p['id'] == pid)
    assert pet_after['released_cents'] == pet_before['released_cents'] + body['released_cents']
    assert pet_after['allocated_cents'] == 0
    assert all(p['status'] == 'released' for p in pet_after['pledges'] if p['reference'] in (ref1, ref2))
    assert after['summary']['released_count'] >= before['summary']['released_count'] + 2

    # a released pledge can no longer be refunded by the admin
    adm = admin_client(new_client)
    r = adm.post(f'/api/admin/pledges/{ref1}/refund')
    assert r.status_code == 409
    assert err(r)['code'] == 'already_released'
    row = ledger(adm, q=ref1)['pledges'][0]
    assert row['status'] == 'released' and row['refundable'] is False

    # a later update with no allocated pledges waiting is honest about it
    r = rescuer.post(f'/api/rescuer/pets/{pid}/updates', json={'note': 'Another small update, nothing pending.'})
    assert r.status_code == 201
    assert r.json()['released_count'] == 0 and r.json()['released_cents'] == 0
    assert 'No allocated pledges' in r.json()['message']


def test_rescuer_status_pauses_sponsorship(client, new_client):
    rescuer = rescuer_client(new_client, RESCUER1)
    queue = rescuer.get('/api/rescuer/queue').json()
    pet = next(p for p in queue['pets'] if p['availability'] == 'available')
    pid = pet['id']

    total_before = client.get('/api/pets', params={'limit': 1}).json()['total']
    r = rescuer.post(f'/api/rescuer/pets/{pid}/status', json={'status': 'reserved'})
    assert r.status_code == 200 and r.json()['availability'] == 'reserved'

    # hidden from the public feed and checkout is paused
    assert client.get('/api/pets', params={'limit': 1}).json()['total'] == total_before - 1
    detail = client.get(f'/api/pets/{pid}').json()
    assert detail['availability'] == 'reserved'
    rc = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert rc.status_code == 409 and err(rc)['code'] == 'pet_unavailable'

    # medical hold behaves the same
    r = rescuer.post(f'/api/rescuer/pets/{pid}/status', json={'status': 'medical_hold'})
    assert r.status_code == 200 and r.json()['availability'] == 'medical_hold'
    rc = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert rc.status_code == 409 and err(rc)['code'] == 'pet_unavailable'

    # back to available: visible and sponsorable again
    r = rescuer.post(f'/api/rescuer/pets/{pid}/status', json={'status': 'available'})
    assert r.status_code == 200 and r.json()['availability'] == 'available'
    assert client.get('/api/pets', params={'limit': 1}).json()['total'] == total_before
    rc = do_checkout(client, pid, fresh_ip(), amount=1000)
    assert rc.status_code == 201, rc.text

    q = rescuer.get('/api/rescuer/queue').json()
    assert len(q['pets']) == 21
    assert all(p['availability'] in ('available', 'reserved', 'medical_hold') for p in q['pets'])


# --------------------------------------------------------------------------- admin
def test_admin_ledger_and_refund_flow(client, new_client):
    adm = admin_client(new_client)
    data = ledger(adm)
    assert data['user']['role'] == 'admin'
    for key in ('pledges', 'flags', 'summary', 'audit', 'rate_limits', 'sponsor_matches', 'generated_at'):
        assert key in data, key
    summary = data['summary']
    for key in ('totals_by_status', 'total_pledged_cents', 'allocated_cents', 'released_cents',
                'refunded_cents', 'month_pledged_cents', 'open_flags', 'pledges_count', 'examples_count'):
        assert key in summary, key
    assert data['pledges'] and len(data['pledges']) <= 500
    p = data['pledges'][0]
    for key in ('reference', 'pet_id', 'pet_display_name', 'donor_name', 'donor_email_masked', 'amount_cents',
                'cadence', 'status', 'status_label', 'rescuer_name', 'brand_match', 'refundable',
                'is_example', 'created_at'):
        assert key in p, key
    assert '***' in p['donor_email_masked']
    # seeded example rows are present and follow the same rule: refundable only while allocated
    examples = [x for x in data['pledges'] if x['is_example']]
    assert examples
    assert all(x['refundable'] == (x['status'] == 'allocated') for x in data['pledges'])
    assert any(x['status'] == 'refunded' for x in examples)

    # ledger filter validation
    r = adm.get('/api/admin/ledger', params={'status': 'bad'})
    assert r.status_code == 422 and 'status' in err(r)['fields']

    pid = claim_pet(client)
    base = client.get(f'/api/pets/{pid}').json()['pledged_cents']
    r = do_checkout(client, pid, fresh_ip(), amount=1500, donor_name='Refund Me')
    assert r.status_code == 201
    ref = r.json()['reference']

    found = ledger(adm, status='allocated', q=ref)
    assert [x['reference'] for x in found['pledges']] == [ref]
    row = found['pledges'][0]
    assert row['refundable'] is True and row['status'] == 'allocated'
    assert row['donor_name'] == 'Refund Me' and row['amount_cents'] == 1500
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base + 1500

    # search also matches donor name, pet name and status label terms
    assert ledger(adm, q='refund me')['pledges'][0]['reference'] == ref

    # simulated refund
    before = ledger(adm)['summary']
    r = adm.post(f'/api/admin/pledges/{ref}/refund')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['reference'] == ref and body['status'] == 'refunded' and body['closed_at']
    assert 'no longer counts' in body['message']
    after = ledger(adm)['summary']
    assert after['refunded_cents'] == before['refunded_cents'] + 1500
    assert after['allocated_cents'] == before['allocated_cents'] - 1500
    assert after['totals_by_status']['refunded']['count'] == before['totals_by_status']['refunded']['count'] + 1

    # receipt reflects the refund; the amount is freed from the pet's monthly cap
    rec = client.get(f'/api/receipts/{ref}').json()
    assert rec['status'] == 'refunded' and rec['closed_at']
    assert rec['timeline'][-1]['step'] == 'refunded' and rec['timeline'][-1]['done'] is True
    assert client.get(f'/api/pets/{pid}').json()['pledged_cents'] == base

    # refunded rows are filterable and no longer refundable
    refunded = ledger(adm, status='refunded', q=ref)
    assert [x['reference'] for x in refunded['pledges']] == [ref]
    assert refunded['pledges'][0]['refundable'] is False
    r = adm.post(f'/api/admin/pledges/{ref}/refund')
    assert r.status_code == 409 and err(r)['code'] == 'not_refundable'
    r = adm.post('/api/admin/pledges/PL-NOPE000000/refund')
    assert r.status_code == 404 and err(r)['code'] == 'pledge_not_found'

    # audit log recorded both actions
    actions = [(a['action'], a['entity_id']) for a in ledger(adm, q=ref)['audit']]
    assert ('pledge.created', ref) in actions
    assert ('pledge.refunded', ref) in actions


def test_admin_flag_actions(client, new_client):
    adm = admin_client(new_client)
    rescuer = rescuer_client(new_client, RESCUER1)  # non-admin must be refused

    # exactly RM 400 does not open a review flag; anything above does
    pid_ok = claim_pet(client, min_remaining=40_000)
    r = do_checkout(client, pid_ok, fresh_ip(), amount=40000)
    assert r.status_code == 201, r.text
    ref_ok = r.json()['reference']
    assert not any(f['entity_ref'] == ref_ok for f in ledger(adm)['flags'])

    refs = []
    for _ in range(3):
        pid = claim_pet(client, min_remaining=45_000)
        r = do_checkout(client, pid, fresh_ip(), amount=45000)
        assert r.status_code == 201, r.text
        refs.append(r.json()['reference'])
    ref_approve, ref_dismiss, ref_refund = refs

    flags = ledger(adm)['flags']
    by_ref = {f['entity_ref']: f for f in flags if f['kind'] == 'large_pledge'}
    for ref in refs:
        assert ref in by_ref, 'large pledge should open a review flag'
        f = by_ref[ref]
        assert f['status'] == 'open' and f['refundable'] is True and f['resolution'] is None
        assert 'RM 450.00' in f['detail'] and 'RM 400' in f['detail']

    # non-admins cannot resolve flags
    fid = by_ref[ref_approve]['id']
    r = rescuer.post(f'/api/admin/flags/{fid}', json={'action': 'approve'})
    assert r.status_code == 403

    # invalid action / unknown flag
    assert adm.post(f'/api/admin/flags/{fid}', json={'action': 'nuke'}).status_code == 422
    assert adm.post('/api/admin/flags/999999', json={'action': 'dismiss'}).status_code == 404

    # 1) approve: flag resolved, pledge untouched and still allocated (refundable)
    r = adm.post(f'/api/admin/flags/{fid}', json={'action': 'approve'})
    assert r.status_code == 200, r.text
    out = r.json()['flag']
    assert out['status'] == 'resolved' and out['resolution'] == 'approved' and out['resolved_by'] == ADMIN[0]
    assert 'approved' in r.json()['message'].lower()
    assert ledger(adm, q=ref_approve)['pledges'][0]['status'] == 'allocated'
    # a closed flag cannot be actioned again
    r = adm.post(f'/api/admin/flags/{fid}', json={'action': 'dismiss'})
    assert r.status_code == 409 and err(r)['code'] == 'flag_closed'

    # 2) dismiss: flag dismissed, pledge unchanged
    fid2 = by_ref[ref_dismiss]['id']
    r = adm.post(f'/api/admin/flags/{fid2}', json={'action': 'dismiss'})
    assert r.status_code == 200
    assert r.json()['flag']['status'] == 'dismissed' and r.json()['flag']['resolution'] == 'dismissed'
    assert 'dismissed' in r.json()['message'].lower()
    assert ledger(adm, q=ref_dismiss)['pledges'][0]['status'] == 'allocated'

    # 3) refund through the flag: flag resolved as refunded, pledge refunded
    fid3 = by_ref[ref_refund]['id']
    r = adm.post(f'/api/admin/flags/{fid3}', json={'action': 'refund'})
    assert r.status_code == 200, r.text
    flag3 = r.json()['flag']
    assert flag3['status'] == 'resolved' and flag3['resolution'] == 'refunded'
    assert 'refunded' in r.json()['message'].lower()
    assert ledger(adm, q=ref_refund)['pledges'][0]['status'] == 'refunded'
    # refunding again through the flag is closed, and directly is not_refundable
    assert adm.post(f'/api/admin/flags/{fid3}', json={'action': 'refund'}).status_code == 409
    r = adm.post(f'/api/admin/pledges/{ref_refund}/refund')
    assert r.status_code == 409 and err(r)['code'] == 'not_refundable'

    # refund action on a decline_burst flag (no linked pledge) is refused with not_refundable
    all_flags = ledger(adm)['flags']
    burst = next((f for f in all_flags if f['kind'] == 'decline_burst' and f['status'] == 'open'), None)
    if burst is not None:
        r = adm.post(f"/api/admin/flags/{burst['id']}", json={'action': 'refund'})
        assert r.status_code == 409 and err(r)['code'] == 'not_refundable'
        # resolve works on it
        r = adm.post(f"/api/admin/flags/{burst['id']}", json={'action': 'resolve'})
        assert r.status_code == 200 and r.json()['flag']['status'] == 'resolved'


# --------------------------------------------------------------------------- sponsors
def test_sponsors_views_and_match_flow(client, new_client):
    before = client.get('/api/sponsors')
    assert before.status_code == 200
    data = before.json()
    assert [b['id'] for b in data['brands']] == ['meowtain', 'kopitiam', 'rimba']
    assert [b['name'] for b in data['brands']] == ['Meowtain Supply Co.', 'PawPrint Kopitiam', 'Rimba Pet Goods']
    used_before = {b['id']: b['used_cents'] for b in data['brands']}
    for b in data['brands']:
        assert b['used_cents'] + b['remaining_cents'] == b['pool_cap_cents']
        assert b['monogram'] and b['blurb'] and b['rule']
    assert 'month_label' in data and isinstance(data['matches'], list)
    assert any(m['is_example'] for m in data['matches'])

    # simulate a RM 25 match from Meowtain
    r = client.post('/api/sponsors/meowtain/match', json={'amount_cents': 2500}, headers=h(fresh_ip()))
    assert r.status_code == 201, r.text
    m = r.json()
    match = m['match']
    ref = match['reference']
    assert re.fullmatch(r'SM-[A-Z0-9]{10}', ref)
    assert match['brand_id'] == 'meowtain' and match['brand_name'] == 'Meowtain Supply Co.'
    assert match['amount_cents'] == 2500
    assert match['receipt_url'] == f'/receipt/{ref}'
    assert m['pool']['used_cents'] == used_before['meowtain'] + 2500
    assert m['pool']['remaining_cents'] == m['pool']['cap_cents'] - m['pool']['used_cents']
    assert 'Meowtain Supply Co.' in m['message'] and 'RM 25' in m['message']

    after = client.get('/api/sponsors').json()
    used_after = {b['id']: b['used_cents'] for b in after['brands']}
    assert used_after['meowtain'] == used_before['meowtain'] + 2500
    assert used_after['kopitiam'] == used_before['kopitiam']
    newest = after['matches'][0]
    assert newest['pledge_ref'] == ref and newest['brand_id'] == 'meowtain'
    assert newest['pet_id'] == match['pet_id'] and newest['is_example'] is False
    assert newest['amount_cents'] == 2500

    # receipt, pet page and admin ledger all reflect the brand match
    rec = client.get(f'/api/receipts/{ref}').json()
    assert rec['status'] == 'allocated' and rec['is_example'] is False
    assert rec['brand_match'] == {'id': 'meowtain', 'name': 'Meowtain Supply Co.'}
    assert rec['cadence'] == 'one_time' and rec['last4'] is None
    assert rec['donor_name'] == 'Meowtain Supply Co. (mock match)'
    assert rec['donor_email_masked'].startswith('sp')

    adm = admin_client(new_client)
    row = ledger(adm, q=ref)['pledges'][0]
    assert row['status'] == 'allocated' and row['is_example'] is False
    assert row['brand_match'] == {'id': 'meowtain', 'name': 'Meowtain Supply Co.'}
    assert row['cadence'] == 'one_time' and row['refundable'] is True
    assert ledger(adm)['sponsor_matches'][0]['pledge_ref'] == ref

    # the matched pet is the highest-risk available pet with enough cap room
    feed = client.get('/api/pets', params={'limit': 48}).json()['items']
    eligible = [p for p in feed if p['remaining_cents'] >= 2500]
    assert eligible and match['pet_id'] == eligible[0]['id']

    # rescuer queue surfaces the brand match as a brand name string
    owner = row['rescuer_name']
    q = None
    for creds, idx in ((RESCUER1, 1), (RESCUER5, 5), (RESCUER7, 7)):
        c = new_client()
        login_ok(c, creds)
        candidate = c.get('/api/rescuer/queue').json()
        if any(p['id'] == match['pet_id'] for p in candidate['pets']):
            q = candidate
            break
    if q is not None:  # demo-rescuer pets only; catalog-only rescuers have no login
        target = next(p for p in q['pets'] if p['id'] == match['pet_id'])
        pl = next(p for p in target['pledges'] if p['reference'] == ref)
        assert pl['brand_match'] == 'Meowtain Supply Co.'
        assert isinstance(owner, str) and owner

    # pool exhaustion on a small brand: exhaust Kopitiam's RM 200 pool exactly
    r = client.post('/api/sponsors/kopitiam/match', json={'amount_cents': 20000}, headers=h(fresh_ip()))
    assert r.status_code == 201, r.text
    assert r.json()['pool']['remaining_cents'] == 0
    r = client.post('/api/sponsors/kopitiam/match', json={'amount_cents': 1000}, headers=h(fresh_ip()))
    assert r.status_code == 409
    e = err(r)
    assert e['code'] == 'brand_pool_exhausted' and e['remaining_cents'] == 0 and e['cap_cents'] == 20000

    # Rimba still has its pool
    r = client.post('/api/sponsors/rimba/match', json={'amount_cents': 1000}, headers=h(fresh_ip()))
    assert r.status_code == 201, r.text

    # over the remaining pool -> 409 brand_pool_exceeded with the remaining amount
    remaining = r.json()['pool']['remaining_cents']
    assert 0 < remaining < 40000
    r = client.post('/api/sponsors/rimba/match', json={'amount_cents': remaining + 100},
                    headers=h(fresh_ip()))
    assert r.status_code == 409
    e = err(r)
    assert e['code'] == 'brand_pool_exceeded' and e['remaining_cents'] == remaining


def test_sponsor_match_errors_and_rate_limit(client, monkeypatch):
    from app.config import settings
    # unknown brand
    r = client.post('/api/sponsors/nope/match', json={'amount_cents': 1000}, headers=h(fresh_ip()))
    assert r.status_code == 404 and err(r)['code'] == 'brand_not_found'

    # amount validation
    for amount in (500, 50001, -100):
        r = client.post('/api/sponsors/rimba/match', json={'amount_cents': amount}, headers=h(fresh_ip()))
        assert r.status_code == 422, (amount, r.text)
        assert 'amount_cents' in err(r)['fields']

    # default amount is RM 50 when omitted
    r = client.post('/api/sponsors/rimba/match', json={}, headers=h(fresh_ip()))
    assert r.status_code == 201
    assert r.json()['match']['amount_cents'] == 5000

    # an amount over the brand's pool is refused before touching any pet
    r = client.post('/api/sponsors/meowtain/match', json={'amount_cents': 45000}, headers=h(fresh_ip()))
    assert r.status_code == 409 and err(r)['code'] == 'brand_pool_exceeded'

    # no eligible pet: shrink the monthly cap below the match amount
    monkeypatch.setattr(settings, 'cap_cents', 1000)
    r = client.post('/api/sponsors/rimba/match', json={'amount_cents': 2000}, headers=h(fresh_ip()))
    assert r.status_code == 409
    assert err(r)['code'] == 'no_eligible_pet'
    monkeypatch.undo()

    # per-IP match rate limit (10/hour); invalid amounts still count as attempts
    ip = fresh_ip()
    for _ in range(10):
        r = client.post('/api/sponsors/rimba/match', json={'amount_cents': 500}, headers=h(ip))
        assert r.status_code == 422
    r = client.post('/api/sponsors/rimba/match', json={'amount_cents': 500}, headers=h(ip))
    assert r.status_code == 429, r.text
    assert err(r)['code'] == 'rate_limited'
    assert int(r.headers['Retry-After']) > 0
    # another network is unaffected
    r = client.post('/api/sponsors/rimba/match', json={'amount_cents': 1000}, headers=h(fresh_ip()))
    assert r.status_code == 201


# --------------------------------------------------------------------------- /api/score
SCORE_KEYS = {'risk', 'risk_pct', 'band', 'band_label', 'band_range', 'band_oof_rate_pct', 'reasons', 'grouped',
              'latency_ms', 'notes', 'bundle_version', 'feature_count', 'echo', 'rescuer_listings', 'photo_used'}


def test_score_json_and_notes(client):
    r = client.post('/api/score', json={'Type': 2, 'Age': 18, 'State': 41380, 'Description': ''},
                    headers=h(fresh_ip()))
    assert r.status_code == 200, r.text
    out = r.json()
    assert SCORE_KEYS <= set(out), SCORE_KEYS - set(out)
    assert 0.0 < out['risk'] < 1.0
    assert out['risk_pct'] == round(out['risk'] * 100, 1)
    assert out['band'] in ('critical', 'high', 'watch', 'lower')
    assert out['band_label'] in ('Critical', 'High', 'Watch', 'Lower')
    assert out['band_oof_rate_pct'] in (68.6, 54.1, 34.4, 10.8)
    assert isinstance(out['reasons'], list) and len(out['reasons']) <= 6
    for reason in out['reasons']:
        assert {'text', 'contribution', 'group'} <= set(reason), reason
        assert isinstance(reason['contribution'], (int, float))
        assert reason['text']
    assert set(out['grouped']) == {'listing', 'rescuer', 'description', 'photo'}
    assert all(isinstance(v, (int, float)) for v in out['grouped'].values())
    lat = out['latency_ms']
    assert set(lat) == {'total', 'photo_embedding', 'model'}
    assert lat['total'] >= 0 and lat['model'] >= 0
    assert out['bundle_version'] == 'long-stay-v1.0'
    assert out['feature_count'] == 108
    assert out['rescuer_listings'] == 1
    assert out['photo_used'] is False
    assert out['echo']['Age'] == 18 and out['echo']['State'] == 41380 and out['echo']['Type'] == 2
    notes = ' | '.join(out['notes'])
    assert 'No photo supplied' in notes
    assert 'State not seen in the training data' in notes
    assert 'Empty description' in notes
    assert 'Unknown rescuer' in notes

    # rescuer_listings flows through to the echo and the note
    r = client.post('/api/score', json={'Type': 1, 'Age': 6, 'rescuer_listings': 42,
                                        'Description': 'Friendly dog.', 'Name': 'Rex'},
                    headers=h(fresh_ip()))
    assert r.status_code == 200, r.text
    out2 = r.json()
    assert out2['rescuer_listings'] == 42
    assert 'rescuer_listings' not in out2['echo'] and 'RescuerID' not in out2['echo']
    assert 'with 42 listings in this snapshot' in ' '.join(out2['notes'])
    assert out2['photo_used'] is False
    assert out2['echo']['Name'] == 'Rex'
    assert not any('Empty description' in n for n in out2['notes'])


def test_score_multipart_with_photo(client):
    assets = sorted(PET_ASSETS.glob('*-256.webp'))
    assert assets, 'seeded pet assets are missing'
    raw = assets[0].read_bytes()
    r = client.post(
        '/api/score',
        data={'Type': '1', 'Age': '24', 'Name': 'Photo Dog', 'Description': 'Loves long walks and belly rubs.',
              'rescuer_listings': '12', 'PhotoAmt': '3'},
        files={'photo': ('first-photo.webp', raw, 'image/webp')},
        headers=h(fresh_ip()),
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert SCORE_KEYS <= set(out)
    assert out['photo_used'] is True
    assert out['rescuer_listings'] == 12
    assert not any('No photo supplied' in n for n in out['notes'])
    assert out['latency_ms']['photo_embedding'] > 0
    # uploaded file name / bytes never leak back in the response
    assert 'photo_base64' not in out and 'first-photo' not in out['echo']

    # unseen state on the multipart path (no file part) is passed through and treated as missing
    r = client.post(
        '/api/score',
        data={'Type': '2', 'Age': '8', 'State': '41380', 'Breed1': '0', 'Description': 'Shy but sweet.'},
        files={'unused': (None, '')},
        headers=h(fresh_ip()),
    )
    assert r.status_code == 200, r.text
    out2 = r.json()
    assert out2['photo_used'] is False and out2['echo']['State'] == 41380
    assert 'State not seen' in ' '.join(out2['notes'])


def test_score_json_photo_base64(client):
    buf = io.BytesIO()
    Image.new('RGB', (96, 96), (150, 110, 70)).save(buf, format='JPEG', quality=85)
    assert is_png_or_jpeg_bytes(buf)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    r = client.post('/api/score', json={'Type': 1, 'Age': 36, 'photo_base64': b64,
                                        'Description': 'A calm older dog.'}, headers=h(fresh_ip()))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out['photo_used'] is True and out['latency_ms']['photo_embedding'] > 0
    assert b64[:24] not in r.text

    # data-URL prefix is accepted too
    r = client.post('/api/score', json={'Type': 1, 'Age': 36, 'photo_base64': f'data:image/jpeg;base64,{b64}'},
                    headers=h(fresh_ip()))
    assert r.status_code == 200 and r.json()['photo_used'] is True


def test_score_invalid_inputs(client, monkeypatch):
    ip = fresh_ip()
    cases = [
        ({'Type': 1, 'Age': 12.5}, 'Age'),
        ({'Type': 1, 'Age': 601}, 'Age'),
        ({'Type': 1, 'Age': -1}, 'Age'),
        ({'Type': 3, 'Age': 12}, 'Type'),
        ({'Type': 1}, 'Age'),  # missing required
        ({'Type': 1, 'Age': 12, 'Quantity': 0}, 'Quantity'),
        ({'Type': 1, 'Age': 12, 'Fee': -5}, 'Fee'),
        ({'Type': 1, 'Age': 12, 'VideoAmt': 101}, 'VideoAmt'),
        ({'Type': 1, 'Age': 12, 'PhotoAmt': 101}, 'PhotoAmt'),
        ({'Type': 1, 'Age': 12, 'Gender': 9}, 'Gender'),
        ({'Type': 1, 'Age': 12, 'rescuer_listings': 0}, 'rescuer_listings'),
        ({'Type': 1, 'Age': 12, 'rescuer_listings': 501}, 'rescuer_listings'),
        ({'Type': 1, 'Age': 12, 'Name': 'x' * 101}, 'Name'),
        ({'Type': 1, 'Age': 12, 'Description': 'x' * 5001}, 'Description'),
        ({'Type': 1, 'Age': 'abc'}, 'Age'),
    ]
    for payload, field in cases:
        r = client.post('/api/score', json=payload, headers=h(ip))
        assert r.status_code == 422, (payload, r.text)
        e = err(r)
        assert e['code'] == 'validation_error' and field in e['fields'], (payload, e)

    # invalid JSON body
    r = client.post('/api/score', content=b'{not json', headers={**h(ip), 'Content-Type': 'application/json'})
    assert r.status_code == 400 and err(r)['code'] == 'invalid_json'
    # non-object JSON
    r = client.post('/api/score', json=[1, 2, 3], headers=h(ip))
    assert r.status_code == 422

    # bad base64
    r = client.post('/api/score', json={'Type': 1, 'Age': 12, 'photo_base64': '!!!not-base64!!!'}, headers=h(ip))
    assert r.status_code == 400 and err(r)['code'] == 'invalid_photo'
    assert 'photo' in err(r)['fields']

    # a file that is not an image
    r = client.post('/api/score', data={'Type': '1', 'Age': '12'},
                    files={'photo': ('evil.jpg', b'this is definitely not a jpeg', 'image/jpeg')},
                    headers=h(fresh_ip()))
    assert r.status_code == 400 and err(r)['code'] == 'invalid_photo'
    assert 'photo' in err(r)['fields']

    # empty upload
    r = client.post('/api/score', data={'Type': '1', 'Age': '12'},
                    files={'photo': ('empty.webp', b'', 'image/webp')}, headers=h(fresh_ip()))
    assert r.status_code == 400 and err(r)['code'] == 'invalid_photo'

    # oversize upload (cap lowered for the test)
    from app.config import settings
    monkeypatch.setattr(settings, 'max_photo_bytes', 200)
    r = client.post('/api/score', data={'Type': '1', 'Age': '12'},
                    files={'photo': ('big.jpg', b'\xff\xd8\xff' + b'0' * 500, 'image/jpeg')},
                    headers=h(fresh_ip()))
    assert r.status_code == 413, r.text
    assert err(r)['code'] == 'photo_too_large' and 'photo' in err(r)['fields']
    monkeypatch.undo()

    # a GIF is not an accepted format even though Pillow can open it
    buf = io.BytesIO()
    Image.new('RGB', (32, 32), (10, 20, 30)).save(buf, format='GIF')
    r = client.post('/api/score', data={'Type': '1', 'Age': '12'},
                    files={'photo': ('anim.gif', buf.getvalue(), 'image/gif')}, headers=h(fresh_ip()))
    assert r.status_code == 400 and err(r)['code'] == 'invalid_photo'


def test_score_rate_limit(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, 'score_limit', 2)
    ip = fresh_ip()
    for _ in range(2):
        r = client.post('/api/score', json={'Type': 1, 'Age': 12}, headers=h(ip))
        assert r.status_code == 200
    r = client.post('/api/score', json={'Type': 1, 'Age': 12}, headers=h(ip))
    assert r.status_code == 429, r.text
    e = err(r)
    assert e['code'] == 'rate_limited'
    assert 'limit of 2 scores' in e['message']
    assert int(r.headers['Retry-After']) > 0
    # another network is still allowed
    r = client.post('/api/score', json={'Type': 1, 'Age': 12}, headers=h(fresh_ip()))
    assert r.status_code == 200


def test_score_does_not_store_listings(client, new_client):
    adm = admin_client(new_client)
    before_pledges = ledger(adm)['summary']['pledges_count']
    before_total = client.get('/api/pets', params={'limit': 1}).json()['total']
    for _ in range(2):
        r = client.post('/api/score', json={'Type': 2, 'Age': 5, 'Name': 'Ephemeral Cat',
                                            'Description': 'Should never be stored anywhere.'},
                        headers=h(fresh_ip()))
        assert r.status_code == 200
    assert client.get('/api/pets', params={'limit': 1}).json()['total'] == before_total
    assert ledger(adm)['summary']['pledges_count'] == before_pledges
    assert 'Ephemeral Cat' not in client.get('/api/pets', params={'q': 'Ephemeral', 'limit': 5}).text


# --------------------------------------------------------------------------- security / static / SPA
def test_cross_origin_post_blocked(client):
    pid = claim_pet(client)
    ip = fresh_ip()
    body = checkout_body(client, pid, ip)
    r = client.post('/api/checkout', json=body, headers={**h(ip), 'Origin': 'https://evil.example'})
    assert r.status_code == 403
    assert err(r)['code'] == 'cross_origin'

    r = client.post('/api/checkout', json=body, headers={**h(ip), 'Sec-Fetch-Site': 'cross-site'})
    assert r.status_code == 403 and err(r)['code'] == 'cross_origin'

    # same-origin Origin header (matches the request Host) is accepted
    r = client.post('/api/checkout', json=body, headers={**h(ip), 'Origin': 'http://testserver'})
    assert r.status_code == 201, r.text

    # cross-origin login is blocked too (no credentials checked)
    r = client.post('/api/auth/login', json={'email': RESCUER1[0], 'password': RESCUER1[1]},
                    headers={'Origin': 'https://evil.example'})
    assert r.status_code == 403


def test_security_headers_and_static(client):
    r = client.get('/')
    assert r.status_code == 200
    assert 'text/html' in r.headers['content-type']
    csp = r.headers['content-security-policy']
    for part in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "object-src 'none'",
                 "frame-ancestors 'none'", "base-uri 'none'", "form-action 'self'"):
        assert part in csp, part
    assert r.headers['x-content-type-options'] == 'nosniff'
    assert r.headers['x-frame-options'] == 'DENY'
    assert r.headers['referrer-policy'] == 'no-referrer'
    assert 'camera=()' in r.headers['permissions-policy']
    assert r.headers['cross-origin-opener-policy'] == 'same-origin'
    html = r.text
    assert 'type="module"' in html
    # no inline scripts or inline event handlers on the shell page (strict CSP)
    assert not re.search(r'<script(?![^>]*\bsrc=)[^>]*>', html)
    assert not re.search(r'\son[a-z]+\s*=', html, flags=re.I)

    # API responses are never cached and carry the same headers
    r = client.get('/api/health')
    assert r.headers['cache-control'] == 'no-store'
    assert r.headers['content-security-policy'] == csp

    # static asset types (WebP needs explicit registration on slim containers)
    pets = sorted(PET_ASSETS.glob('*-256.webp'))
    r = client.get(f'/assets/pets/{pets[0].name}')
    assert r.status_code == 200
    assert r.headers['content-type'] == 'image/webp'
    assert len(r.content) > 1000
    r = client.get('/static/js/app.js')
    assert r.status_code == 200 and 'javascript' in r.headers['content-type']
    r = client.get('/static/styles.css')
    assert r.status_code == 200 and 'text/css' in r.headers['content-type']
    r = client.get('/static/favicon.svg')
    assert r.status_code == 200 and 'image/svg+xml' in r.headers['content-type']
    r = client.get('/favicon.ico', follow_redirects=False)
    assert r.status_code in (301, 302, 307, 308) and '/static/favicon.svg' in r.headers['location']
    r = client.get('/static/data/breeds.json')
    assert r.status_code == 200 and len(r.json()['breeds']) > 100


def test_spa_fallback_and_api_404(client):
    # client-side routes fall back to the SPA shell
    for path in ('/pet/abc123', '/checkout/abc123', '/receipt/PL-ABC', '/rescuer', '/admin', '/sponsors',
                 '/score', '/about', '/rescuer/login', '/some/deep/unknown/route'):
        r = client.get(path)
        assert r.status_code == 200, path
        assert 'text/html' in r.headers['content-type'], path
        assert 'id="app"' in r.text, path

    # unknown API routes return JSON 404, never the HTML shell
    for method, path in (('GET', '/api/nope'), ('POST', '/api/nope'), ('GET', '/api/pets/x/y/z')):
        r = client.request(method, path)
        assert r.status_code == 404, (method, path)
        assert r.headers['content-type'].startswith('application/json')
        assert err(r)['code'] == 'not_found'

    # wrong method on a known API path -> JSON 404/405
    r = client.delete('/api/health')
    assert r.status_code in (404, 405)
    assert r.headers['content-type'].startswith('application/json')
