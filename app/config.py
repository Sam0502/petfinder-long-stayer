"""Runtime configuration (environment variables with safe demo defaults)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / 'app' / 'static'


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _load_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` lines from a local ``.env`` file if present.

    Real environment variables always win, so container/platform settings and
    test overrides are never clobbered. This keeps ``uvicorn app.main:app``
    working out of the box after ``cp .env.example .env``.
    """
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        if line.startswith('export '):
            line = line[len('export '):].strip()
        key, _, value = line.partition('=')
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / '.env')


class Settings:
    """Read at import. Tests set env vars before importing app.main."""

    def __init__(self, env: dict | None = None):
        env = os.environ if env is None else env
        get = env.get
        self.root = ROOT
        self.bundle_dir = Path(get('MODEL_BUNDLE_DIR') or (ROOT / 'model_bundle'))
        self.data_dir = Path(get('DATA_DIR') or (ROOT / 'runtime'))
        self.db_path = self.data_dir / 'app.db'
        self.port = _int('PORT', 7860)
        self.secret_key = get('SECRET_KEY') or secrets.token_hex(32)
        self.rate_salt = get('RATE_SALT') or secrets.token_hex(16)
        self.trust_proxy = get('TRUST_PROXY', '0') in ('1', 'true', 'True')
        self.cookie_name = 'sl_session'
        self.session_hours = 12
        self.demo_rescuer_password = get('DEMO_RESCUER_PASSWORD') or 'demo-rescuer'
        self.demo_admin_password = get('DEMO_ADMIN_PASSWORD') or 'demo-admin'
        self.admin_email = 'admin@demo.local'

        # Business constants (documented on /about).
        self.cap_cents = 50_000            # RM 500 per pet per calendar month
        self.min_amount_cents = 1_000      # RM 10
        self.max_amount_cents = 50_000     # RM 500
        self.large_pledge_cents = 40_000   # > RM 400 opens a review flag
        self.one_time_tiers = [1_000, 2_500, 5_000]
        self.monthly_tiers = [1_000, 2_500]
        self.max_message_len = 280
        self.max_photo_bytes = 8 * 1024 * 1024
        self.max_description_len = 5_000

        # Rate limits / windows (seconds).
        self.score_limit = _int('SCORE_LIMIT', 20)
        self.score_window = _int('SCORE_WINDOW', 600)
        self.checkout_hourly = _int('CHECKOUT_HOURLY', 10)
        self.checkout_daily = _int('CHECKOUT_DAILY', 30)
        self.email_hourly = _int('EMAIL_HOURLY', 5)
        self.decline_limit = _int('DECLINE_LIMIT', 3)
        self.decline_window = _int('DECLINE_WINDOW', 600)
        self.sponsor_limit = _int('SPONSOR_LIMIT', 10)
        self.sponsor_window = _int('SPONSOR_WINDOW', 3600)
        self.login_limit = _int('LOGIN_LIMIT', 20)
        self.login_window = _int('LOGIN_WINDOW', 600)

        # Submission links shown on /about (fill at M7).
        self.notebook_url = get('NOTEBOOK_URL') or ''
        self.repo_url = get('REPO_URL') or ''
        self.video_url = get('VIDEO_URL') or ''

        # Mock sponsor brands: invented names, no real logos.
        self.brands = [
            {
                'id': 'meowtain',
                'name': 'Meowtain Supply Co.',
                'kind': 'Neighbourhood pet shop (mock)',
                'pool_cap_cents': 30_000,
                'rule': 'Matches RM 1 for RM 1, up to RM 300 a month',
                'blurb': 'A fictional pet-supply shop that tops up sponsorships on the riskiest listings.',
                'monogram': 'M',
                'tone': 'moss',
            },
            {
                'id': 'kopitiam',
                'name': 'PawPrint Kopitiam',
                'kind': 'Community café (mock)',
                'pool_cap_cents': 20_000,
                'rule': 'Matches RM 1 for RM 1, up to RM 200 a month',
                'blurb': 'A fictional neighbourhood café putting its monthly giving jar behind long-stayers.',
                'monogram': 'P',
                'tone': 'clay',
            },
            {
                'id': 'rimba',
                'name': 'Rimba Pet Goods',
                'kind': 'Online pet goods (mock)',
                'pool_cap_cents': 40_000,
                'rule': 'Matches RM 1 for RM 1, up to RM 400 a month',
                'blurb': 'A fictional online retailer funding a matching pool for rescuer-verified pets.',
                'monogram': 'R',
                'tone': 'forest',
            },
        ]


settings = Settings()
