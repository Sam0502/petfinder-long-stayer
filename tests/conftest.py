"""Pytest fixtures for the API tests.

Environment is configured *before* ``app.main`` is imported because settings are
read at import time. A throwaway DATA_DIR keeps the seeded demo database out of
the repository's runtime folder.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP_DATA = tempfile.mkdtemp(prefix='pf_api_tests_')
os.environ['DATA_DIR'] = _TMP_DATA
os.environ['SECRET_KEY'] = 'pytest-secret-key-not-for-production-0123456789'
os.environ['RATE_SALT'] = 'pytest-rate-salt'
os.environ['TRUST_PROXY'] = '1'
os.environ['DEMO_RESCUER_PASSWORD'] = 'demo-rescuer'
os.environ['DEMO_ADMIN_PASSWORD'] = 'demo-admin'
os.environ.pop('NOTEBOOK_URL', None)
os.environ.pop('REPO_URL', None)
os.environ.pop('VIDEO_URL', None)


@pytest.fixture(scope='session')
def app_module():
    from app import main
    return main


@pytest.fixture(scope='session')
def client(app_module):
    from starlette.testclient import TestClient
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture()
def new_client(app_module):
    """Factory for extra clients with independent cookie jars (separate sessions)."""
    from starlette.testclient import TestClient
    created = []

    def _make():
        c = TestClient(app_module.app, raise_server_exceptions=False)
        created.append(c)
        return c

    yield _make
    for c in created:
        c.close()


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP_DATA, ignore_errors=True)
