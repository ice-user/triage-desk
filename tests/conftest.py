import itertools
import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Never let the test run touch the real instance/tickets.db: point the store at a throwaway file
# before anything imports the app. Individual tests may override DB_PATH again.
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="triage-tests-"), "tickets.db")
for _var in ("DATABASE_URL", "DEMO_MODE", "ADMIN_EMAIL", "ADMIN_PASSWORD", "ADMIN_NAME"):
    os.environ.pop(_var, None)

PASSWORD = "test-password-1"
_counter = itertools.count(1)


@pytest.fixture(autouse=True)
def _reset_throttles():
    from api import auth
    auth._failures.clear()
    yield
    auth._failures.clear()


@pytest.fixture
def fresh_db(monkeypatch):
    """A fresh, empty database file per test (tempfile, not pytest's tmp_path, which can be locked down on Windows)."""
    folder = Path(tempfile.mkdtemp(prefix="triage-test-"))
    monkeypatch.setenv("DB_PATH", str(folder / "tickets.db"))
    yield folder / "tickets.db"
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def make_client(fresh_db):
    """make_client(role) -> a TestClient signed in as a new user with that role (client.user has the details)."""
    from fastapi.testclient import TestClient

    from api import auth
    from api.main import app

    def make(role: str = "admin", name: str | None = None) -> TestClient:
        n = next(_counter)
        email, name = f"{role}{n}@example.com", name or f"{role.title()} {n}"
        user = auth.create_user(email, name, PASSWORD, role)
        c = TestClient(app)
        r = c.post("/api/auth/login", json={"email": email, "password": PASSWORD})
        assert r.status_code == 200, r.text
        c.user = user
        return c

    return make
