"""Accounts, sessions, roles, demo mode, bootstrap and the users CLI."""
from datetime import UTC, datetime, timedelta

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient

BODY = {"subject": "VPN drops", "body": "The VPN drops every ten minutes on my laptop"}


@pytest.fixture
def anon(fresh_db):
    from api.main import app
    return TestClient(app)


def _user(role="agent", email="u@example.com", name="U"):
    from api import auth
    return auth.create_user(email, name, PASSWORD, role)


# --- passwords -------------------------------------------------------------------
def test_password_hash_roundtrip():
    from api import auth
    h = auth.hash_password("s3cret-pass")
    scheme, n, r, p, salt, digest = h.split("$")
    assert scheme == "scrypt" and (int(n), int(r), int(p)) == (16384, 8, 1) and len(bytes.fromhex(salt)) == 16
    assert auth.verify_password("s3cret-pass", h)
    assert not auth.verify_password("s3cret-pasS", h)
    assert auth.hash_password("s3cret-pass") != h  # random salt
    assert not auth.verify_password("x", None) and not auth.verify_password("x", "garbage")


def test_create_user_validation(fresh_db):
    from api import auth
    with pytest.raises(ValueError):
        auth.create_user("a@b.c", "A", "short", "agent")
    with pytest.raises(ValueError):
        auth.create_user("a@b.c", "A", PASSWORD, "boss")
    assert auth.create_user("a@b.c", "A", PASSWORD, "agent")["email"] == "a@b.c"
    assert auth.create_user("A@B.C", "A", PASSWORD, "agent") is None  # emails are case-insensitive


# --- login / logout / me -----------------------------------------------------------
def test_login_success_sets_safe_cookie(anon):
    _user(email="Asha@Example.com", name="Asha", role="agent")
    r = anon.post("/api/auth/login", json={"email": "asha@example.com", "password": PASSWORD})
    assert r.status_code == 200
    u = r.json()["user"]
    assert u["email"] == "asha@example.com" and u["name"] == "Asha" and u["role"] == "agent"
    assert "password_hash" not in u and set(u) == {"id", "email", "name", "role", "created_at"}
    cookie = r.headers["set-cookie"].lower()
    assert "td_session=" in cookie and "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
    assert anon.get("/api/auth/me").json()["user"]["email"] == "asha@example.com"


def test_cookie_is_secure_over_https(anon):
    _user()
    r = anon.post("/api/auth/login", json={"email": "u@example.com", "password": PASSWORD},
                  headers={"x-forwarded-proto": "https"})
    assert "secure" in r.headers["set-cookie"].lower()


def test_session_token_is_stored_hashed(anon):
    import hashlib

    import sqlalchemy as sa

    from api import store
    _user()
    r = anon.post("/api/auth/login", json={"email": "u@example.com", "password": PASSWORD})
    token = r.cookies["td_session"]
    with store.engine().connect() as con:
        stored = [row[0] for row in con.execute(sa.select(store.sessions.c.token_hash))]
    assert stored == [hashlib.sha256(token.encode()).hexdigest()] and token not in stored


def test_login_failures_are_401_and_identical(anon):
    _user()
    wrong_pw = anon.post("/api/auth/login", json={"email": "u@example.com", "password": "nope-nope"})
    no_user = anon.post("/api/auth/login", json={"email": "who@example.com", "password": PASSWORD})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json() == {"detail": "Wrong email or password"}
    assert anon.get("/api/auth/me").status_code == 401


def test_login_rate_limit_per_ip(anon):
    _user()
    bad = {"email": "u@example.com", "password": "wrong-pass"}
    for _ in range(10):
        assert anon.post("/api/auth/login", json=bad).status_code == 401
    assert anon.post("/api/auth/login", json=bad).status_code == 429
    # even the right password is refused while locked out, but another IP is unaffected
    assert anon.post("/api/auth/login", json={"email": "u@example.com", "password": PASSWORD}).status_code == 429
    other = anon.post("/api/auth/login", json={"email": "u@example.com", "password": PASSWORD},
                      headers={"x-forwarded-for": "203.0.113.9"})
    assert other.status_code == 200


def test_logout_clears_cookie_and_session(make_client):
    c = make_client("agent")
    token = c.cookies["td_session"]
    r = c.post("/api/auth/logout")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert "td_session" in r.headers["set-cookie"]
    assert c.get("/api/auth/me").status_code == 401
    c.cookies.set("td_session", token)  # the old token is dead server-side too
    assert c.get("/api/auth/me").status_code == 401


def test_me(make_client, anon):
    c = make_client("viewer", name="Vee")
    assert c.get("/api/auth/me").json()["user"]["name"] == "Vee"
    assert anon.get("/api/auth/me").status_code == 401


def test_session_expiry(make_client, monkeypatch):
    from api import auth
    c = make_client("agent")
    assert c.get("/api/auth/me").status_code == 200
    monkeypatch.setattr(auth, "SESSION_DAYS", 7)
    real = auth.datetime

    class Later(real):
        @classmethod
        def now(cls, tz=None):
            return real.now(tz) + timedelta(days=8)

    monkeypatch.setattr(auth, "datetime", Later)
    r = c.get("/api/auth/me")
    assert r.status_code == 401 and r.json() == {"detail": "Not signed in"}


def test_expired_session_row_is_rejected(anon):
    import hashlib

    from api import store
    user = _user()
    past = (datetime.now(UTC) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    store.create_session(hashlib.sha256(b"tok").hexdigest(), user["id"], past, past)
    anon.cookies.set("td_session", "tok")
    assert anon.get("/api/auth/me").status_code == 401


# --- demo mode -----------------------------------------------------------------------
def test_auth_config_and_demo_off(anon, monkeypatch):
    monkeypatch.delenv("DEMO_MODE", raising=False)
    assert anon.get("/api/auth/config").json() == {"demo_mode": False}
    assert anon.post("/api/auth/demo").status_code == 404


def test_demo_login_on(anon, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    assert anon.get("/api/auth/config").json() == {"demo_mode": True}
    r = anon.post("/api/auth/demo")
    assert r.status_code == 200
    assert r.json()["user"]["email"] == "demo@triage.desk" and r.json()["user"]["role"] == "agent"
    assert r.json()["user"]["name"] == "Demo agent"
    assert anon.get("/api/auth/me").json()["user"]["role"] == "agent"
    assert anon.post("/api/tickets", json=BODY).status_code == 201
    assert anon.post("/api/tickets/demo").status_code == 403  # demo visitors can't seed or delete
    again = TestClient(anon.app).post("/api/auth/demo")
    assert again.json()["user"]["id"] == r.json()["user"]["id"]  # one shared user


def test_demo_user_cannot_password_login(anon, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    anon.post("/api/auth/demo")
    for pw in ("", "demo", PASSWORD, "None"):
        r = anon.post("/api/auth/login", json={"email": "demo@triage.desk", "password": pw})
        assert r.status_code == 401


# --- access rules ----------------------------------------------------------------------
PUBLIC = ["/api/health", "/api/metrics", "/api/teams", "/api/samples", "/api/auth/config", "/", "/openapi.json"]
PROTECTED_GET = ["/api/tickets", "/api/tickets/1", "/api/stats", "/api/hard", "/api/users", "/api/auth/me"]


@pytest.mark.parametrize("path", PUBLIC)
def test_public_paths(anon, path):
    assert anon.get(path).status_code == 200


@pytest.mark.parametrize("path", PROTECTED_GET)
def test_signed_out_gets_401(anon, path):
    r = anon.get(path)
    assert r.status_code == 401 and r.json() == {"detail": "Not signed in"}


def test_signed_out_writes_get_401(anon):
    for method, path, body in [("post", "/api/tickets", BODY), ("patch", "/api/tickets/1", {"status": "resolved"}),
                               ("delete", "/api/tickets/1", None), ("post", "/api/tickets/1/ai", None),
                               ("post", "/api/tickets/1/ai/stream", None), ("post", "/api/triage", BODY),
                               ("post", "/api/triage/batch", [BODY]), ("post", "/api/agent", {"text": "VPN drops"}),
                               ("post", "/api/tickets/bulk", [BODY]), ("post", "/api/tickets/demo", None),
                               ("post", "/api/users", {"email": "a@b.c", "name": "A", "password": PASSWORD})]:
        r = getattr(anon, method)(path, **({"json": body} if body is not None else {}))
        assert r.status_code == 401, (method, path, r.status_code)


def test_viewer_is_read_only(make_client):
    admin = make_client("admin")
    t = admin.post("/api/tickets", json=BODY).json()
    v = make_client("viewer")
    assert v.get("/api/tickets").status_code == 200 and v.get(f"/api/tickets/{t['id']}").status_code == 200
    assert v.get("/api/stats").status_code == 200
    assert v.post("/api/triage", json=BODY).status_code == 200
    assert v.post("/api/triage/batch", json=[BODY]).status_code == 200
    forbidden = {"detail": "Your role can't do this"}
    for method, path, body in [("post", "/api/tickets", BODY), ("patch", f"/api/tickets/{t['id']}", {"status": "resolved"}),
                               ("delete", f"/api/tickets/{t['id']}", None), ("post", f"/api/tickets/{t['id']}/ai", None),
                               ("post", f"/api/tickets/{t['id']}/ai/stream", None),
                               ("post", "/api/agent", {"text": "VPN drops every ten minutes"}),
                               ("post", "/api/tickets/bulk", [BODY]), ("post", "/api/tickets/demo", None)]:
        r = getattr(v, method)(path, **({"json": body} if body is not None else {}))
        assert r.status_code == 403 and r.json() == forbidden, (method, path)
    assert v.get("/api/hard").status_code == 403 and v.get("/api/users").status_code == 403
    assert admin.get(f"/api/tickets/{t['id']}").json() == t  # nothing changed


def test_agent_can_work_but_not_administer(make_client):
    admin = make_client("admin")
    t = admin.post("/api/tickets", json=BODY).json()
    a = make_client("agent")
    assert a.post("/api/tickets", json=BODY).status_code == 201
    assert a.patch(f"/api/tickets/{t['id']}", json={"status": "resolved"}).status_code == 200
    assert a.get("/api/hard").status_code == 200
    assert a.post(f"/api/tickets/{t['id']}/ai").status_code == 503  # allowed, AI just isn't configured here
    assert a.delete(f"/api/tickets/{t['id']}").status_code == 403
    assert a.post("/api/tickets/bulk", json=[BODY]).status_code == 403
    assert a.post("/api/tickets/demo").status_code == 403
    assert a.get("/api/users").status_code == 403
    assert a.post("/api/users", json={"email": "n@e.co", "name": "N", "password": PASSWORD}).status_code == 403


def test_admin_can_do_everything(make_client):
    a = make_client("admin")
    t = a.post("/api/tickets", json=BODY).json()
    assert a.post("/api/tickets/bulk", json=[BODY]).status_code == 201
    assert a.post("/api/tickets/demo?n=3").status_code == 201
    assert a.delete(f"/api/tickets/{t['id']}").status_code == 200


# --- user management --------------------------------------------------------------------
def test_admin_lists_and_adds_users(make_client, anon):
    a = make_client("admin", name="Boss")
    r = a.post("/api/users", json={"email": "New@Example.com", "name": "Newbie", "password": PASSWORD, "role": "viewer"})
    assert r.status_code == 201
    assert r.json()["email"] == "new@example.com" and r.json()["role"] == "viewer" and "password_hash" not in r.json()
    assert a.post("/api/users", json={"email": "new@example.com", "name": "Dup", "password": PASSWORD}).status_code == 409
    assert a.post("/api/users", json={"email": "x@example.com", "name": "X", "password": "short"}).status_code == 422
    assert a.post("/api/users", json={"email": "x@example.com", "name": "X", "password": PASSWORD,
                                      "role": "root"}).status_code == 422
    assert {u["name"] for u in a.get("/api/users").json()} == {"Boss", "Newbie"}
    assert anon.post("/api/auth/login", json={"email": "new@example.com", "password": PASSWORD}).status_code == 200


# --- bootstrap ------------------------------------------------------------------------------
def test_admin_bootstrap_from_env(fresh_db, monkeypatch):
    from api import auth, store
    assert auth.bootstrap_admin() is None  # nothing configured
    monkeypatch.setenv("ADMIN_EMAIL", "root@example.com")
    assert auth.bootstrap_admin() is None  # password missing
    monkeypatch.setenv("ADMIN_PASSWORD", "bootstrap-pass")
    created = auth.bootstrap_admin()
    assert created["role"] == "admin" and created["email"] == "root@example.com"
    assert auth.verify_password("bootstrap-pass", store.get_user_by_email("root@example.com")["password_hash"])
    monkeypatch.setenv("ADMIN_PASSWORD", "changed-pass")
    assert auth.bootstrap_admin() is None  # existing user is left alone
    assert auth.verify_password("bootstrap-pass", store.get_user_by_email("root@example.com")["password_hash"])
    assert len(store.list_users()) == 1


def test_bootstrap_runs_on_startup(fresh_db, monkeypatch):
    from api.main import app
    monkeypatch.setenv("ADMIN_EMAIL", "boot@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "bootstrap-pass")
    with TestClient(app) as c:  # entering the client runs the startup hook
        r = c.post("/api/auth/login", json={"email": "boot@example.com", "password": "bootstrap-pass"})
        assert r.status_code == 200 and r.json()["user"]["role"] == "admin"


# --- CLI -------------------------------------------------------------------------------------
def test_cli_create_and_list(fresh_db, capsys, monkeypatch):
    from api import auth, store, users
    assert users.main(["create", "--email", "cli@example.com", "--name", "Cli User", "--role", "viewer",
                       "--password", PASSWORD]) == 0
    assert "Created viewer cli@example.com" in capsys.readouterr().out
    u = store.get_user_by_email("cli@example.com")
    assert u["role"] == "viewer" and auth.verify_password(PASSWORD, u["password_hash"])
    assert users.main(["create", "--email", "cli@example.com", "--name", "Again", "--password", PASSWORD]) == 1
    assert "already exists" in capsys.readouterr().err
    assert users.main(["create", "--email", "weak@example.com", "--name", "W", "--password", "short"]) == 1
    assert users.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "cli@example.com" in out and "Cli User" in out and "viewer" in out
    assert "weak@example.com" not in out


def test_cli_prompts_for_password(fresh_db, monkeypatch, capsys):
    from api import auth, store, users
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": PASSWORD)
    assert users.main(["create", "--email", "p@example.com", "--name", "P"]) == 0
    assert auth.verify_password(PASSWORD, store.get_user_by_email("p@example.com")["password_hash"])
    answers = iter([PASSWORD, "different-pass"])
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": next(answers))
    assert users.main(["create", "--email", "q@example.com", "--name", "Q"]) == 1
    assert store.get_user_by_email("q@example.com") is None
