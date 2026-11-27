"""Accounts, sessions and role checks.

Passwords are hashed with scrypt (standard library). A session is a random token kept in an HttpOnly
cookie; only its sha256 is stored. Roles: viewer < agent < admin.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import cast

from fastapi import Depends, HTTPException, Request, Response

from api import store

COOKIE = "td_session"
SESSION_DAYS = int(os.getenv("SESSION_DAYS", "7"))
LOGIN_FAIL_LIMIT = 10
LOGIN_WINDOW_SECONDS = 15 * 60
MIN_PASSWORD = 8
DEMO_EMAIL = "demo@triage.desk"
DEMO_NAME = "Demo agent"
RANK = {"viewer": 0, "agent": 1, "admin": 2}

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1


# --- passwords ----------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(digest)
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


DUMMY_HASH = hash_password("not-a-real-password")  # keeps unknown-email logins as slow as real ones


# --- users -----------------------------------------------------------------------
def public_user(u: dict) -> dict:
    return {"id": u["id"], "email": u["email"], "name": u["name"], "role": u["role"], "created_at": u["created_at"]}


def create_user(email: str, name: str, password: str, role: str) -> dict | None:
    """Create a user with a password. None if the email exists; ValueError for bad input."""
    if role not in store.ROLES:
        raise ValueError(f"role must be one of: {', '.join(store.ROLES)}")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"password must be at least {MIN_PASSWORD} characters")
    if "@" not in email or not name.strip():
        raise ValueError("email and name are required")
    return store.create_user(email, name, role, hash_password(password))


def bootstrap_admin() -> dict | None:
    """Create the admin from ADMIN_EMAIL / ADMIN_PASSWORD when that user doesn't exist yet."""
    email, password = os.getenv("ADMIN_EMAIL", "").strip(), os.getenv("ADMIN_PASSWORD", "")
    if not email or not password:
        return None
    if store.get_user_by_email(email):
        return None
    return create_user(email, os.getenv("ADMIN_NAME", "Admin"), password, "admin")


def demo_mode() -> bool:
    return os.getenv("DEMO_MODE", "").strip().lower() in {"1", "true", "yes", "on"}


def demo_user() -> dict:
    user = store.get_user_by_email(DEMO_EMAIL) or store.create_user(DEMO_EMAIL, DEMO_NAME, "agent", None) \
        or store.get_user_by_email(DEMO_EMAIL)
    return cast(dict, user)


# --- sessions -------------------------------------------------------------------------
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def start_session(response: Response, request: Request, user: dict) -> None:
    token = secrets.token_urlsafe(32)
    now = datetime.now(UTC)
    store.create_session(_hash_token(token), user["id"], _iso(now), _iso(now + timedelta(days=SESSION_DAYS)))
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
    response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=secure, path="/")


def end_session(response: Response, request: Request) -> None:
    token = request.cookies.get(COOKIE)
    if token:
        store.delete_session(_hash_token(token))
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="lax")


def user_from_request(request: Request) -> dict | None:
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    return store.user_for_session(_hash_token(token), _iso(datetime.now(UTC)))


# --- login throttle ---------------------------------------------------------------------
_failures: dict[str, deque] = defaultdict(deque)


def client_ip(request: Request) -> str:
    return request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()


def check_login_allowed(request: Request) -> None:
    q, now = _failures[client_ip(request)], time.time()
    while q and now - q[0] > LOGIN_WINDOW_SECONDS:
        q.popleft()
    if len(q) >= LOGIN_FAIL_LIMIT:
        raise HTTPException(429, "Too many failed sign-in attempts. Try again in a few minutes.")


def record_login_failure(request: Request) -> None:
    _failures[client_ip(request)].append(time.time())


# --- dependencies ------------------------------------------------------------------------
def current_user(request: Request) -> dict:
    user = user_from_request(request)
    if user is None:
        raise HTTPException(401, "Not signed in")
    return user


def require_role(minimum: str):
    """Dependency factory: require_role("agent") lets agents and admins in, "admin" only admins."""
    need = RANK[minimum]

    def dep(user: dict = Depends(current_user)) -> dict:
        if RANK.get(user["role"], -1) < need:
            raise HTTPException(403, "Your role can't do this")
        return user

    return dep
