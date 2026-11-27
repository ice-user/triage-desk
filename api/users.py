"""Manage accounts from the command line.

    python -m api.users create --email asha@corp.example --name "Asha" --role agent   # asks for a password
    python -m api.users list

Uses the same database as the app (DATABASE_URL, or DB_PATH / instance/tickets.db).
"""
from __future__ import annotations

import argparse
import getpass
import sys

from api import auth, store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m api.users", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="create a user")
    c.add_argument("--email", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--role", choices=store.ROLES, default="agent")
    c.add_argument("--password", help="omit to be prompted (recommended)")
    sub.add_parser("list", help="list users")
    args = parser.parse_args(argv)

    if args.cmd == "list":
        for u in store.list_users():
            print(f"{u['id']:>3}  {u['role']:<7} {u['email']:<32} {u['name']}")
        return 0

    password = args.password
    if password is None:
        password = getpass.getpass("Password: ")
        if getpass.getpass("Repeat password: ") != password:
            print("Passwords don't match", file=sys.stderr)
            return 1
    try:
        user = auth.create_user(args.email, args.name, password, args.role)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if user is None:
        print(f"Error: {args.email} already exists", file=sys.stderr)
        return 1
    print(f"Created {user['role']} {user['email']} (id {user['id']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
