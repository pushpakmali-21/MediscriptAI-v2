"""Local deployment admin CLI for user password resets and admin provisioning."""

from __future__ import annotations

import argparse
import getpass
import sys

from .auth import hash_password
from .database import get_db


def reset_user_password_cli(email: str, new_password: str) -> None:
    if len(new_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    db = get_db()
    user = db.get_user_by_email(email)
    if not user:
        raise LookupError(f"No user registered with email '{email}'.")
    new_hash = hash_password(new_password)
    db.update_user_password(str(user["id"]), new_hash)
    db.revoke_all_user_refresh_tokens(str(user["id"]))
    print(f"Password reset and active sessions revoked for user_id={user['id']}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MediScript-AI Local Admin Utility (password reset)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    reset_p = sub.add_parser("reset-password", help="Reset a local user's password")
    reset_p.add_argument("--email", required=True, help="Target user email")
    reset_p.add_argument(
        "--password",
        default="",
        help="New password (if omitted, prompts securely without echoing)",
    )

    args = parser.parse_args()
    if args.command == "reset-password":
        pw = args.password or getpass.getpass("New password (min 8 chars): ")
        try:
            reset_user_password_cli(args.email, pw)
        except (ValueError, LookupError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
