from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USERS_PATH = ROOT / "config" / "users.json"


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def load_users() -> list[dict]:
    if not USERS_PATH.exists():
        return []

    with USERS_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    return list(payload.get("users", []))


def examiner_names() -> list[str]:
    return [
        user.get("name", "")
        for user in load_users()
        if user.get("name")
    ]


def verify_login(name: str, password: str) -> bool:
    supplied = _hash_password(password)

    for user in load_users():
        if (
            user.get("name") == name
            and user.get("password_hash") == supplied
        ):
            return True

    return False
