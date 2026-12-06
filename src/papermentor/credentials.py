"""Credentials, kept outside the repository so they can never be committed.

Lookup order: environment variables, then a private file (default ~/.config/papermentor/secrets.env,
or the path in PAPERMENTOR_SECRETS). See .env.example for the variable names.
"""
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

SECRETS_FILE = Path(os.environ.get("PAPERMENTOR_SECRETS", "~/.config/papermentor/secrets.env")).expanduser()
PLACEHOLDERS = {"", "your_openreview_email@example.com", "your_openreview_password", "your_openrouter_api_key"}


@dataclass(frozen=True)
class OpenReviewLogin:
    username: str
    password: str = field(repr=False)   # never shown in logs or tracebacks


def file_is_private(path: Path = SECRETS_FILE) -> bool:
    """True when only the owner can read the file."""
    return not (path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO))


def load_secret(name: str) -> str:
    file_values = dotenv_values(SECRETS_FILE) if SECRETS_FILE.is_file() else {}
    if file_values and not file_is_private():
        raise PermissionError(f"{SECRETS_FILE} is readable by others. Run: chmod 600 {SECRETS_FILE}")
    value = os.environ.get(name) or file_values.get(name) or ""
    if value in PLACEHOLDERS:
        raise RuntimeError(f"{name} is not set. Export it or add it to {SECRETS_FILE} (see .env.example).")
    return value


def load_openreview_login() -> OpenReviewLogin:
    return OpenReviewLogin(load_secret("OPENREVIEW_USERNAME"), load_secret("OPENREVIEW_PASSWORD"))
