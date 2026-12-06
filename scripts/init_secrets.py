"""Create the private credentials file outside the repository (never overwrites an existing one).

    python scripts/init_secrets.py
Then edit the printed file and replace the placeholder values.
"""
import os
import shutil
from pathlib import Path

from papermentor.credentials import SECRETS_FILE

TEMPLATE = Path(__file__).resolve().parents[1] / ".env.example"

if SECRETS_FILE.exists():
    print(f"Already exists, left unchanged: {SECRETS_FILE}")
else:
    SECRETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(SECRETS_FILE.parent, 0o700)
    shutil.copy(TEMPLATE, SECRETS_FILE)
    print(f"Created: {SECRETS_FILE}")
os.chmod(SECRETS_FILE, 0o600)   # owner read/write only
print("Permissions set to 600. Edit the file to add your keys.")
