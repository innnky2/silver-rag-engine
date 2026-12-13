"""envcfg.py: load ours-engine/.env and expose typed getters.

Real environment variables always win over the file, so a one-off override
still works: `set MODEL=other.gguf && python tools/compare_llama.py`.
Paths are resolved against the repo root, so scripts run from any directory.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"


def load(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


load()


def get(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


def resolve(value: str) -> str:
    value = os.path.expanduser(value)
    if os.path.isabs(value):
        return value
    return str(ROOT / value)


def path(key: str, default: str | None = None) -> str:
    value = get(key, default)
    if value is None:
        raise KeyError(f"{key} is not set and has no default (add it to .env)")
    return resolve(value)


def get_int(key: str, default: int) -> int:
    return int(get(key, str(default)))


def get_float(key: str, default: float) -> float:
    return float(get(key, str(default)))


def text(key: str, default: str | None = None) -> str:
    return Path(path(key, default)).read_text(encoding="utf-8")
