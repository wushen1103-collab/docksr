from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_ROOT = REPO_ROOT / "experiments" / "exp03_verifier_reranker_baseline"


def ensure_dir(path):
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def resolve_repo_path(path_str):
    path_obj = Path(path_str)
    if path_obj.is_absolute():
        return path_obj
    return REPO_ROOT / path_str


def write_json(path, payload):
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    path_obj.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path, text):
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    path_obj.write_text(text, encoding="utf-8")


def now_utc_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_commit_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def python_version():
    return sys.version.split()[0]


def next_chat_report_path(chat_dir: Path, suffix: str) -> Path:
    ensure_dir(chat_dir)
    existing = sorted(chat_dir.glob("round_*.txt"))
    max_round = 0
    for path in existing:
        name = path.name
        parts = name.split("_", 2)
        if len(parts) < 3:
            continue
        try:
            max_round = max(max_round, int(parts[1]))
        except Exception:
            continue
    return chat_dir / f"round_{max_round + 1:03d}_{suffix}.txt"
