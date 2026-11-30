"""Per-run structured logs (PRD §12.1): logs/push_runs/<YYYYmmdd_HHMMSS>_<run_id>/."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if hasattr(o, "to_json"):
        return o.to_json()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def dumps(obj, **kw) -> str:
    return json.dumps(obj, default=_default, ensure_ascii=False, **kw)


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def env_info(extra: dict | None = None) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=3).stdout.strip()
        except Exception:
            return None
    d = {"os": platform.platform(), "arch": platform.machine(), "python": sys.version.split()[0],
         "git_commit": git("rev-parse", "HEAD") or None,
         "scene_layout": "assets/scene_layout_1112.yaml",
         "scene_layout_sha256": file_sha256(ROOT / "assets" / "scene_layout_1112.yaml"),
         "push_segment_cfg_sha256": file_sha256(ROOT / "execution" / "push_segment_cfg.yaml"),
         "isaac_sim": os.environ.get("ISAAC_SIM_VERSION"), "cosmos_env": os.environ.get("COSMOS_ENV")}
    d.update(extra or {})
    return d


class RunLogger:
    """Writes JSON / JSONL files for one request (Command) or one run (Run mode)."""

    def __init__(self, root: str | os.PathLike | None, run_id: str, enabled: bool = True, echo=None):
        self.run_id = run_id
        self.enabled = enabled and root is not None
        self.echo = echo
        self.t0 = time.monotonic()
        self.dir = None
        if self.enabled:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.dir = Path(root) / f"{stamp}_{run_id}"
            (self.dir / "plans").mkdir(parents=True, exist_ok=True)
        self.events = []

    def write_json(self, name: str, obj):
        if self.enabled:
            p = self.dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(dumps(obj, indent=2))

    def append(self, name: str, obj):
        rec = {"t": round(time.monotonic() - self.t0, 3), **obj} if isinstance(obj, dict) else obj
        if self.enabled:
            with open(self.dir / name, "a") as f:
                f.write(dumps(rec) + "\n")
        return rec

    def event(self, kind: str, data: dict | None = None):
        rec = self.append("events.jsonl", {"kind": kind, **(data or {})})
        self.events.append(rec)
        if self.echo:
            self.echo(kind, data or {})
        return rec

    def step(self, rec: dict):
        return self.append("steps.jsonl", rec)
