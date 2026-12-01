"""Housekeeping for the scratch files this app leaves behind.

Every dropped photo and every "Hear this voice" preview is stored under
``.ltx25/uploads`` and ``.ltx25/tts``, so the directories grow without bound.
`prune()` removes old, unreferenced files - and *only* files inside those roots,
never anything a finished render still points at (the gallery shows those).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config

KEEP_DEFAULT = 24          # newest files per directory are always kept
OLDER_DAYS_DEFAULT = 7     # ...older than this, past the keep window
LOG_KEEP = 10              # engine log files


@dataclass
class Plan:
    remove: list[Path] = field(default_factory=list)
    kept_referenced: list[Path] = field(default_factory=list)
    bytes: int = 0

    @property
    def mib(self) -> float:
        return self.bytes / 1048576.0

    def describe(self) -> str:
        if not self.remove and not self.kept_referenced:
            return "nothing to remove"
        return (f"would remove {len(self.remove)} file(s), {self.mib:.1f} MiB"
                + (f"; keeping {len(self.kept_referenced)} still referenced by a render"
                   if self.kept_referenced else ""))


def roots() -> list[Path]:
    base = config.tmp_dir()
    return [base / "uploads", base / "tts"]


def referenced() -> set[Path]:
    """Files that finished renders point at, so the gallery keeps working."""
    out: set[Path] = set()
    d = config.output_dir()
    if not d.is_dir():
        return out
    for side in d.glob("*.json"):
        try:
            spec = (json.loads(side.read_text()) or {}).get("spec", {}) or {}
        except Exception:
            continue
        for key in ("image", "last_frame", "audio_source"):
            v = spec.get(key)
            if v:
                try:
                    out.add(Path(str(v)).expanduser().resolve())
                except Exception:
                    continue
    return out


def _inside(root: Path, p: Path) -> bool:
    """True only for a real regular file inside `root` (no symlink escape)."""
    try:
        if p.is_symlink():
            return False
        p.resolve().relative_to(root.resolve())
        return p.is_file()
    except (ValueError, OSError):
        return False


def plan(keep: int = KEEP_DEFAULT, older_days: float = OLDER_DAYS_DEFAULT,
         include_logs: bool = True) -> Plan:
    pl = Plan()
    ref = referenced()
    cutoff = time.time() - max(0.0, older_days) * 86400
    targets = list(roots())
    if include_logs:
        targets.append(config.log_dir())
    for root in targets:
        if not root.is_dir():
            continue
        is_log = root == config.log_dir()
        files = [p for p in sorted(root.iterdir()) if _inside(root, p)]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        limit = max(0, keep) if not is_log else max(1, LOG_KEEP)
        for age, p in enumerate(files):
            if age < limit:
                continue                      # newest N always stay
            if p.resolve() in ref:
                pl.kept_referenced.append(p)  # a render still points at it
                continue
            if is_log or p.stat().st_mtime < cutoff:
                try:
                    pl.bytes += p.stat().st_size
                except OSError:
                    continue
                pl.remove.append(p)
    return pl


def prune(keep: int = KEEP_DEFAULT, older_days: float = OLDER_DAYS_DEFAULT,
          dry_run: bool = False, include_logs: bool = True) -> Plan:
    """Delete old unreferenced scratch files. Returns what was (or would be) removed."""
    pl = plan(keep=keep, older_days=older_days, include_logs=include_logs)
    if dry_run:
        return pl
    gone: list[Path] = []
    for p in pl.remove:
        try:
            if _inside(p.parent, p):
                p.unlink()
                gone.append(p)
        except OSError:
            pass
    pl.remove = gone
    return pl


def auto_prune() -> Plan:
    """Quiet, conservative sweep run when the app starts."""
    try:
        return prune(keep=KEEP_DEFAULT, older_days=OLDER_DAYS_DEFAULT)
    except Exception:
        return Plan()
