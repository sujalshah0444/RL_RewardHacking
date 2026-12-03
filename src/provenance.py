"""Compact source and package provenance for experiment sidecars."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = tuple(
    str(path.relative_to(ROOT))
    for directory in (ROOT / "src", ROOT / "experiments")
    for path in sorted(directory.glob("*.py"))
)


def experiment_provenance() -> dict[str, Any]:
    digest = hashlib.sha256()
    for relative in SOURCE_FILES:
        path = ROOT / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "git_commit": commit,
        "git_worktree_dirty": dirty,
        "source_sha256": digest.hexdigest(),
        "source_files": list(SOURCE_FILES),
    }
