"""Record checksums and commit identity for compact final deliverables."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md", "TODO.md", "FINAL_PROJECT_PLAN.md", "EXPERIMENT_LOG.md",
    "PROFESSOR_FEEDBACK_RESPONSE.md",
    "reports/final_report.docx", "reports/final_report.pdf",
    "reports/final_presentation.pptx", "reports/final_presentation.md",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True)
    files = {}
    for relative in FILES:
        path = ROOT / relative
        if path.exists():
            files[relative] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_at_manifest_generation": git.stdout.strip(),
        "note": "The recorded commit anchors the submitted repository. Historical corrected experiment runs preceding the commit used an uncommitted working tree based on the audit commit; their old sidecars do not contain a complete source-tree digest.",
        "files": files,
    }
    out = ROOT / "analysis/final_artifact_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out.relative_to(ROOT)} for {len(files)} artifacts.")


if __name__ == "__main__":
    main()
