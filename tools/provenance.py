"""Resolve which version of the artifact produced a result.

A result file that names the wrong commit is worse than one that names none:
exp92 carried a hard-coded `7939874` and reported it no matter what was run.

Three sources, in order. `RELEASE.json` is written when a release is cut and
survives into the Zenodo tarball, which carries no `.git`. `git rev-parse` covers
a working clone. Neither is a reason to fail a run, so the last resort is a
string that reads as one.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "RELEASE.json"


def artifact_version() -> dict:
    """{'commit': ..., 'version': ..., 'source': ...} -- never raises."""
    if MANIFEST.is_file():
        try:
            m = json.loads(MANIFEST.read_text())
            return {"commit": m.get("commit", "unknown"),
                    "version": m.get("version", "unknown"),
                    "source": "RELEASE.json"}
        except (OSError, json.JSONDecodeError):
            pass
    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
        return {"commit": head, "version": "working-tree", "source": "git"}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "version": "unknown",
                "source": "no RELEASE.json and no git checkout"}
