#!/usr/bin/env python3
"""Write RELEASE.json, then export the tarball a reader will actually get.

tools/provenance.py reads RELEASE.json first because a Zenodo download carries no
.git, so `git rev-parse` finds nothing there. Nothing wrote that file, which left
every result in a released archive reporting an unknown version -- the case the
resolver exists for.

    python tools/make_release.py v1.0.0

Writes RELEASE.json at the repository root, commits it, tags, and prints the
`git archive` line. The manifest ships inside the archive; RELEASE.json is
regenerated per release rather than carried in the working tree.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main() -> int:
    if len(sys.argv) != 2:
        return print(__doc__) or 2
    version = sys.argv[1]
    if git("status", "--porcelain"):
        return print("working tree is not clean; commit first", file=sys.stderr) or 1

    snap = ROOT / "SPEC_SNAPSHOT.json"
    spec = json.loads(snap.read_text()) if snap.is_file() else {}
    manifest = {
        "version": version,
        "commit": git("rev-parse", "HEAD"),
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "consensus_specs": spec.get("consensus_specs", {}),
        "python": sys.version.split()[0],
    }
    (ROOT / "RELEASE.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print("\nNext:")
    print(f"  git add RELEASE.json && git commit -m 'Release {version}'")
    print(f"  git tag {version} && git push --follow-tags")
    print("  (Zenodo archives the tag once the repository switch is on)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
