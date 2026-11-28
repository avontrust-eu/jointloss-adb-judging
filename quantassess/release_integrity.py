"""Streaming SHA-256 verification of pinned repository-relative files."""
import hashlib
from pathlib import Path


def verify_manifest(root, entries):
    root = Path(root).resolve()
    mismatches = []
    for name, expected in entries.items():
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            mismatches.append(name)
            continue
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            mismatches.append(name)
    return {"checked": len(entries), "mismatches": mismatches, "pass": not mismatches}
