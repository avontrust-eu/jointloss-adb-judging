"""Check byte integrity of files listed in the public release manifest."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "SHA256SUMS.json").read_text())
    failures = []
    for name, expected in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(name)
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(name)
    if failures:
        print("FAIL: " + ", ".join(failures))
        return 1
    print(f"PASS: {len(manifest)} public files match SHA-256 manifest (manifest excludes itself).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
