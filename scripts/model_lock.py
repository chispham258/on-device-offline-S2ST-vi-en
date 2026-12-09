#!/usr/bin/env python3
"""sha256 lock for the model files rsync'd to an edge device (Pi 5 kit).

    .venv/bin/python scripts/model_lock.py write    # Mac: hash into the lock
    .venv/bin/python scripts/model_lock.py verify   # device: exit 1 on mismatch

Hugging Face models are not hashed here: they download on the device, and the
lock pins the commit the D80 run used. `verify` fails when the cached `main`
resolves to another commit, so a moved hub branch cannot silently change the
checkpoint under a latency comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

LOCK = Path("deploy/pi5/models.lock.json")
FILES = [
    Path("models/envit5-ct2-float32"),
    Path("models/envit5-ct2-int8"),
    Path("models/wav2vec2-vi-lm/vi_lm_4grams.bin"),
]
HF_PINS = {
    "nguyenvulebinh/wav2vec2-base-vietnamese-250h": (
        "69e9000591623e5a4fc2f502407860bcdc0de0b2"
    ),
    "VietAI/envit5-translation": "840bc88104d5a4277af740eaedb024df8c3093e7",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def file_entry(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def verify(entries: list[dict], root: Path) -> list[str]:
    errors = []
    for entry in entries:
        path = root / entry["path"]
        if not path.is_file():
            errors.append(f"{entry['path']}: missing")
        elif path.stat().st_size != entry["bytes"]:
            errors.append(
                f"{entry['path']}: size {path.stat().st_size} != {entry['bytes']}"
            )
        elif _sha256(path) != entry["sha256"]:
            errors.append(f"{entry['path']}: sha256 mismatch")
    return errors


def check_hf_revisions(pins: dict[str, str]) -> list[str]:
    from huggingface_hub import snapshot_download

    errors = []
    for repo, commit in pins.items():
        try:
            got = Path(snapshot_download(repo, local_files_only=True)).name
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            errors.append(f"{repo}: not cached ({type(exc).__name__})")
            continue
        if got != commit:
            errors.append(f"{repo}: cached main is {got}, pinned {commit}")
    return errors


def _expand(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        out += sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["write", "verify"])
    args = parser.parse_args()

    if args.action == "write":
        lock = {"files": [file_entry(p) for p in _expand(FILES)], "hf": HF_PINS}
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps(lock, indent=1) + "\n")
        print(f"wrote {LOCK}: {len(lock['files'])} files")
        return 0

    lock = json.loads(LOCK.read_text())
    errors = verify(lock["files"], Path(".")) + check_hf_revisions(lock["hf"])
    for e in errors:
        print(f"FAIL {e}", file=sys.stderr)
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
