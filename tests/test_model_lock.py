"""Rsync'd model files are verified byte-for-byte before an on-device run."""

from pathlib import Path

from scripts import model_lock


def _lock(tmp_path: Path) -> list[dict]:
    (tmp_path / "m").mkdir()
    (tmp_path / "m/a.bin").write_bytes(b"abcdef")
    entry = model_lock.file_entry(tmp_path / "m/a.bin")
    entry["path"] = "m/a.bin"
    return [entry]


def test_verify_ok(tmp_path: Path) -> None:
    assert model_lock.verify(_lock(tmp_path), tmp_path) == []


def test_verify_missing_file(tmp_path: Path) -> None:
    entries = _lock(tmp_path)
    (tmp_path / "m/a.bin").unlink()
    errors = model_lock.verify(entries, tmp_path)
    assert len(errors) == 1 and "missing" in errors[0]


def test_verify_size_mismatch(tmp_path: Path) -> None:
    entries = _lock(tmp_path)
    (tmp_path / "m/a.bin").write_bytes(b"abc")
    errors = model_lock.verify(entries, tmp_path)
    assert len(errors) == 1 and "size" in errors[0]


def test_verify_hash_mismatch(tmp_path: Path) -> None:
    entries = _lock(tmp_path)
    (tmp_path / "m/a.bin").write_bytes(b"abcdeX")
    errors = model_lock.verify(entries, tmp_path)
    assert len(errors) == 1 and "sha256" in errors[0]
