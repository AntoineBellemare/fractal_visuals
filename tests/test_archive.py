"""Freeze, verify and unpack round trip of a stimulus set."""
import json
import zipfile

from fractalism.stimuli import archive


def test_freeze_verify_roundtrip(tmp_path):
    root = tmp_path / "myset"
    (root / "images").mkdir(parents=True)
    (root / "images" / "a.png").write_bytes(b"one")
    (root / "images" / "b.png").write_bytes(b"two")
    (root / "manifest.csv").write_text("stim_id\na\nb\n")
    zips, n = archive.freeze_set(root, tmp_path / "out")
    (zip_path, digest), = zips
    assert n == 3 and digest == archive.sha256(zip_path)
    assert archive.verify_set(root) == []
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp_path / "unpacked")
    assert archive.verify_set(tmp_path / "unpacked" / "myset") == []
    (root / "images" / "a.png").write_bytes(b"changed")
    assert archive.verify_set(root) == ["images/a.png"]


def test_registry_lists_the_frozen_sets():
    reg = json.loads(archive.REGISTRY.read_text(encoding="utf-8"))
    assert {"pareidolia", "pareidolia_rock"} <= set(reg)
    for entry in reg.values():
        assert all(len(part["sha256"]) == 64 for part in entry["files"])


def test_split_archives_cover_every_file(tmp_path):
    root = tmp_path / "big"
    root.mkdir()
    for i in range(6):
        (root / f"{i}.png").write_bytes(bytes([i]) * 1000)
    zips, n = archive.freeze_set(root, tmp_path / "out", max_bytes=2500)
    assert n == 6 and len(zips) == 3
    names = [m for z, _ in zips for m in zipfile.ZipFile(z).namelist()]
    assert sorted(names) == sorted([f"big/{i}.png" for i in range(6)] + ["big/checksums.csv"])
