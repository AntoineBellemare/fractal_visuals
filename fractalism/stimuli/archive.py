"""Freeze a stimulus set for an archive such as Zenodo, and fetch it back.

``freeze_set`` writes ``checksums.csv`` (path, sha256, bytes) next to the set's
manifest and packs the folder into one zip, or into several parts under a size limit.
``fetch_set`` downloads the parts of the record listed in a registry file,
verifies them and unpacks them.
Standard library only.

    python -m fractalism.stimuli.archive freeze datasets/pareidolia --out build/
    python -m fractalism.stimuli.archive fetch pareidolia
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[2] / "datasets" / "archives.json"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def freeze_set(root, out_dir, name=None, patterns=("*.png", "*.csv", "*.md", "*.txt"),
               max_bytes=None):
    """Write checksums.csv into ``root`` and zip the set.

    With ``max_bytes`` the set is split into ``<name>.partNN.zip`` files that each stay
    under that size. Returns a list of ``(zip_path, zip_sha256)`` and the file count.
    """
    root = Path(root)
    name = name or root.name
    files = sorted({p for pat in patterns for p in root.rglob(pat) if p.name != "checksums.csv"})
    rows = [(p.relative_to(root).as_posix(), sha256(p), p.stat().st_size) for p in files]
    with open(root / "checksums.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "sha256", "bytes"])
        w.writerows(rows)
    groups, size = [[root / "checksums.csv"]], 0
    for p in files:
        n = p.stat().st_size
        if max_bytes and size + n > max_bytes and len(groups[-1]) > 1:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += n
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = []
    for i, group in enumerate(groups, 1):
        suffix = f".part{i:02d}" if len(groups) > 1 else ""
        zip_path = out_dir / f"{name}{suffix}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in group:
                z.write(p, f"{name}/{p.relative_to(root).as_posix()}")
        zips.append((zip_path, sha256(zip_path)))
    return zips, len(rows)


def verify_set(root):
    """Return the paths in checksums.csv that are missing or differ on disk."""
    root = Path(root)
    bad = []
    with open(root / "checksums.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = root / row["path"]
            if not p.exists() or sha256(p) != row["sha256"]:
                bad.append(row["path"])
    return bad


def fetch_set(name, dest=None, registry=REGISTRY):
    """Download, verify and unpack the set ``name`` listed in the registry file.

    The archive unpacks into a folder named after its zip, which is then moved to
    ``dest/<folder>`` as given by the registry entry.
    """
    entry = json.loads(Path(registry).read_text(encoding="utf-8"))[name]
    if not entry.get("record"):
        raise RuntimeError(f"set '{name}' has no published record yet (DOI pending)")
    dest = Path(dest) if dest else Path(registry).parent
    dest.mkdir(parents=True, exist_ok=True)
    for part in entry["files"]:
        zip_path = dest / part["file"]
        urllib.request.urlretrieve(f"{entry['record']}/files/{part['file']}?download=1", zip_path)
        if sha256(zip_path) != part["sha256"]:
            raise RuntimeError(f"checksum mismatch for {zip_path}")
        with zipfile.ZipFile(zip_path) as z:
            for member in z.namelist():
                target = dest / entry["folder"] / member.split("/", 1)[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
        zip_path.unlink()
    bad = verify_set(dest / entry["folder"])
    if bad:
        raise RuntimeError(f"{len(bad)} files failed verification, first: {bad[0]}")
    return dest / entry["folder"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fz = sub.add_parser("freeze"); fz.add_argument("root"); fz.add_argument("--out", default="build"); fz.add_argument("--name"); fz.add_argument("--max-mb", type=float)
    ft = sub.add_parser("fetch"); ft.add_argument("name"); ft.add_argument("--dest")
    vf = sub.add_parser("verify"); vf.add_argument("root")
    a = ap.parse_args()
    if a.cmd == "freeze":
        zips, n = freeze_set(a.root, a.out, a.name, max_bytes=int(a.max_mb * 1e6) if a.max_mb else None)
        print(f"files={n}")
        print(json.dumps([dict(file=z.name, sha256=h) for z, h in zips], indent=2))
    elif a.cmd == "fetch":
        print(fetch_set(a.name, a.dest))
    else:
        bad = verify_set(a.root)
        print("ok" if not bad else f"{len(bad)} bad files: {bad[:5]}")


if __name__ == "__main__":
    main()
