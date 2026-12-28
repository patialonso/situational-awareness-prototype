#!/usr/bin/env python3
"""Restore the original 58 recordings from the supplied course archive, locally."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "docs/recording-checksums.json").read_text())

def restore(archive):
    with zipfile.ZipFile(archive) as outer:
        nested = [n for n in outer.namelist() if n.rsplit("/", 1)[-1] == "Digital Prototype.zip"]
        if len(nested) > 1:
            raise ValueError("Multiple Digital Prototype.zip files found")
        if nested:
            with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as inner:
                return extract(inner)
        return extract(outer)

def extract(z):
    names = set(z.namelist())
    verified = {}
    for rel, digest in EXPECTED.items():
        candidates = [n for n in names if n == rel or n.endswith("/" + rel)]
        candidates = [n for n in candidates if "__MACOSX" not in n.split("/")]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one copy of {rel}; found {len(candidates)}")
        data = z.read(candidates[0])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Recording differs from final submitted prototype: {rel}")
        verified[rel] = data
    for rel, data in verified.items():
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite a modified recording: {out}")
    for rel, data in verified.items():
        (ROOT / rel).write_bytes(data)
    print(f"Restored {len(verified)} verified WAV recordings. These are gitignored.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original group-drive ZIP or Digital Prototype.zip")
    restore(parser.parse_args().archive)
