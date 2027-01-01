# SPDX-License-Identifier: Apache-2.0
"""Scan staged files for absolute source paths without echoing private strings."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Look for a drive and a directory, or common absolute home-directory prefixes.
PATH = re.compile(rb"(?:[a-zA-Z]:(?:/|\\+)[a-zA-Z0-9._ -]+[\\/]|/(?:home|Users)/[^/ \x00]+/)")


def offsets(raw):
    for match in PATH.finditer(raw):
        yield "ascii", match.start()
    # PE resources need not start on an even file offset.
    for parity in (0, 1):
        for match in PATH.finditer(raw[parity::2]):
            pos = parity + 2 * match.start()
            high = raw[pos+1:parity+2*match.end():2]
            if high and not any(high):
                yield "utf-16le", pos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked", action="store_true", help="include all tracked project files")
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()
    files = set()
    if args.tracked:
        names = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
        files.update(ROOT / name.decode() for name in names.split(b"\0") if name)
    for path in args.paths:
        if path.is_dir():
            files.update(p for p in path.rglob("*") if p.is_file())
        else:
            files.add(path)
    if not files:
        parser.error("select the source tree or staged files")
    failed = False
    for path in sorted(files):
        raw = path.read_bytes()
        hits = list(offsets(raw))
        failed |= bool(hits)
        print(json.dumps(dict(file=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                              matches=hits)))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
