#!/usr/bin/env python3
"""Privacy scan for a public repository.

Generic rules catch absolute home paths, carrier-grade-NAT / overlay-VPN addresses and personal
email addresses. Extra, repository-specific terms can be supplied privately (never committed):

* ``PRIVACY_SCAN_EXTRA`` environment variable, or ``--extra-file PATH`` (``-`` = stdin)
* format: a JSON list of strings, a JSON object with a ``terms`` list, or one term per line

Output names only the rule (``extra_term#N`` for private terms) and ``file:line``; matched text and
the private terms themselves are never printed. Exit 1 when anything is found.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

GENERIC = [
    ("home_path", re.compile(r"/(?:Users|home)/[A-Za-z][A-Za-z0-9._-]+/")),
    ("cgnat_or_overlay_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("personal_email", re.compile(r"(?<![\\\w.+%-])[A-Za-z0-9][A-Za-z0-9._%+-]*@(?!(?:users\.noreply\.github\.com|example\.(?:com|org|net)"
                                  r"|anthropic\.com)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".whl"}


def parse_terms(raw: str) -> list:
    raw = (raw or "").strip()
    if not raw:
        return []
    terms = None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("terms") or data.get("patterns") or []
        if isinstance(data, list):
            terms = [str(t) for t in data]
    except ValueError:
        pass
    if terms is None:
        terms = [line for line in raw.splitlines() if not line.lstrip().startswith("#")]
    return [t.strip() for t in terms if t and len(t.strip()) >= 3]


def iter_files(root: Path):
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             cwd=root, capture_output=True, check=True)
        for rel in out.stdout.decode().split("\0"):
            if rel:
                yield root / rel
        return
    except (OSError, subprocess.CalledProcessError):
        pass
    for p in sorted(root.rglob("*")):
        if p.is_file() and not (set(p.relative_to(root).parts) & SKIP_DIRS):
            yield p


def scan(root: Path, terms: list) -> list:
    extra = [(f"extra_term#{i + 1}", re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I))
             for i, t in enumerate(terms)]
    hits = []
    for path in iter_files(root):
        if path.suffix.lower() in BINARY_EXT or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        for name, rx in GENERIC + extra:
            if rx.search(rel):
                hits.append((name, rel, 0))
        for n, line in enumerate(text.splitlines(), 1):
            for name, rx in GENERIC + extra:
                if rx.search(line):
                    hits.append((name, rel, n))
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--extra-file", help="private terms file ('-' for stdin); never printed")
    ap.add_argument("--require-extra", action="store_true", help="fail if no private terms were supplied")
    a = ap.parse_args(argv)
    raw = os.environ.get("PRIVACY_SCAN_EXTRA", "")
    if a.extra_file:
        raw += "\n" + (sys.stdin.read() if a.extra_file == "-" else Path(a.extra_file).read_text(encoding="utf-8"))
    terms = parse_terms(raw) if not raw.strip().startswith(("[", "{")) else parse_terms(raw.strip())
    if a.require_extra and not terms:
        print("privacy-scan: no private terms supplied (PRIVACY_SCAN_EXTRA / --extra-file)", file=sys.stderr)
        return 2
    hits = scan(Path(a.root).resolve(), terms)
    for name, rel, n in hits:
        print(f"privacy-scan: {name} at {rel}:{n}")
    print(f"privacy-scan: {len(hits)} finding(s); {len(GENERIC)} generic rules + {len(terms)} private terms")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
