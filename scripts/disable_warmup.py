#!/usr/bin/env python3
"""Patch installed acemusic/engine.py to skip startup model warm-up.

Upstream `acemusic` does not expose a built-in --no-warmup flag; by default,
`acemusic service start` runs a full private ~30s generation into a temporary
directory before marking the service ready.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

MARKER = "# WARMUP_SKIPPED_PATCH"

WARMUP_BLOCK_RE = re.compile(
    r"(?P<indent>[ \t]*)self\.pipeline\.warmup = True\n"
    r".*?"
    r"(?P=indent)[ \t]*self\.check_warmup\(warm\)",
    re.DOTALL,
)


def find_engine_files(search_roots: list[pathlib.Path]) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("acemusic/engine.py"):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def patch_engine(path: pathlib.Path, dry_run: bool = False) -> bool:
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"[already patched] {path}")
        return False

    match = WARMUP_BLOCK_RE.search(text)
    if not match:
        print(f"[skip: pattern not found] {path}", file=sys.stderr)
        return False

    indent = match.group("indent")
    replacement = (
        f"{indent}{MARKER}\n"
        f"{indent}self.pipeline.warmup = False\n"
        f"{indent}warm = None"
    )
    new_text = text[: match.start()] + replacement + text[match.end() :]

    if dry_run:
        print(f"[would patch] {path}")
        return True

    backup = path.with_suffix(".py.bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")

    path.write_text(new_text, encoding="utf-8")
    print(f"[patched] {path} (backup: {backup})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Disable startup model warm-up in acemusic/engine.py")
    parser.add_argument("target", nargs="?", type=pathlib.Path, help="Optional direct path to engine.py")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be patched")
    args = parser.parse_args()

    if args.target:
        targets = [args.target]
    else:
        home = pathlib.Path.home()
        roots = [
            home / ".local" / "share" / "acemusic",
            home / ".local" / "lib",
            pathlib.Path("/content"),
        ]
        targets = find_engine_files(roots)

    if not targets:
        print("Could not locate acemusic/engine.py automatically.", file=sys.stderr)
        return 1

    patched_any = False
    for target in targets:
        if patch_engine(target, dry_run=args.dry_run):
            patched_any = True

    return 0 if (patched_any or all(MARKER in t.read_text(encoding="utf-8") for t in targets)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
