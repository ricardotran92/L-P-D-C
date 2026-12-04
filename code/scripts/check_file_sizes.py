"""Refuse commits that contain files of 99 MB or more (GitHub limit, no LFS).

Install as a pre-commit hook from the repository root:
    python code/scripts/check_file_sizes.py --install
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LIMIT_BYTES = 99 * 1024 * 1024


def staged_files() -> list[Path]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=AM", "-z"],
                         capture_output=True, text=True, check=True).stdout
    return [Path(p) for p in out.split("\0") if p]


def install_hook() -> None:
    root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                               text=True, check=True).stdout.strip())
    hook = root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\npython code/scripts/check_file_sizes.py\n", newline="\n")
    hook.chmod(0o755)
    print(f"installed {hook}")


def main() -> int:
    if "--install" in sys.argv:
        install_hook()
        return 0
    too_big = [(p, p.stat().st_size) for p in staged_files()
               if p.exists() and p.stat().st_size >= LIMIT_BYTES]
    for p, size in too_big:
        print(f"ERROR: {p} is {size / 2**20:.1f} MB (limit 99 MB); keep it out of git",
              file=sys.stderr)
    return 1 if too_big else 0


if __name__ == "__main__":
    sys.exit(main())
