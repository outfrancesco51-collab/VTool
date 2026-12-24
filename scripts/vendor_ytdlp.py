#!/usr/bin/env python3
"""Optional yt-dlp vendoring — pinned, license-respecting, opt-in only.

Default VTool installs yt-dlp from PyPI (requirements.txt). This script
offers two explicit alternatives; it never runs automatically:

  python scripts/vendor_ytdlp.py --pip        # pip install -U yt-dlp==<pin>
  python scripts/vendor_ytdlp.py --submodule  # git submodule at a pinned tag
                                              # into vendor/yt-dlp (own repo,
                                              # own license files untouched)

yt-dlp is released under the Unlicense (public domain dedication) with
some bundled components under their own licenses — the submodule route
keeps the upstream tree and its LICENSE files exactly as published;
we never copy yt-dlp source into VTool's own tree.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

PINNED_VERSION = "2025.12.08"   # pip pin; bump deliberately
PINNED_TAG = "2025.12.08"       # upstream release tag for submodule
UPSTREAM = "https://github.com/yt-dlp/yt-dlp.git"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pip", action="store_true",
                       help="install pinned yt-dlp from PyPI")
    group.add_argument("--submodule", action="store_true",
                       help="add vendor/yt-dlp as git submodule at pin")
    group.add_argument("--check", action="store_true",
                       help="show installed yt-dlp version")
    args = parser.parse_args()
    if args.check:
        try:
            import yt_dlp
            print("yt-dlp", yt_dlp.version.__version__)
            return 0
        except ImportError:
            print("yt-dlp non installato: usa --pip o --submodule")
            return 1
    if args.pip:
        cmd = [sys.executable, "-m", "pip", "install", "-U",
               f"yt-dlp=={PINNED_VERSION}"]
    else:
        cmd = ["git", "submodule", "add", "--depth", "1",
               "--branch", PINNED_TAG, UPSTREAM, "vendor/yt-dlp"]
        print("Submodule opzionale: il codice yt-dlp resta nel suo repo "
              "con le sue licenze (Unlicense + componenti). "
              "Poi: PYTHONPATH=vendor/yt-dlp python -m vtool ...")
    print("+", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
