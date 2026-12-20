#!/usr/bin/env python3
"""Generate build_info.json for the exact Git commit being packaged."""
import argparse
import json
import os
from pathlib import Path

from build_version import from_git, public_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build_info.json"))
    args = parser.parse_args()
    build = public_label(from_git(login=os.environ.get("CHESSOPUS_COMMIT_LOGIN", "")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"ChessOpus {build['version']} | {build['date_text']} | {build['author']} | {build['commit'][:7]}")


if __name__ == "__main__":
    main()
