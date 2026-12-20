"""Commit-derived ChessOpus build label, local or in a packaged deployment."""
import json
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# 5.1.5: last release before automatic versioning.
ANCHOR = "79622fa6d1a6e775c264e2ce1fdd07185dc092f0"
START_PATCH = 5
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
SHA = re.compile(r"[0-9a-f]{40}")
VERSION = re.compile(r"5\.1\.\d+")


def git(root, *args):
    return subprocess.check_output(
        ["git", *args], cwd=root, stderr=subprocess.DEVNULL, encoding="utf-8",
        timeout=5,
    ).strip()


def author_label(login, email, name):
    if LOGIN.fullmatch(login):
        return login
    match = re.fullmatch(r"(?:[0-9]+\+)?([^@]+)@users\.noreply\.github\.com", email)
    if match and LOGIN.fullmatch(match[1]):
        return match[1]
    # Do not publish an email even if it was used as the Git display name.
    if "@" in name or len(name) > 100 or not all(x.isprintable() for x in name):
        return ""
    return name.strip()


def cordoba_date(value):
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
        try:
            zone = ZoneInfo("America/Argentina/Cordoba")
        except ZoneInfoNotFoundError:
            # Windows Python may lack tzdata. All stamped releases originate in 2026+.
            zone = timezone(timedelta(hours=-3))
    except ImportError:
        zone = timezone(timedelta(hours=-3))
    return datetime.fromisoformat(value).astimezone(zone)


def from_git(root=ROOT, login="", anchor=ANCHOR):
    # Avoid picking up a parent repository if this was extracted from a ZIP.
    root = Path(root).resolve()
    if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("ChessOpus is not a Git checkout")
    git(root, "merge-base", "--is-ancestor", anchor, "HEAD")
    count = int(git(root, "rev-list", "--first-parent", "--count", f"{anchor}..HEAD"))
    sha, committed, name, email = git(root, "show", "-s", "--format=%H%x00%cI%x00%an%x00%ae", "HEAD").split("\0")
    return {
        "version": f"5.1.{START_PATCH + count}", "commit": sha,
        "committed_at": cordoba_date(committed).isoformat(timespec="seconds"),
        "author": author_label(login, email, name),
    }


def public_label(record):
    version = record["version"]
    commit = record["commit"]
    author = record["author"]
    if not VERSION.fullmatch(version) or not SHA.fullmatch(commit):
        raise ValueError("Invalid ChessOpus build")
    if not isinstance(author, str) or author_label("", "", author) != author:
        raise ValueError("Invalid commit author")
    when = cordoba_date(record["committed_at"])
    if when.year < 2026:
        raise ValueError("Invalid commit date")
    return {
        "version": version, "commit": commit, "author": author,
        "committed_at": when.isoformat(timespec="seconds"),
        "date_text": when.strftime("%d/%m/%Y - %H:%M hs"),
    }


def load(fallback, root=ROOT):
    root = Path(root)
    try:
        artifact = root / "build_info.json"
        if artifact.is_file():
            return public_label(json.loads(artifact.read_text(encoding="utf-8")))
        if (root / ".git").exists():
            return public_label(from_git(root))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    return {"version": fallback, "commit": "", "author": "", "committed_at": "", "date_text": ""}
