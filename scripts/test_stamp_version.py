import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from build_version import author_label, from_git, load, public_label


class StampTests(unittest.TestCase):
    def test_version_increments_per_commit_and_uses_commit_date(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, GIT_AUTHOR_NAME="Autor local", GIT_AUTHOR_EMAIL="14+owner@users.noreply.github.com",
                       GIT_COMMITTER_NAME="Committer", GIT_COMMITTER_EMAIL="commit@example.invalid",
                       GIT_AUTHOR_DATE="2026-12-20T04:30:00+00:00",
                       GIT_COMMITTER_DATE="2026-12-20T02:30:00+00:00")

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, env=env, text=True).strip()

            git("init", "-q")
            git("commit", "-qm", "anchor", "--allow-empty")
            anchor = git("rev-parse", "HEAD")
            git("commit", "-qm", "first", "--allow-empty")
            first = public_label(from_git(root, anchor=anchor))
            self.assertEqual(first["version"], "5.1.6")
            self.assertEqual(first["date_text"], "19/12/2026 - 23:30 hs")
            self.assertEqual(first["author"], "owner")
            git("commit", "-qm", "second", "--allow-empty")
            second = public_label(from_git(root, login="linked-author", anchor=anchor))
            self.assertEqual(second["version"], "5.1.7")
            self.assertEqual(second["author"], "linked-author")
            self.assertNotEqual(first["commit"], second["commit"])

    def test_artifact_and_safe_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(load("5.1.6", root)["commit"])
            stamp = {"version": "5.1.6", "commit": "a" * 40,
                     "author": "Nombre Visible", "committed_at": "2026-12-20T10:39:00-03:00"}
            (root / "build_info.json").write_text(json.dumps(stamp), encoding="utf-8")
            self.assertEqual(load("5.1.0", root)["author"], "Nombre Visible")
            self.assertEqual(load("5.1.0", root)["date_text"], "20/12/2026 - 10:39 hs")
            self.assertEqual(author_label("", "", "secret@example.invalid"), "")
