#!/usr/bin/env python3
"""Tests for scripts/upstream_sync.py. Each case builds a small fork and its upstream in one git repository."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]

MANIFEST = """# test manifest

Upstream base: `{base}`

### `kernel`: a kernel

- Class: SPEED

```paths
src/main.c
```

### `repo`: repository files

- Class: INFRA

```paths
FORK.md
ci/old.yml
```

```absent
ci/
```
"""

ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
       "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.com",
       "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.com"}


class SyncTest(unittest.TestCase):
    """The fork edits src/main.c and removes ci/old.yml. Upstream then makes four commits:
    a free one, one to ci/old.yml, one that adds ci/new.yml, and one that conflicts in src/main.c."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q", "-b", "upstream")
        self.write("src/main.c", "int x = 0;\n")
        self.write("ci/old.yml", "a\n")
        self.base = self.commit("base")
        self.git("switch", "-q", "-c", "master")
        self.write("src/main.c", "int x = 1;\n")
        (self.root / "ci/old.yml").unlink()
        self.write("FORK.md", MANIFEST.format(base=self.base))
        self.commit("fork")
        self.git("switch", "-q", "upstream")
        self.write("src/free.c", "int f;\n")
        self.free = self.commit("free")
        self.write("ci/old.yml", "b\n")
        self.commit("ci old")
        self.write("ci/new.yml", "n\n")
        self.settled = self.commit("ci new")
        self.write("src/main.c", "int x = 2;\n")
        self.tip = self.commit("conflicting change")
        self.git("switch", "-q", "master")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True,
                              env=ENV).stdout.strip()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def run_script(self, script, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPTS / script), *args], cwd=self.root,
                              capture_output=True, text=True, env=ENV)

    def sync(self, *args):
        return self.run_script("upstream_sync.py", "--upstream", "upstream", *args)

    def test_status_separates_settled_conflicts(self):
        res = self.sync("status")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("4 commits behind", res.stdout)
        self.assertIn("conflicts in 1 files (1 more are settled by FORK.md)", res.stdout)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_status_fails_when_overdue(self):
        self.assertEqual(self.sync("status", "--max-age-days", "1").returncode, 0)
        self.assertEqual(self.sync("status", "--max-age-days", "-1").returncode, 1)

    def test_plan_names_the_commit_behind_a_conflict(self):
        res = self.sync("plan")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"the first 3 merge without conflicts: scripts/upstream-sync.sh start --to {self.settled[:12]}", res.stdout)
        self.assertRegex(res.stdout, r"\[4/4\] \w+ conflicting change\n    src/main\.c  \(kernel\)")

    def test_start_settles_recorded_conflicts_and_leaves_the_rest(self):
        res = self.sync("start")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.git("branch", "--show-current"), f"upstream-sync-{self.tip[:9]}")
        self.assertFalse((self.root / "ci/old.yml").exists())
        self.assertFalse((self.root / "ci/new.yml").exists())
        self.assertIn("ci/new.yml  (new upstream)", res.stdout)
        self.assertIn("to resolve: 1 files\n  kernel\n    src/main.c", res.stdout)
        self.assertEqual(self.git("diff", "--name-only", "--diff-filter=U"), "src/main.c")
        self.assertEqual(self.git("rev-parse", "MERGE_HEAD"), self.tip)

    def test_a_finished_sync_passes_the_manifest_check(self):
        for to in (self.settled, self.tip):
            self.assertEqual(self.sync("start", "--to", to).returncode, 0)
            self.write("src/main.c", "int x = 3;\n")
            self.git("add", "src/main.c")
            self.git("commit", "-q", "--no-edit")
            res = self.run_script("check_fork_manifest.py", "--upstream-tip", "upstream")
            self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("0 commits behind", self.sync("status").stdout)
        self.assertIn("nothing to merge", self.sync("start").stdout)

    def test_start_refuses_a_dirty_tree_and_foreign_commits(self):
        res = self.sync("start", "--to", "master")
        self.assertEqual(res.returncode, 2)
        self.assertIn("not part of upstream's master", res.stderr)
        self.write("src/main.c", "int x = 9;\n")
        res = self.sync("start")
        self.assertEqual(res.returncode, 2)
        self.assertIn("uncommitted changes", res.stderr)
        self.assertEqual(self.git("branch", "--show-current"), "master")

    def test_hotspots_ranks_edited_upstream_files(self):
        res = self.sync("hotspots")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertRegex(res.stdout, r"2 +2  src/main\.c \(kernel\)")


if __name__ == "__main__":
    unittest.main()
