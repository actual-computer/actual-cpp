#!/usr/bin/env python3
"""Keep this tree current with upstream llama.cpp.

  status    how far behind the tree is, and which entries of FORK.md a merge would conflict with
  plan      the upstream commit that causes each conflict, and how far a merge gets without any
  start     begin the merge on a new branch, settle what FORK.md already decides, list what is left
  hotspots  upstream files where our inline edits are most exposed to upstream's changes

status, plan and hotspots only read: merges are tried in memory with `git merge-tree`.
start changes the working tree, but never commits and never pushes.

Two kinds of conflict need no decision, because FORK.md records it:
  - upstream changed a file this tree deliberately does not have: it stays absent;
  - upstream added a file under a pattern of an ```absent block: it is kept out.

docs/development/upstream-sync.md is the guide.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import check_fork_manifest as cfm
from check_fork_manifest import ManifestError, git

UPSTREAM_URL = "https://github.com/ggml-org/llama.cpp"
UPSTREAM_REF = "refs/remotes/upstream/master"
DAY = 24 * 60 * 60


class Fork:
    """The manifest, the recorded base and the trees that every command needs."""

    def __init__(self, root, upstream):
        self.root = root
        self.base, self.entries = cfm.parse_manifest((root / "FORK.md").read_text(encoding="utf-8"))
        if self.base is None:
            raise ManifestError("FORK.md: no 'Upstream base: `<commit>`' line")
        self.tip = self.commit(upstream)
        if git(root, "merge-base", "--is-ancestor", self.base, self.tip, check=False).returncode != 0:
            raise ManifestError(f"{upstream} does not contain the recorded upstream base {self.base[:12]}")
        self.head_files = self.files("HEAD")
        self.base_files = self.files(self.base)
        self.owners = [(e["id"], cfm.pattern_to_regex(p)) for e in self.entries for p, _ in e["patterns"]]
        self.absent = [cfm.pattern_to_regex(p) for e in self.entries for p, _ in e["absent"]]

    def commit(self, ref):
        res = git(self.root, "rev-parse", "-q", "--verify", ref + "^{commit}", check=False)
        if res.returncode != 0:
            raise ManifestError(f"no commit {ref}: run with --fetch to get upstream's master")
        return res.stdout.strip()

    def files(self, ref):
        return set(filter(None, git(self.root, "ls-tree", "-r", "-z", "--name-only", ref).stdout.split("\0")))

    def owner(self, path):
        return next((entry_id for entry_id, regex in self.owners if regex.match(path)), "(no entry)")

    def stays_absent(self, path):
        if path in self.head_files:
            return False
        return path in self.base_files or any(regex.match(path) for regex in self.absent)

    def pending(self, tip=None):
        """Upstream commits not merged yet, oldest first, along upstream's own history."""
        return git(self.root, "rev-list", "--reverse", "--first-parent", f"HEAD..{tip or self.tip}").stdout.split()

    def try_merge(self, commit):
        """Merge in memory. Return (tree, conflicting paths that need a decision, conflicting paths that stay absent)."""
        res = git(self.root, "merge-tree", "--write-tree", "--name-only", "--no-messages", "-z", "HEAD", commit, check=False)
        if res.returncode not in (0, 1):
            raise ManifestError(f"git merge-tree failed (it needs git 2.38 or newer): {res.stderr.strip()}")
        tree, *paths = [field for field in res.stdout.split("\0") if field]
        paths = sorted(set(paths))
        return tree, [p for p in paths if not self.stays_absent(p)], [p for p in paths if self.stays_absent(p)]

    def subject(self, commit):
        return git(self.root, "log", "-1", "--format=%h %s", commit).stdout.strip()

    def by_entry(self, paths):
        groups = {}
        for path in paths:
            groups.setdefault(self.owner(path), []).append(path)
        return sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))


def print_by_entry(fork, paths):
    for entry_id, owned in fork.by_entry(paths):
        print(f"  {entry_id}")
        for path in owned:
            print(f"    {path}")


def cmd_status(fork, args):
    pending = fork.pending()
    print(f"upstream base {fork.base[:12]}, upstream {fork.tip[:12]}: {len(pending)} commits behind")
    if not pending:
        return 0
    age = (time.time() - int(git(fork.root, "log", "-1", "--format=%ct", pending[0]).stdout)) / DAY
    print(f"the oldest unmerged commit is {age:.0f} days old")
    _, conflicts, kept_absent = fork.try_merge(fork.tip)
    print(f"a merge now conflicts in {len(conflicts)} files ({len(kept_absent)} more are settled by FORK.md)")
    print_by_entry(fork, conflicts)
    if args.max_age_days is not None and age > args.max_age_days:
        print(f"overdue: the limit is {args.max_age_days} days", file=sys.stderr)
        return 1
    return 0


def cmd_plan(fork, args):
    pending = fork.pending()
    if not pending:
        print("nothing to merge")
        return 0
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        conflicts = [set(result[1]) for result in pool.map(fork.try_merge, pending)]
    clean = next((i for i, paths in enumerate(conflicts) if paths), len(pending))
    print(f"{len(pending)} upstream commits to merge")
    if clean:
        print(f"the first {clean} merge without conflicts: scripts/upstream-sync.sh start --to {pending[clean - 1][:12]}")
    # a file's conflict starts at the commit from which every later merge conflicts in it
    starts = {}
    for path in conflicts[-1]:
        first = len(pending) - 1
        while first > 0 and path in conflicts[first - 1]:
            first -= 1
        starts.setdefault(first, []).append(path)
    for first in sorted(starts):
        print(f"\n[{first + 1}/{len(pending)}] {fork.subject(pending[first])}")
        for path in sorted(starts[first]):
            print(f"    {path}  ({fork.owner(path)})")
    return 0


def cmd_start(fork, args):
    root = fork.root
    if git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ManifestError("the working tree has uncommitted changes")
    target = fork.commit(args.to) if args.to else fork.tip
    if git(root, "merge-base", "--is-ancestor", target, fork.tip, check=False).returncode != 0:
        raise ManifestError(f"{args.to} is not part of upstream's master")
    pending = fork.pending(target)
    if not pending:
        print("nothing to merge")
        return 0
    branch = args.branch or f"upstream-sync-{target[:9]}"
    git(root, "switch", "-c", branch)
    # rerere replays the resolutions this clone recorded in earlier attempts; the result still has to be staged by hand
    merge = git(root, "-c", "rerere.enabled=true", "-c", "merge.conflictStyle=zdiff3",
                "merge", "--no-ff", "--no-commit", target, check=False)
    if git(root, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False).returncode != 0:
        raise ManifestError(f"git merge did not start: {(merge.stderr or merge.stdout).strip()}")

    in_index = set(filter(None, git(root, "ls-files", "-z").stdout.split("\0")))
    kept_out = sorted(path for path in in_index if fork.stays_absent(path))
    if kept_out:
        git(root, "rm", "-q", "-f", "--ignore-unmatch", "--", *kept_out)

    manifest = root / "FORK.md"
    text = manifest.read_bytes()
    manifest.write_bytes(text.replace(f"Upstream base: `{fork.base}`".encode(), f"Upstream base: `{target}`".encode(), 1))
    git(root, "add", "FORK.md")

    left = sorted(set(filter(None, git(root, "diff", "--name-only", "--diff-filter=U", "-z").stdout.split("\0"))))
    print(f"branch {branch}: merging {len(pending)} upstream commits, through {fork.subject(target)}")
    print(f"kept absent, as FORK.md records: {len(kept_out)} files")
    for path in kept_out:
        print(f"    {path}{'' if path in fork.base_files else '  (new upstream)'}")
    print(f"to resolve: {len(left)} files")
    for entry_id, owned in fork.by_entry(left):
        print(f"  {entry_id}")
        for path in owned:
            print(f"    {path}")
            log = git(root, "log", "--no-merges", "--format=%h %s", f"{fork.base}..{target}", "--", path).stdout.splitlines()
            for line in log[:args.commits]:
                print(f"        {line}")
            if len(log) > args.commits:
                print(f"        and {len(log) - args.commits} more")
    print("\nnext: resolve and `git add` these files, build and test, commit the merge, then run\n"
          "scripts/check-fork-manifest.sh. `git merge --abort` undoes all of it.")
    return 0


def cmd_hotspots(fork, args):
    ours = {}
    out = git(fork.root, "diff", "--numstat", "--no-renames", "--diff-filter=M", "-z", fork.base, "HEAD").stdout
    for row in filter(None, out.split("\0")):
        added, removed, path = row.split("\t", 2)
        if added != "-":
            ours[path] = int(added) + int(removed)
    log = git(fork.root, "log", "--no-merges", f"--since={args.days} days ago", "--name-only", "--format=", "-z", fork.tip).stdout
    commits = {}
    for path in re.split(r"[\0\n]+", log):
        if path in ours:
            commits[path] = commits.get(path, 0) + 1
    print(f"{len(ours)} upstream files carry {sum(ours.values())} changed lines of ours")
    print(f"\n{'ours':>6} {'commits':>8}  file (entry), upstream commits of the last {args.days} days")
    ranked = sorted(ours, key=lambda path: (-ours[path] * commits.get(path, 0), path))
    for path in ranked[:args.top]:
        print(f"{ours[path]:>6} {commits.get(path, 0):>8}  {path} ({fork.owner(path)})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", default=UPSTREAM_REF, help="upstream ref (default: %(default)s)")
    parser.add_argument("--fetch", action="store_true", help=f"first update the default ref from {UPSTREAM_URL}")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("status")
    p.add_argument("--max-age-days", type=int, help="fail when the oldest unmerged commit is older")
    p.set_defaults(run=cmd_status)
    p = sub.add_parser("plan")
    p.set_defaults(run=cmd_plan)
    p = sub.add_parser("start")
    p.add_argument("--to", help="merge up to this upstream commit (default: upstream's master)")
    p.add_argument("--branch", help="name of the new branch (default: upstream-sync-<commit>)")
    p.add_argument("--commits", type=int, default=5, help="upstream commits listed per conflict (default: %(default)s)")
    p.set_defaults(run=cmd_start)
    p = sub.add_parser("hotspots")
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--top", type=int, default=25)
    p.set_defaults(run=cmd_hotspots)
    args = parser.parse_args(argv)

    try:
        root = Path(git(".", "rev-parse", "--show-toplevel").stdout.strip())
        if args.fetch:
            git(root, "fetch", "--no-tags", UPSTREAM_URL, f"+refs/heads/master:{UPSTREAM_REF}")
        return args.run(Fork(root, args.upstream), args)
    except ManifestError as error:
        print(f"upstream sync: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
