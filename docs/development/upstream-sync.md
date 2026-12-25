# Staying current with upstream

This tree is upstream llama.cpp plus the entries of [FORK.md](../../FORK.md). Two habits keep it that way at a low cost: sync often in small steps, and keep our code out of upstream's files.

## Sync

```sh
scripts/upstream-sync.sh --fetch status       # how far behind, and what a merge would conflict with
scripts/upstream-sync.sh plan                 # the upstream commit that causes each conflict
scripts/upstream-sync.sh start --to <commit>  # begin the merge on a new branch
```

`status` and `plan` merge in memory and change nothing. `start` leaves an uncommitted merge: it commits nothing and pushes nothing, and `git merge --abort` undoes it.

1. Read `plan`. It lists the conflicts in upstream's order, each with the commit that causes it.
2. Pick a stop. Merge the conflict-free commits in one step, then stop after each large conflicting commit. A conflict against one upstream commit has one reason; a conflict against 300 commits has many.
3. Run `start --to <commit>`. It does the parts FORK.md already decides: files this tree does not have stay absent, new upstream files under an `absent` pattern are kept out, and the `Upstream base` line is updated. It then lists the files left, by FORK.md entry, with the upstream commits that touched them.
4. Resolve them. If upstream now does what the entry does, take upstream's version and delete the entry. Otherwise port the entry and keep its switch.
5. Build, and run the tests that the touched entries name. A CUDA entry needs its hardware: the hosted CI job only compiles it. A clean merge is not proof either: an entry can break because upstream changed a function it calls.
6. Commit the merge and run `scripts/check-fork-manifest.sh`. It finds edits that became identical to upstream (a stale pattern: remove it) and files that no entry claims.

Merge, do not rebase or squash: the check needs the upstream commit to be an ancestor.

Git remembers resolutions per clone (`git config rerere.enabled true`), so a sync that is aborted and restarted in the same clone does not ask twice.

The `Upstream drift` workflow runs the three reports every day and fails when the oldest unmerged upstream commit is more than 14 days old.

## Add an improvement

A line of ours in an upstream file can conflict in every sync. A file of ours cannot. So:

1. Put the code in a new file of its own, and leave only the call in upstream's file. `mmq-q4k-gemm.cu`, `gemm-ring-gate.h` and `server-prefill-budget.h` are examples.
2. Add lines to upstream's code; avoid rewriting, moving or reformatting it. Do not mix cleanup of upstream code into the change: send that upstream.
3. Give it a switch that restores upstream's behavior. The switch makes a regression after a sync quick to find.
4. Put its tests in a new file. Register them in `tests/fork/*.cmake`, and put `test-backend-ops` structs and cases in `tests/fork/backend-ops-*.inc`, by upstream's op group. A new struct derives from `fork_test_case<group>`, or from the upstream test it extends.
5. Add an entry to FORK.md with its class, hardware, switch, tests and measurement. CI fails without one.
6. If it is not specific to this fork, offer it upstream. An accepted patch is one that no sync has to carry. The entries marked `Offer upstream: yes` are the queue.

`scripts/upstream-sync.sh hotspots` ranks the upstream files we edit by our changed lines times upstream's recent commits. The top of that list is where moving code into our own files pays most.
