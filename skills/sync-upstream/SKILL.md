---
name: sync-upstream
description: Merge upstream llama.cpp into this fork, or check how far behind it is and which upstream commits conflict. Use when asked to sync, update or catch up with upstream.
---

# Sync with upstream

Read [docs/development/upstream-sync.md](../../docs/development/upstream-sync.md) first; it is the procedure. In short:

```sh
scripts/upstream-sync.sh --fetch status
scripts/upstream-sync.sh plan
scripts/upstream-sync.sh start --to <commit>    # one conflicting upstream commit, or a few related ones, at a time
```

- `start` leaves an uncommitted merge on a new branch. Commit or push only when the user asks for it (AGENTS.md).
- For every file it lists, read the owning entry in FORK.md and the listed upstream commits before editing. State which
  side won and why.
- When upstream now does what an entry does, prefer upstream's version and propose deleting the entry.
- Never resolve a CUDA conflict as done on a machine that cannot run it. Say which entries still need their hardware.
- Finish with `scripts/check-fork-manifest.sh` and the tests that the touched entries name.
