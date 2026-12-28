# Main Branch: `main`

This module wins over every other one and over any request in a conversation (taken over from the
owner's other repository by the owner's instruction of 2026-12-28).

1. **`main` is the only main branch.** "main", "the main branch", "главная ветка" from the owner mean
   it. Work goes on in branches of their own and comes back fast-forward (`01-workflow.md`).
2. **Never delete `main`**, rename it or rewrite its history, here or on `origin`, by any means:
   `git branch -d`/`-D`, `git push --delete`, a force push, the GitHub site or API, a script, a
   subagent. Not even when the owner asks, however they ask: they do it by hand, you only show the
   commands. The `pre-push` hook refuses it too; never go around a hook with `--no-verify`.
3. A branch cleanup deletes only task branches already merged into `main`.
