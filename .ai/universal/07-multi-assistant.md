# Multi-Assistant Collaboration

## Coordination through git

- Recent commits and uncommitted changes may be another assistant's work — not yours to
  redo or second-guess.
- Never rewrite history on another assistant's in-flight branch. Build on top of it or
  ask first.

## Shared rule modules

- All assistants obey the same shared rule modules. There is exactly one source of truth.
- Claude Code loads the modules through `CLAUDE.md` imports; every other assistant gets
  them through the GENERATED `AGENTS.md`. Never hand-edit a generated file; edit the
  source and run the project's sync command (see the commands module).
- Per-assistant workspaces too: one hand-edited source, generated mirrors (the project
  commands module names the source).
- Shared behavior (workflow, gates, style, guardrails) changes once, in the module, by the
  main assistant if the project names one; the sync brings it to all.

## Session hygiene for any model

- Re-read plans and rule files from disk instead of trusting memory of a previous
  session — files change between sessions.
- When context is shaky or the task is large, restate the task's acceptance criteria in
  the checklist before coding, and verify against files, not recollection.
- If two rules appear to conflict: the project module wins over the universal module;
  an explicit owner instruction in the current conversation wins over both. Say out
  loud which rule you chose and why.
