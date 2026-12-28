# Agent Modes

<!-- tier: extended -->

> **Essence.** Claude Code is the main assistant; the others leave the rules and merges to it. Two read-only reviewers check finished code without asking; other subagents only when the owner asks.

Taken over from the owner's other repository (owner instruction 2026-12-28). It decides how work is
split between assistants; every other module still applies to every assistant in either mode.

## The main assistant

Claude Code is the main assistant of this repository; Codex, Gemini, Copilot and any other tool help
it. The owner's word is above every assistant.

- Claude Code keeps the rules and the configuration: `.ai/`, `.claude/` and the files generated from
  them. Another assistant does not change them; what it finds wrong there goes into its report.
- What Claude Code has recorded (rules, decisions, the checklist, commits) stands for the others. One
  that disagrees does not undo it: it asks the owner.
- Another assistant does the task the owner gave it on a branch of its own and leaves the merge into
  `main` to Claude Code or the owner.

## Choosing the mode

- **Standard mode** is the default. One assistant does the whole task itself, on one branch, as in
  `01-workflow.md`. Of all subagents only the reviewers below are started in standard mode; an agent
  that only reads a web page counts as a tool.
- **Multi-agent mode** starts only when the owner asks for it in the current conversation
  ("мультиагентный режим", "с субагентами", "multi-agent", "use subagents"). An explicit
  "single mode" or "without subagents" in the same conversation always wins.

## Reviewers

An author sees their own mistakes badly, so a finished task is checked by a fresh subagent before the
merge into `main`, in both modes and without asking.

| Reviewer | When |
| - | - |
| `cogniboiler-quality-reviewer` | every task that changed code |
| `cogniboiler-security` | also when the task touched sign-in, roles, the audit log, secrets or the path to an actuator |

- A reviewer gets the task and the diff, not the conversation. It only reads: it changes, commits and
  pushes nothing, and returns defects with file, line and what goes wrong.
- The assistant that wrote the code checks every finding, fixes what belongs to the task and names
  the rest in the report. The report says what was found and what was fixed.
- No reviewer when only documents or rules changed, or when the owner said "without subagents".
- An assistant that may not start subagents, by its own settings or the harness it runs in, goes
  through the `code-review` skill itself and says so in the report.

## Models and effort

| Role | Model | Effort |
| - | - | - |
| Lead assistant (the one the owner talks to) | Opus | High or above |
| Reviewers | Opus | High |
| Every other subagent the lead starts | Sonnet | Medium |

- Always the latest available version: write the aliases `opus` and `sonnet`, never a version number.
- Every subagent is started with the model and effort named explicitly, never left to a default; the
  reviewers carry theirs in `.claude/agents/` as well.
- An assistant that cannot run these models uses its own strongest model at high effort for the lead
  and the reviewers and its mid-tier model at medium effort for the others, and says which ones it
  used in the report.

## Multi-agent work

- The owner's number of subagents wins when given. Otherwise **2** for a small task (one area, a few
  files) and **3** for a large one (several services or layers); never more without the owner's word.
- The lead updates `main` and creates the **integration branch** `main-dev` (or
  `main-dev-<short-topic>`) from it: the one exception to the `type/description` format. It commits
  the checklist there before work starts.
- Each subagent gets its own work branch (`feat/…`, `fix/…`) from the integration branch, in its own
  git worktree. Two subagents never get the same files.
- Pieces that depend on each other run in order. A subagent that finishes gets the next piece; with
  an empty queue it is left idle.
- A subagent's report is a claim, not a proof: the lead reads the diff and runs the checks before
  merging it. Subagents never merge, push or touch `main`.
- With every piece merged the lead runs `ci` on the integration branch and merges it into `main`
  fast-forward. Then the integration branch and the work branches are deleted, and no other branch.
