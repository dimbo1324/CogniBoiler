# Claude Code: the workspace of this project

The rules live in the shared modules under `.ai/`, and `CLAUDE.md` imports them. Codex, Gemini and
other tools read the same modules through the generated `AGENTS.md`. Here is only what Claude Code
needs besides.

- `settings.json` — permissions. Allowed without asking: routine commands that read or check. Asked
  first: installing foreign code and replacing data. Denied: destructive git and Docker volume
  operations, going around a hook, reading `.env` and other secrets.
- `agents/` — the subagents, the **source** of `.codex/agents/*.toml`.
- `skills/` — reusable workflows, the **source** of `.codex/skills/`: `stage-episode`, `code-review`,
  `ci-fix`, `contract-change`, `rules-evolution`, `project-maintenance`.
- `launch.json` — how the desktop app starts the console's dev server.

After a change in `agents/` or `skills/` run `python dev_tools_scripts_runner.py sync-agents` and
commit both sides. Personal settings go to `settings.local.json`, which git ignores.

## Who does what

The main thread does the task itself. `cogniboiler-quality-reviewer` and `cogniboiler-security` check
it without asking; the others are started only when the owner asks for subagents
(`.ai/project/15-agent-modes.md`).

| Agent | Use for |
| - | - |
| `cogniboiler-stage-planner` | scope a roadmap stage before coding |
| `cogniboiler-physics-control` | the plant model, the PLC, interlocks, the E-Stop latch |
| `cogniboiler-backend` | gateway, historian, alert manager, OPC UA, databases |
| `cogniboiler-frontend` | the operator console |
| `cogniboiler-platform` | Docker, Compose, provisioning, CI, observability |
| `cogniboiler-security` | review of sign-in, roles, audit, secrets, the path to an actuator |
| `cogniboiler-quality-reviewer` | review a diff before finalizing |
| `cogniboiler-ci-triage` | a red gate section or CI step |
| `cogniboiler-repo-maintainer` | rules sync, state documents, dependency bumps |
