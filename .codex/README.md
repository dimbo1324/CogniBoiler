# Codex: the workspace of this project

Codex reads the shared rules through `AGENTS.md`, generated from `.ai/`. `agents/` and `skills/` here
are **generated** from `.claude/agents` and `.claude/skills` by
`python dev_tools_scripts_runner.py sync-agents`: edit the source, never these files. `config.toml` is
written by hand and holds project defaults only; credentials, plugin authorization and
machine-specific paths belong in `~/.codex/config.toml`.
