# Rule modules of the AI assistants

One source of truth for the rules of every AI assistant in this repository: Claude Code, Codex,
Gemini CLI, GitHub Copilot and whatever comes next.

```text
.ai/universal/*.md   Portable rules, valid for any project: no project names, paths or stack
                     specifics.
.ai/project/*.md     Rules of CogniBoiler: map, commands, domain rules, progress tracking,
                     command reference, agent modes, the main branch.
.ai/CHANGELOG.md     What changed in the rules, why, when and who decided.
CLAUDE.md            Entry point of Claude Code: imports every module with @path.
AGENTS.md            Entry point of Codex, Gemini (through GEMINI.md) and Copilot. GENERATED from
                     the modules, never edited by hand.
```

Modules load in the order of their file names, first `universal/`, then `project/`. A later one
overrides an earlier one, so the project wins over the universal rules.

## Changing a rule

1. Edit or add a module. What may change without the owner's word is in
   `universal/08-rules-evolution.md`.
2. Write the change into `.ai/CHANGELOG.md`.
3. Run `python dev_tools_scripts_runner.py sync-agents`.
4. Commit the module, the entry and the generated files together. The gate fails when `AGENTS.md`
   or `.codex/` differ from their sources.

## Room in `AGENTS.md`

Codex reads at most 32 KiB of project instructions, and the sync fails above 30 KiB. So a module is
one of two kinds:

- **inline**, the default: the whole module is in `AGENTS.md`;
- **extended**: `AGENTS.md` has its title, path and one line of essence, and the assistant opens the
  file when a task touches it. Write `<!-- tier: extended -->` in the first five lines and one line
  `> **Essence.** …` right after the title.

Extended rules bind exactly like inline ones. `CLAUDE.md` imports every module in full.
