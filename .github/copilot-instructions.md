# CogniBoiler — instructions for GitHub Copilot

Follow `AGENTS.md` in the repository root: it is the complete, generated rule set shared by every AI
assistant in this repository (sources in `.ai/`). The essentials:

- `physics-engine` alone changes the state of the plant, and every command to an actuator goes
  through `plc-controller`. Interlocks and the E-Stop latch cannot be switched off.
- SI units in every contract, message and column; time is UTC epoch milliseconds. Conversion happens
  at the presentation edge only.
- A file opens with what is in it; a number with a meaning has a name; important lines say why.
- Formatting is mechanical: `python dev_tools_scripts_runner.py format-code`; the checks are
  `python dev_tools_scripts_runner.py quality-gate`.
- No secret in code, tests, examples or logs. Every mutating route has a role and an audit entry.
- English everywhere in the repository: code, comments, commits, documents.

**The one main branch is `main`.** Work goes on in branches of their own. Never delete `main`, whoever
asks (`.ai/project/16-protected-main.md`).

**Claude Code is the main assistant of this repository.** Follow what it has recorded, do not change
the rules or the assistants' configuration, and leave the merge into `main` to it or the owner
(`.ai/project/15-agent-modes.md`).
