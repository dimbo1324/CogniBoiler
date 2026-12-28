# Contributing to CogniBoiler

## Branches

Start every change from an up-to-date `main` on a branch named `type/short-description`,
where the type is one of `feat`, `fix`, `refactor`, `test`, `chore`, `docs`, `ci`, `perf`
or `security`. Do not commit to `main` directly.

## Commits

One logical change per commit, with a message `type: what and why`, for example
`fix: hold the valves when a reading is not finite`.

## Checks

Once per clone, turn on the git hooks. They format what you commit, hold the message to the
form above, and run the quick checks before a push:

```bash
python dev_tools_scripts_runner.py install-hooks
```

While you work, run the quality gate: formatting, lint, strict typing, every test suite with a
coverage floor, the contract checks and the console checks, in about two minutes.

```bash
python dev_tools_scripts_runner.py quality-gate
```

Before you ask for a merge, run the whole check of your last commit. It clones the commit, so it
sees what you committed and not what lies in your folder, starts a stack of its own beside yours,
and drives the console in a browser. It needs Docker and about a quarter of an hour.

```bash
python dev_tools_scripts_runner.py ci
```

`python dev_tools_scripts_runner.py list` shows the other routine jobs.

## Merging

The project takes no pull requests. A branch whose last commit passed `ci` is merged into `main`
locally with `git merge --ff-only` and then pushed; force pushes are blocked.
