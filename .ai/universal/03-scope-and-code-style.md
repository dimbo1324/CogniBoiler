# Scope Control and Code Style

## Minimal changes

- Touch only what the current task needs. Forbidden without necessity: mass-reformatting other
  files, renaming outside the task, changing architecture "while at it", rewriting working code,
  changing UI when the task is not about it, deleting functionality without a direct requirement.
- Record an unrelated problem separately; do not mix it into the current diff.
- No new documentation (README, `.md`, `.txt`) unless the task requires it directly, except the
  project's architecture and progress documents, which must be kept current.

## Formatting is mechanical

- Formatting is done by the project's formatters, never by hand. Run the format command before
  committing; the commit hook does it for staged files, the gate rejects anything unformatted.
- Never fight a formatter with skip attributes; if its output is wrong, propose a configuration
  change.

## Comments and magic values

1. A code file opens with a multi-line comment that says what is in it, for context. In an entry
   point the marker below comes first, then what this entry point is for.
2. No magic values: a number, string or variable whose meaning is not evident gets a named
   constant or a setting with a telling name.
3. Comment the important lines as you write them: the "why", units, invariants, error conditions,
   thread-safety, security assumptions. Never restate the code or a name; no stale or false comments.
4. Old files too: a task that edits one brings that whole file to rules 1-3, and this is not scope
   creep; files it does not edit stay as they are. Exempt: generated and third-party files, applied
   migrations, formats without comments.

## File size

- Regular code files: under roughly 1000 lines; split by meaning when approaching the limit.
  A stricter project limit wins.
- Exempt: test files, developer-tool scripts, and files the project explicitly exempts.

## Entry points

An entry point in any language (`main`, build script, launcher activity, `Application`,
script, hook) sits in a file of at most 10 lines of code, 15 at the very most (comments,
imports, attributes, blank lines not counted); the work goes to other files, however small.
The file opens with this marker in its comment syntax (after a required shebang):

```text
// -----------
// entry point
// -----------
```

## Interface restraint

- No visual polish (styling, animations, decoration, redesign) unless the task is explicitly
  about appearance; otherwise build the minimum that exercises the business logic correctly.
- Never change visual style, interface structure, component behavior, or user flows
  without a direct requirement.
