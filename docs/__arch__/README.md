# The documents of CogniBoiler

An index. What lives here is the **state of the project**: what must survive the loss of any
conversation and a change of any model.

## Internal documents (here, `docs/__arch__/`)

| File | The question it answers |
| - | - |
| `VISION.txt` | What the project becomes in version 1.0: scope, requirements, demo, criteria |
| `ROADMAP.md` | What is built, in which order, what is done, known defects |
| `open-questions.md` | Decisions of the owner and open questions |
| `AUDIT.md` | The audit of 2026-09-27, a record of its day; what came of it is in the roadmap, S13 |

## In the root of the repository

| File | The question it answers |
| - | - |
| `AGENTS.md` | The rules for AI agents (generated) |
| `CLAUDE.md` | The entry point of Claude Code |
| `task-checklist.md` | The current or the last task |

## External documents

| File | The question it answers |
| - | - |
| `README.md` in the root | What it is and how to run it: the way in |
| `docs/architecture/overview.md` | What is **really** in the code right now |
| `docs/architecture/invariants.md` | What must never break |
| `docs/architecture/service-boundaries.md` | Which service owns what |
| `docs/architecture/diagnosis.md` | How the early diagnosis works, and how well |

## When documents disagree

If the plan, a state document and the code contradict each other, **the code is the fact and the plan is
the intent**. The difference is removed in the same task or reported openly.
