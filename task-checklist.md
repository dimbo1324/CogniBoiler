# Task: bring CogniBoiler to its logical end

Owner instruction of 2026-12-28 (decision log, same date): fix what the review found, bring
AI back as one simple service, rebuild the console on the mechanics of the owner's sample
repository (horizontal workspaces, tiles, no page scrolling, its own palette and code), take
over the sample's code style, assistant configuration and fitting infrastructure, move the
whole stack to its newest versions, and run CI on the local computer. The project's story and
what may be said about the real site come last, by a separate word of the owner.

Each stage is a branch of its own, merged into the local `main` fast-forward after a green
full gate. `main` is not pushed.

Acceptance: every defect below has a test that failed before its fix; no test weakened; the
stack comes up from the repository, `smoke` and `demo` pass with clean logs; the state
documents describe what is there.

Marks: `[ ]` open, `+` done, `-` not done or partially done (with a note).

## 1. Preparation

+ Owner decisions recorded, roadmap stages for the finale written, this checklist committed

## 2. Business logic: the plant and the PLC (`fix/plant-stability-and-latch`)

+ Loop gains that hold with dead time: no feedwater hunting at flat load, no trip when the
    commands reach the plant late
+ Superheater metal has thermal inertia; main steam temperature is measured before the
    governing valve
+ Turbine expansion interpolated instead of rounded: steady points exist at any cooling water
    temperature, a transient step is several times cheaper
+ The E-Stop latch and its cause survive a PLC restart
+ Grafana panels with invalid Flux work, and a check runs every dashboard query
+ The restart after a trip runs at the demo's full speed; the 3x workaround is gone

## 3. Stack, code style, assistants, local CI (`chore/stack-and-tooling`)

+ Python 3.15 and every package, image and tool at its newest version; audits clean but for one
  Pillow advisory without a fix, written down with an expiry date
+ Formatters, linters, git hooks and editor settings as in the sample
+ Rule modules, agents, skills, permissions: one source, generated mirrors
+ CI as one local command; GitHub runs nothing by itself

## 4. Early fault diagnosis (`feat/insight-service`)

+ Instruments with noise in the live plant
+ Dataset, training and an honest evaluation on held-out episodes; the model file is committed
+ The `insight` service, its contract, REST and live channel, history, metrics
+ The advice is only advice: no command client, a test that proves it

## 5. One language (`docs/english-only`)

+ Every internal document translated into English and brought up to date
+ The script catalog, the assistants' rules, comments and test data without a foreign word
+ A check that keeps it so; the language policy says it

## 6. The console (`feat/tile-console`)

+ Horizontal workspaces, tiles that move, resize, dock and focus, map, command palette
+ Every function of the old console in the new one, plus the diagnosis
+ Unit tests of every workspace, the board, the deck and the stores
- Playwright checks: rewritten, 25 of 32 passed in the last run; not fixed yet: the title "Early
  diagnosis" is cut at 1024x768, two regions share the name "Early diagnosis", the steps back and
  forth in `deck.spec.ts`, the refusals in `admin.spec.ts`, checks that expect a unit without a trip
- `readme/readme.spec.ts` still uses the navigation of the old console
- Documents (overview, README and its pictures, ROADMAP S17, open-questions) not updated yet
- `ci` was not run: the owner asked for a quick push without checks (2026-12-28). The branch is
  not merged into `main`

## 7. The demo without an installation (`feat/recorded-demo`)

[ ] A build of the console that plays recorded incidents, ready for GitHub Pages

## 8. Completion

[ ] README, architecture, screenshots and GIF from the new console
[ ] Clean-clone run: `stack up`, `smoke`, `demo`, browser checks
[ ] Version 1.0.0 prepared; publishing waits for the owner
[ ] The story and what may be said about the site: left for the owner's word
